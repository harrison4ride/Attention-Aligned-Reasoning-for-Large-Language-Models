"""Batched ATAR decoding.

The engine replaces ``model.generate`` plus a logits processor with one decoding
loop that is built for attention steering. Each question follows the schedule
of the paper:

==================  =======================  ===========================
phase               anchors (Eq. 1 and 2)    strength
==================  =======================  ===========================
plan step ``s_t``   question                 ``plan_strength`` (``min_strength``)
action ``a_t``      question and ``s_t``     ``base / confidence(s_t)``
==================  =======================  ===========================

Lanes
-----
Steering contrasts the ordinary pass with a pass in which the anchors are
hidden by the attention mask. The engine keeps three *lanes* per question, all
in the same model batch and the same KV cache:

``main``   nothing hidden
``q``      the question hidden (auxiliary pass for plan steps)
``plan``   the question and the current plan step hidden (auxiliary pass for
           actions)

Every lane receives every generated token, so the auxiliary logits always equal
a fresh masked forward pass over the whole context, and no states are ever
recomputed. The ``plan`` lane hides the tokens of a JSON key while the model is
still writing it. When the next key starts, the lane copies the cached states
of the previous step from the ``q`` lane, which is what a fresh pass with the
old plan step visible again would compute.

Continuous batching
-------------------
The batch has a fixed number of slots. When a question finishes, the next
prompt is encoded separately and written into the freed rows of the cache, so
short answers do not wait for long ones. Explicit position ids keep every
sequence at its own positions, and cache columns that no live sequence uses are
cropped.

Shared prefix
-------------
All prompts of a benchmark start with the same demonstrations. Their cached
states are computed once and shared by every row and lane (see
:mod:`atar.cache`); only the question and the generated tokens are stored per
row.
"""

from __future__ import annotations

import re
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import torch

from .cache import common_prefix_length, disable_split_attention, enable_split_attention, shared_prefix_cache
from .steering import SteeringConfig, harmonic_confidence, spa_combine, step_strength
from .tracker import PlanActionTracker

_REPLACEMENT = "�"
_FINAL_ANSWER = re.compile(r"final\s+answer", re.IGNORECASE)
# "Final answer" used as a label ("Final answer": "No", Final answer: B) rather than mentioned in a sentence.
_FINAL_ANSWER_LABEL = re.compile(r"""final\s+answer[^\n"':=]{0,20}["']?\s*[:=]\s*\S""", re.IGNORECASE)
_ANSWER_CLOSED = re.compile(r'(?<!\\)"|\n')
FINAL_ANSWER_KEY = '"Final answer": "'


@dataclass
class EncodedPrompt:
    """A tokenised prompt plus the token spans of its global objective."""

    input_ids: list[int]
    question_spans: list[tuple[int, int]] = field(default_factory=list)
    prefill: str = ""  # text at the end of the prompt that already starts the response


@dataclass
class Generation:
    text: str
    token_ids: list[int]
    finish_reason: str  # "eos" | "json_end" | "length" | "forced_answer"
    token_probabilities: list[float]  # main-model probability of each generated token
    trace: list[dict]  # one entry per plan step: text, confidence, strength
    prompt_tokens: int
    seconds: float = 0.0  # wall time between admission to the batch and completion
    forced_final_answer: bool = False


class _Sequence:
    """Python-side state of one question: text, tracker, phase, strength."""

    def __init__(self, index: int, prompt: EncodedPrompt, tokenizer, config: SteeringConfig) -> None:
        self.index = index
        self.prompt = prompt
        self.tokenizer = tokenizer
        self.config = config
        self.ids: list[int] = []
        self.p_selected: list[float] = []
        self.text = ""
        self.tracker = PlanActionTracker()
        self.tracker.feed(prompt.prefill)
        self.phase = "plan"
        self.strength = config.resolved_plan_strength  # strength of the current action
        self.key_tokens: list[int] = []  # generated-token indices of the current plan step
        self.dirty_from: int | None = None  # first cache column where the plan lane differs
        self.trace: list[dict] = []
        self.finish_reason: str | None = None
        self.json_done = False
        self.final_key = False  # a plan step named "Final answer" was written
        self.closed_at: int | None = None  # text offset where the last outermost object closed
        self.forced: deque[int] = deque()
        self.forced_used = False
        self.answer_from: int | None = None  # text offset where a forced final answer starts
        self.answer_tokens = 0
        self.started_at = time.perf_counter()
        self._fed = 0
        # Decoding checkpoint. Text before ``_stable_chars`` is final; only the
        # tokens after ``_stable_tokens`` (plus a short context) are re-decoded.
        self._stable_tokens = 0
        self._stable_chars = 0
        self._context_start = 0
        self._context_chars = 0

    def _decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def append(self, token: int, p_selected: float):
        """Add one generated token.

        Returns the tracker events it triggers and whether the token is part of
        a plan step (a JSON key). A key token is hidden from the plan lane as
        soon as it is generated; the token that carries the closing quote stays
        visible so the lane still sees that the key ended.
        """
        self.ids.append(token)
        self.p_selected.append(p_selected)
        tail = self._decode(self.ids[self._context_start :])[self._context_chars :]
        self.text = self.text[: self._stable_chars] + tail
        stable = len(self.text)
        while stable > self._fed and self.text[stable - 1] == _REPLACEMENT:
            stable -= 1  # an incomplete UTF-8 sequence may still change
        key_chars, key_quotes = self.tracker.key_chars, self.tracker.key_quotes
        fed = stable - self._fed
        events = self.tracker.feed(self.text[self._fed : stable]) if fed > 0 else []
        self._fed = max(self._fed, stable)
        has_key_chars = self.tracker.key_chars > key_chars or (fed <= 0 and self.tracker.inside_key)
        is_key_token = has_key_chars and self.tracker.key_quotes == key_quotes
        if stable == len(self.text) and len(self.ids) - self._stable_tokens >= 16:
            self._stable_tokens = len(self.ids)
            self._stable_chars = len(self.text)
            # Keep a few tokens of context so that tokenizers which strip a
            # leading space at the start of a decode stay consistent.
            self._context_start = max(0, self._stable_tokens - 4)
            self._context_chars = len(self._decode(self.ids[self._context_start : self._stable_tokens]))
        return events, is_key_token

    def plan_confidence(self) -> float:
        """Harmonic mean of the probabilities of the tokens of the current plan step."""
        return harmonic_confidence([self.p_selected[i] for i in self.key_tokens])

    def has_final_answer(self) -> bool:
        """Whether the response already states its final answer.

        For plan/action JSON this means a plan step named "Final answer", or a
        labelled final answer written after the object closed
        (``}\n"Final answer": "No"``). A mere mention of the phrase inside an
        action does not count.
        """
        if self.tracker.keys_seen:
            if self.final_key:
                return True
            if self.closed_at is None or self.tracker.started:
                return False
            return bool(_FINAL_ANSWER_LABEL.search(self.text[self.closed_at :]))
        return bool(_FINAL_ANSWER.search(self.text))

    def result(self) -> Generation:
        return Generation(
            text=self.prompt.prefill + self.text,
            token_ids=self.ids,
            finish_reason=self.finish_reason or "length",
            token_probabilities=self.p_selected,
            trace=self.trace,
            prompt_tokens=len(self.prompt.input_ids),
            seconds=time.perf_counter() - self.started_at,
            forced_final_answer=self.forced_used,
        )


class AtarEngine:
    """Greedy decoder with dynamic question/plan attention steering.

    The response is a plan/action JSON object; generation stops when an object
    closes and the response contains a final answer.

    Args:
        steering: steering strengths (see :class:`SteeringConfig`).
        max_new_tokens: budget per question.
        batch_size: number of questions decoded concurrently.
        ensure_final_answer: when the model ends its response without a
            ``Final answer`` entry, or the token budget is almost used up, the
            engine writes ``"Final answer": "`` and lets the model complete it.
        answer_reserve: tokens of the budget kept for that forced conclusion.
    """

    def __init__(
        self,
        model,
        tokenizer,
        steering: SteeringConfig | None = None,
        max_new_tokens: int = 1024,
        batch_size: int = 8,
        ensure_final_answer: bool = True,
        answer_reserve: int = 48,
        eos_token_ids: Sequence[int] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.steering = steering or SteeringConfig()
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.ensure_final_answer = ensure_final_answer
        self.answer_reserve = int(answer_reserve) if ensure_final_answer else 0
        self.eos_token_ids = set(eos_token_ids) if eos_token_ids is not None else _eos_ids(model, tokenizer)
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = next(iter(self.eos_token_ids), 0)
        self._decoder = model.base_model
        self._head = model.get_output_embeddings()
        self._split_head = self._decoder is not model and self._head is not None
        self.stats = {"forward_calls": 0, "prefill_calls": 0, "new_tokens": 0, "forced_answers": 0}

        # Lanes: main (nothing hidden), q (question hidden, contrast pass for plan
        # steps) and plan (question and current plan step hidden, contrast pass
        # for actions). A plan step is hidden from the plan lane while it is
        # written, so the lane is already correct when the action starts; when
        # the next plan step starts, the plan lane takes over the q lane's states.
        self.lanes = ("main", "q", "plan")
        self._lane_q, self._lane_plan = 1, 2
        self.crop_threshold = 128  # crop the cache once this many columns are unused
        # Attention that reads the shared prefix once for the whole batch.
        self.split_attention = self._use_split_attention()

    # ------------------------------------------------------------------
    # model calls
    # ------------------------------------------------------------------
    def _forward(self, input_ids, attention_mask, cache=None, position_ids=None):
        """Run the model; return next-token logits of the last position and the cache.

        Calling the decoder and the output head separately avoids projecting
        every prompt position onto the vocabulary, which would need tens of GB
        for a batch of long few-shot prompts.
        """
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": True}
        if cache is not None:
            kwargs["past_key_values"] = cache
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if self._split_head:
            out = self._decoder(**kwargs)
            hidden = out.last_hidden_state[:, -1, :]
            weight = self._head.weight
            logits = self._head(hidden.to(device=weight.device, dtype=weight.dtype))
        else:
            out = self.model(**kwargs)
            logits = out.logits[:, -1, :]
        return logits.float(), out.past_key_values

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def generate(self, prompts: Sequence[EncodedPrompt]) -> list[Generation]:
        """Decode all prompts and return the generations in input order."""
        results: list = [None] * len(prompts)
        for index, generation in self.stream(prompts):
            results[index] = generation
        return results

    @torch.inference_mode()
    def stream(self, prompts: Sequence[EncodedPrompt]) -> Iterator[tuple[int, Generation]]:
        """Decode prompts with continuous batching; yield ``(index, Generation)`` as each finishes."""
        config = self.steering
        n_lanes = len(self.lanes)
        device = self.model.get_input_embeddings().weight.device
        pending = deque(sorted(range(len(prompts)), key=lambda i: -len(prompts[i].input_ids)))
        size = min(self.batch_size, len(prompts))  # number of slots
        refill_min = max(1, size // 4)
        slots: list[_Sequence | None] = [None] * size
        cache = None
        prefix = None  # shared prefix states, computed once
        columns = 0  # row-specific cache columns currently kept
        cropped = 0  # columns dropped from the left so far
        valid = q_hidden = key_hidden = None  # [slots, columns] masks
        next_position = torch.zeros(size, dtype=torch.long, device=device)
        logits = None

        while True:
            active = [s for s in range(size) if slots[s] is not None]
            if not active:
                if not pending:
                    return
                # Start (or restart) with an empty row-specific cache.
                if prefix is None:
                    prefix = self._encode_prefix(prompts, device)
                size = min(size, len(pending))
                admitted = [pending.popleft() for _ in range(size)]
                slots = [_Sequence(i, prompts[i], self.tokenizer, config) for i in admitted]
                # Allocate the row buffers once at their final size: a row never
                # holds more than its question plus the token budget, and at most
                # ``crop_threshold`` unused columns exist before a crop. Growing
                # the buffers step by step would fragment GPU memory.
                # The prompts are encoded into a small temporary cache and then
                # copied into buffers of the final size (all lanes, full capacity),
                # so no large buffer is ever reallocated.
                longest = max(len(p.input_ids) for p in prompts) - prefix[0]
                fresh, logits, valid, q_hidden, lengths = self._prefill(
                    [prompts[i] for i in admitted], prefix, device
                )
                cache = shared_prefix_cache(
                    prefix[1],
                    self.split_attention,
                    capacity=longest + self.max_new_tokens + self.crop_threshold + 8,
                )
                for layer, new in zip(cache.layers, fresh.layers):
                    layer.allocate(n_lanes * size, new, new.used)
                sources = []
                for lane, name in enumerate(self.lanes):
                    source = torch.arange(size, device=device) + (size if self._hides_question(name) else 0)
                    _write_rows(cache, torch.arange(size, device=device) + lane * size, 0, fresh, source)
                    sources.append(source)
                logits = logits[torch.cat(sources).to(logits.device)]
                del fresh
                key_hidden = torch.zeros_like(valid)
                columns, cropped = valid.shape[1], 0
                next_position = lengths
                active = list(range(size))

            # ---- choose the next token of every active sequence ------------
            main = logits[:size]
            probabilities = torch.softmax(main, dim=-1)
            # Contrast pass: the q lane while a plan step is written, the plan
            # lane while its action is written. Empty slots use the main lane.
            aux_lane = torch.tensor(
                [
                    0 if slots[s] is None else (self._lane_plan if slots[s].phase == "action" else self._lane_q)
                    for s in range(size)
                ],
                device=main.device,
            )
            strength = torch.tensor(
                [
                    1.0
                    if slots[s] is None
                    else (slots[s].strength if slots[s].phase == "action" else config.resolved_plan_strength)
                    for s in range(size)
                ],
                device=main.device,
            )
            aux = logits[aux_lane * size + torch.arange(size, device=main.device)]
            steered = spa_combine(main, aux, strength, probabilities=probabilities)
            candidates = steered.argmax(dim=-1).tolist()
            chosen = [self.pad_token_id] * size
            forced_now = [False] * size
            for s in active:
                chosen[s], forced_now[s] = self._choose(slots[s], candidates[s])
            chosen_tensor = torch.tensor(chosen, dtype=torch.long, device=main.device)
            p_selected = probabilities.gather(1, chosen_tensor.unsqueeze(1)).squeeze(1).tolist()

            # ---- book-keeping: text, plan/action phase, anchors -------------
            hide_new = torch.zeros(size, dtype=torch.bool, device=device)
            for s in active:
                sequence = slots[s]
                token = chosen[s]
                if token in self.eos_token_ids and not forced_now[s]:
                    sequence.finish_reason = "eos"
                    continue
                events, is_key_token = sequence.append(token, 1.0 if forced_now[s] else p_selected[s])
                self.stats["new_tokens"] += 1
                for event in events:
                    self._apply_event(event, sequence, s, size, cache, key_hidden, columns, cropped)
                if is_key_token:
                    # Hide the plan step from the plan lane while it is written.
                    sequence.key_tokens.append(len(sequence.ids) - 1)
                    hide_new[s] = True
                    if sequence.dirty_from is None:
                        sequence.dirty_from = cropped + columns
                self._check_finished(sequence)

            for s in active:
                sequence = slots[s]
                if sequence.finish_reason is not None:
                    yield sequence.index, sequence.result()
                    slots[s] = None
                    valid[s] = False
                    key_hidden[s] = False
            active = [s for s in range(size) if slots[s] is not None]
            if not active:
                continue  # restart with an empty cache, or stop

            # ---- drop empty slots once no prompt is waiting ---------------
            if not pending and len(active) < size:
                index = torch.tensor(active, dtype=torch.long, device=device)
                rows = torch.cat([index + lane * size for lane in range(n_lanes)])
                _select_rows(cache, rows)
                valid, q_hidden, key_hidden = valid[index], q_hidden[index], key_hidden[index]
                next_position, hide_new = next_position[index], hide_new[index]
                chosen = [chosen[s] for s in active]
                slots = [slots[s] for s in active]
                size = len(active)
                active = list(range(size))

            # ---- feed the chosen tokens to every lane ---------------------
            is_active = torch.tensor([slots[s] is not None for s in range(size)], device=device)
            valid = torch.cat([valid, is_active.unsqueeze(1)], dim=1)
            q_hidden = torch.cat([q_hidden, torch.zeros_like(is_active).unsqueeze(1)], dim=1)
            key_hidden = torch.cat([key_hidden, hide_new.unsqueeze(1)], dim=1)
            columns += 1
            mask = self._lane_masks(valid, q_hidden, key_hidden)
            # An empty slot feeds a padding token that only attends to itself.
            idle = (~is_active).repeat(n_lanes)
            mask[idle, -1] = True
            mask = torch.cat([mask.new_ones((mask.shape[0], prefix[0])), mask], dim=1)
            tokens = torch.tensor(chosen, dtype=torch.long, device=device)
            logits, cache = self._forward(
                tokens.repeat(n_lanes).unsqueeze(1),
                mask.long(),
                cache,
                next_position.repeat(n_lanes).unsqueeze(1),
            )
            self.stats["forward_calls"] += 1
            next_position = next_position + is_active.long()

            # ---- admit waiting prompts into free slots --------------------
            free = [s for s in range(size) if slots[s] is None]
            if pending and len(free) >= refill_min:
                admitted = [pending.popleft() for _ in range(min(len(free), len(pending)))]
                free = free[: len(admitted)]
                fresh_cache, fresh_logits, fresh_valid, fresh_q, lengths = self._prefill(
                    [prompts[i] for i in admitted], prefix, device
                )
                width = fresh_valid.shape[1]
                if width > columns:
                    raise RuntimeError("prompt does not fit; prompts must be admitted longest first")
                slot_index = torch.tensor(free, dtype=torch.long, device=device)
                count = len(free)
                for lane, name in enumerate(self.lanes):
                    source = torch.arange(count, device=device) + (count if self._hides_question(name) else 0)
                    _write_rows(cache, slot_index + lane * size, columns - width, fresh_cache, source)
                    logits[(slot_index + lane * size).to(logits.device)] = fresh_logits[source.to(fresh_logits.device)]
                valid[slot_index] = False
                valid[slot_index, columns - width :] = fresh_valid
                q_hidden[slot_index] = False
                q_hidden[slot_index, columns - width :] = fresh_q
                key_hidden[slot_index] = False
                next_position[slot_index] = lengths
                for s, i in zip(free, admitted):
                    slots[s] = _Sequence(i, prompts[i], self.tokenizer, config)

            # ---- crop cache columns that no live sequence uses ------------
            live = torch.tensor([slots[s] is not None for s in range(size)], device=device)
            first_used = valid[live].float().argmax(dim=1).min().item()
            if first_used >= self.crop_threshold:
                _crop_left(cache, first_used)
                valid, q_hidden, key_hidden = valid[:, first_used:], q_hidden[:, first_used:], key_hidden[:, first_used:]
                columns -= first_used
                cropped += first_used

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _hides_question(self, lane: str) -> bool:
        return lane != "main"

    def _lane_masks(self, valid, q_hidden, key_hidden) -> torch.Tensor:
        masks = []
        for lane in self.lanes:
            mask = valid
            if self._hides_question(lane):
                mask = mask & ~q_hidden
            if lane == "plan":
                mask = mask & ~key_hidden
            masks.append(mask)
        return torch.cat(masks, dim=0)

    def _use_split_attention(self) -> bool:
        """Switch the model to split attention if it reproduces the model's own attention.

        The check runs a masked forward pass with the original attention
        function, then the same input through the shared-prefix path, and
        compares the logits. It runs once per model.
        """
        verified = getattr(self.model, "_atar_split_attention", None)
        if verified is not None:
            return verified
        device = self.model.get_input_embeddings().weight.device
        text = "Question: Tom has 3 apples and eats one. How many apples are left? Answer: Tom has 2 apples left."
        ids = torch.tensor([self.tokenizer.encode(text, add_special_tokens=False)[:24]], device=device)
        cut = ids.shape[1] // 2
        mask = torch.ones_like(ids)
        mask[0, cut + 2 : cut + 5] = 0  # hide a few tokens, as steering does
        agrees = False
        try:
            with torch.inference_mode():
                plain, _ = self._forward(ids, mask)
                unmasked, _ = self._forward(ids, torch.ones_like(ids))
                _, prefix = self._forward(ids[:, :cut], torch.ones_like(ids[:, :cut]))
                layers = [(layer.keys, layer.values) for layer in prefix.layers]
                if enable_split_attention(self.model):
                    positions = torch.arange(cut, ids.shape[1], device=device).unsqueeze(0)
                    split, _ = self._forward(ids[:, cut:], mask, shared_prefix_cache(layers, True), positions)
                    similarity = torch.cosine_similarity(plain, split, dim=-1).min().item()
                    # The masked pass must differ from the unmasked one, or the
                    # comparison would not show that the mask is applied.
                    mask_matters = torch.cosine_similarity(plain, unmasked, dim=-1).min().item() < similarity
                    agrees = similarity > 0.999 and plain.argmax(-1).equal(split.argmax(-1)) and mask_matters
        except Exception as error:  # an attention layout this module does not handle
            warnings.warn(f"split attention is unavailable for this model: {error!r}")
        if not agrees:
            disable_split_attention(self.model)
        self.model._atar_split_attention = agrees
        return agrees

    def _encode_prefix(self, prompts: Sequence[EncodedPrompt], device):
        """Compute the cached states of the token prefix that all prompts share.

        The prefix stops before the first anchor token and leaves every prompt
        at least one token, so each prompt still has a row-specific part.
        """
        length = common_prefix_length([p.input_ids for p in prompts])
        for prompt in prompts:
            length = min(length, len(prompt.input_ids) - 1)
            if prompt.question_spans:
                length = min(length, min(start for start, _ in prompt.question_spans))
        length = max(length, 0)
        if length == 0:
            ids = torch.tensor([prompts[0].input_ids[:1]], dtype=torch.long, device=device)
            _, cache = self._forward(ids, torch.ones_like(ids))
            layers = [(layer.keys[:, :, :0], layer.values[:, :, :0]) for layer in cache.layers]
        else:
            ids = torch.tensor([prompts[0].input_ids[:length]], dtype=torch.long, device=device)
            _, cache = self._forward(ids, torch.ones_like(ids))
            layers = [(layer.keys, layer.values) for layer in cache.layers]
        self.stats["prefix_tokens"] = length
        return length, layers

    def _prefill(self, prompts: Sequence[EncodedPrompt], prefix, device, capacity: int = 0):
        """Encode the row-specific part of prompts on top of the shared prefix.

        Two passes are computed per prompt: plain rows first, then rows with
        the question hidden. Returns the cache of
        those rows, last-position logits, the padding mask, the question mask
        and the next position id of each prompt.
        """
        prefix_length, prefix_layers = prefix
        count = len(prompts)
        suffixes = [p.input_ids[prefix_length:] for p in prompts]
        width = max(len(suffix) for suffix in suffixes)
        ids = torch.full((count, width), self.pad_token_id, dtype=torch.long, device=device)
        valid = torch.zeros((count, width), dtype=torch.bool, device=device)
        q_hidden = torch.zeros((count, width), dtype=torch.bool, device=device)
        positions = torch.zeros((count, width), dtype=torch.long, device=device)
        for row, (prompt, suffix) in enumerate(zip(prompts, suffixes)):
            pad = width - len(suffix)
            ids[row, pad:] = torch.tensor(suffix, dtype=torch.long, device=device)
            valid[row, pad:] = True
            # Real tokens continue the positions of the prefix without a gap.
            positions[row, pad:] = prefix_length + torch.arange(len(suffix), device=device)
            positions[row, :pad] = prefix_length
            for start, end in prompt.question_spans:
                q_hidden[row, pad + start - prefix_length : pad + end - prefix_length] = True
        ids, positions = torch.cat([ids, ids]), torch.cat([positions, positions])
        mask = torch.cat([valid, valid & ~q_hidden])
        mask = torch.cat([mask.new_ones((mask.shape[0], prefix_length)), mask], dim=1)
        empty = shared_prefix_cache(prefix_layers, self.split_attention, capacity=max(capacity, width))
        logits, cache = self._forward(ids, mask.long(), empty, positions)
        self.stats["prefill_calls"] += 1
        lengths = torch.tensor([len(p.input_ids) for p in prompts], dtype=torch.long, device=device)
        return cache, logits, valid, q_hidden, lengths

    def _apply_event(self, event, sequence: _Sequence, slot, size, cache, key_hidden, columns, cropped) -> None:
        """Update phase, anchors and strength of one sequence."""
        config = self.steering
        if event.kind == "plan_start":
            sequence.phase = "plan"
            sequence.key_tokens = []
            key_hidden[slot] = False
            if sequence.dirty_from is not None:
                # The old plan step is visible again: take the states that the
                # q lane computed with it visible.
                _copy_columns(
                    cache, self._lane_q * size + slot, self._lane_plan * size + slot, sequence.dirty_from - cropped, columns
                )
            sequence.dirty_from = None
        elif event.kind == "plan_end":
            confidence = sequence.plan_confidence()
            sequence.phase = "action"
            sequence.final_key = sequence.final_key or bool(_FINAL_ANSWER.search(event.text))
            sequence.strength = step_strength(confidence, config)
            sequence.trace.append(
                {
                    "plan": event.text,
                    "tokens": len(sequence.key_tokens),
                    "confidence": round(confidence, 6),
                    "strength": round(sequence.strength, 4),
                }
            )
        elif event.kind == "action_end":
            sequence.phase = "plan"
        elif event.kind == "finish":
            # A closed object ends the response only if it contains the final
            # answer; otherwise the model may continue with another object, or
            # state the answer after the object.
            sequence.closed_at = len(sequence.text)
            sequence.json_done = sequence.has_final_answer()

    def _choose(self, sequence: _Sequence, candidate: int) -> tuple[int, bool]:
        """Return the token to emit and whether the engine forced it."""
        if sequence.forced:
            token = sequence.forced.popleft()
            if not sequence.forced:
                sequence.answer_from = -1  # resolved after the token is appended
            return token, True
        if not self.ensure_final_answer or sequence.forced_used:
            return candidate, False
        trigger = None
        if candidate in self.eos_token_ids:
            trigger = "end"
        elif len(sequence.ids) >= self.max_new_tokens - self.answer_reserve:
            trigger = "end"
        if trigger is None or sequence.has_final_answer():
            return candidate, False
        if sequence.tracker.started:
            text = ('",\n  ' if sequence.tracker.inside_string else ",\n  ") + FINAL_ANSWER_KEY
        else:
            text = "\n" + FINAL_ANSWER_KEY
        sequence.forced = deque(self.tokenizer.encode(text, add_special_tokens=False))
        sequence.forced_used = True
        self.stats["forced_answers"] += 1
        token = sequence.forced.popleft()
        if not sequence.forced:
            sequence.answer_from = -1
        return token, True

    def _check_finished(self, sequence: _Sequence) -> None:
        if sequence.answer_from == -1:
            sequence.answer_from = len(sequence.text)
        elif sequence.answer_from is not None:
            sequence.answer_tokens += 1
            if _ANSWER_CLOSED.search(sequence.text[sequence.answer_from :]) or sequence.answer_tokens >= 96:
                sequence.finish_reason = "forced_answer"
                return
        if sequence.json_done:
            sequence.finish_reason = "json_end"
        elif len(sequence.ids) >= self.max_new_tokens:
            sequence.finish_reason = "length"


# ----------------------------------------------------------------------
# KV-cache surgery on the row-specific states of every layer.
# ----------------------------------------------------------------------
def _select_rows(cache, rows: torch.Tensor) -> None:
    for layer in cache.layers:
        layer.select_rows(rows)


def _crop_left(cache, count: int) -> None:
    for layer in cache.layers:
        layer.crop_left(count)


def _copy_columns(cache, source_row: int, target_row: int, start: int, end: int) -> None:
    if end <= start:
        return
    for layer in cache.layers:
        layer.copy_columns(source_row, target_row, start, end)


def _write_rows(cache, rows: torch.Tensor, start: int, fresh, fresh_rows: torch.Tensor) -> None:
    """Copy rows of a freshly computed cache into columns from ``start``."""
    for layer, new in zip(cache.layers, fresh.layers):
        layer.write_rows(rows, start, new, fresh_rows)


def suggest_batch_size(model, lanes: int, columns: int, fraction: float = 0.7, limit: int = 48) -> int:
    """Largest number of concurrent questions whose cache fits in free GPU memory.

    Every question needs ``lanes`` cache rows of up to ``columns`` row-specific
    tokens (question plus token budget). The estimate assumes the worst case in
    which a question uses its whole budget.
    """
    config = model.config
    layers = config.num_hidden_layers
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    element = next(model.parameters()).dtype.itemsize if next(model.parameters()).is_floating_point() else 2
    bytes_per_row = 2 * layers * heads * head_dim * max(element, 2) * columns
    devices = {parameter.device for parameter in model.parameters() if parameter.device.type == "cuda"}
    if not devices:
        return 4
    free = sum(torch.cuda.mem_get_info(device)[0] for device in devices)
    return int(max(1, min(limit, fraction * free // (lanes * bytes_per_row))))


def _eos_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    generation_config = getattr(model, "generation_config", None)
    eos = getattr(generation_config, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos:
        ids.update(int(i) for i in eos)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    for name in ("<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(name)
        if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
            ids.add(token_id)
    return ids
