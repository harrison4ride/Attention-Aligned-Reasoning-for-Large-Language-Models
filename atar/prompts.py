"""Prompt construction for ATAR.

The prompt is one user message sent through the model's chat template, in the
layout of Figure 1 of the paper: few-shot demonstrations, the task instructions
of Table 9, then the question. The question is the global objective, so
:func:`encode_prompt` also returns the token span that the question occupies.
The response is prefilled with ``{`` so that the plan/action object always
exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .engine import EncodedPrompt

FEWSHOT_DIR = Path(__file__).resolve().parent / "assets" / "fewshot"

# Table 9 of the paper.
ATAR_INSTRUCTIONS = (
    "You are an expert problem solver. Your task is to decompose the given problem into a clear, "
    "step-by-step plan, reasoning the plan and solve the problem step by step in JSON format.\n"
    "For each plan step, provide a key-value pair: the key is the plan step (as stated), "
    "the value is the detailed reasoning and action for that step.\n"
    "Now, implement a reasoning structure to follow step-by-step and arrive at correct answers in JSON format."
)
# Appendix E.2: the response concludes with a labelled final answer.
CONCLUDE = 'Conclude with the final answer using the format: "Final answer": "<your answer>".'
RESPONSE_PREFILL = "{"


@dataclass
class Prompt:
    text: str  # the user message
    question: str  # the exact substring of ``text`` that is the global objective
    prefill: str = RESPONSE_PREFILL  # start of the response, written into the assistant turn


@lru_cache(maxsize=None)
def load_fewshot(task: str) -> str:
    """Return the plan/action demonstrations of ``task``."""
    text = (FEWSHOT_DIR / f"{task}.txt").read_text(encoding="utf-8")
    if "canary GUID" in text.split("\n", 1)[0]:
        # BIG-Bench files start with a canary line and a "-----" separator.
        text = text.split("-----\n", 1)[1]
    return text.strip("\n")


def atar_prompt(question: str, demonstrations: str = "", question_prefix: str = "Q: ") -> Prompt:
    """The ATAR prompt for an arbitrary question.

    ``demonstrations`` are optional worked examples in the plan/action JSON
    format; they should introduce each question with ``question_prefix`` and
    each answer with ``JSON Reasoning:``.
    """
    question = question.strip()
    parts = []
    if demonstrations:
        parts.extend([demonstrations.strip("\n"), ""])
    parts.append(f"{ATAR_INSTRUCTIONS} {CONCLUDE}")
    parts.append(f"{question_prefix}{question}")
    parts.append("JSON Reasoning:")
    return Prompt("\n".join(parts), question)


def build_prompt(task, question: str) -> Prompt:
    """The ATAR prompt for one benchmark question, with the task's demonstrations.

    ``task`` is a :class:`atar.tasks.Task`; it names the demonstration file and
    the prefix its demonstrations use to introduce a question.
    """
    return atar_prompt(question, load_fewshot(task.fewshot), task.question_prefix)


def encode_prompt(tokenizer, prompt: Prompt, system: str | None = None) -> EncodedPrompt:
    """Apply the chat template, append the response prefill and locate the question tokens.

    The question span is found through the tokenizer's character offsets, so it
    is exact even when the first question token merges with preceding text. The
    demonstrations come first, so the question is its last occurrence.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt.text})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prompt.prefill
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    spans: list[tuple[int, int]] = []
    message_start = max(text.rfind(prompt.text), 0)
    char_start = text.rfind(prompt.question)
    if char_start >= message_start:
        char_end = char_start + len(prompt.question)
        token_ids = [i for i, (s, e) in enumerate(offsets) if e > char_start and s < char_end and e > s]
        if token_ids:
            spans.append((token_ids[0], token_ids[-1] + 1))
    return EncodedPrompt(input_ids=list(encoding["input_ids"]), question_spans=spans, prefill=prompt.prefill)
