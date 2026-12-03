"""High-level interface: load a model and solve questions with ATAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .engine import AtarEngine, Generation
from .prompts import atar_prompt, encode_prompt
from .steering import SteeringConfig
from .tasks import final_answer


def load_model(
    name: str,
    quantization: str = "none",
    dtype: str = "bfloat16",
    device_map: str = "auto",
    max_memory_gib: float | None = None,
):
    """Load a causal language model and its tokenizer.

    ``quantization="nf4"`` is the setting of the paper (4-bit NF4 weights with
    FP16 computation, needs ``bitsandbytes``); the default loads full weights
    in ``dtype``. ``max_memory_gib`` limits the weights placed on each GPU, which
    leaves room for the KV cache when a model is spread over several GPUs.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    kwargs: dict = {"device_map": device_map}
    if max_memory_gib is not None:
        kwargs["max_memory"] = {i: f"{max_memory_gib}GiB" for i in range(torch.cuda.device_count())}
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "none":
        kwargs["dtype"] = getattr(torch, dtype)
    else:
        raise ValueError(f"unknown quantization {quantization!r}")
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tokenizer


@dataclass
class Solution:
    question: str
    text: str  # the plan/action JSON written by the model
    answer: str | None  # the value of its "Final answer" entry
    steps: list[dict]  # per plan step: text, confidence and steering strength
    generation: Generation


class Atar:
    """Solve questions with attention-aligned reasoning.

    >>> atar = Atar.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    >>> solution = atar.solve("Mark buys 12 cars for $20,000 each and pays 10% tax. What does he pay?")[0]
    >>> solution.answer
    'The answer is $264,000.'
    """

    def __init__(
        self,
        model,
        tokenizer,
        steering: SteeringConfig | None = None,
        max_new_tokens: int = 1024,
        batch_size: int = 8,
        **engine_options,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.engine = AtarEngine(
            model,
            tokenizer,
            steering=steering,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            **engine_options,
        )

    @classmethod
    def from_pretrained(cls, name: str, quantization: str = "none", dtype: str = "bfloat16", **options) -> "Atar":
        model, tokenizer = load_model(name, quantization, dtype)
        return cls(model, tokenizer, **options)

    def solve(
        self,
        questions: str | Sequence[str],
        demonstrations: str = "",
        question_prefix: str = "Q: ",
        system: str | None = None,
    ) -> list[Solution]:
        """Answer one or more questions.

        ``demonstrations`` are optional few-shot examples in the plan/action
        JSON format (see ``atar/assets/fewshot/*.txt``).
        """
        if isinstance(questions, str):
            questions = [questions]
        prompts = [atar_prompt(question, demonstrations, question_prefix) for question in questions]
        encoded = [encode_prompt(self.tokenizer, prompt, system) for prompt in prompts]
        generations = self.engine.generate(encoded)
        return [
            Solution(question, generation.text, final_answer(generation.text), generation.trace, generation)
            for question, generation in zip(questions, generations)
        ]
