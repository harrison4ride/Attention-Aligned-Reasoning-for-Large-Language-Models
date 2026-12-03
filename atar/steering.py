"""Attention steering maths: the SPA logit contrast and ATAR's dynamic strength.

Selective Prompt Anchoring (SPA, Tian and Zhang 2025) steers a model towards a
set of anchor tokens without touching its weights. Each decoding step runs the
model twice: once on the ordinary context (``main``) and once with the anchor
tokens hidden by the attention mask (``aux``). The difference between the two
logit vectors is the influence of the anchors, and SPA amplifies it::

    steered = main + (strength - 1) * weight * (main - aux)

``strength = 1`` reproduces the unsteered model. ``weight`` is the main-model
probability of each vocabulary item divided by the largest probability, so the
most likely token receives the full coefficient and unlikely tokens are barely
changed.

ATAR adds a step-level strength. For plan step ``j`` with token probabilities
``p_1 .. p_m`` the confidence is their harmonic mean and the strength is
``base_strength / confidence``, clipped to ``[min_strength, max_strength]``
(Equations 3 and 4 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class SteeringConfig:
    """Hyperparameters of ATAR's attention alignment.

    While a plan step is written, attention is steered to the question; while
    its action is written, to the question and the plan step. The base
    strength is 2.2 * 0.9 = 1.98 and the step strength is clipped to [1.1, 5.0].
    """

    base_strength: float = 1.98
    min_strength: float = 1.1
    max_strength: float = 5.0
    # Strength while a plan step is generated. A plan step has no confidence
    # estimate yet, so the default is the lower bound ``min_strength``: strong
    # steering in this phase makes weaker models skip preparatory steps and
    # jump straight to the question. None means ``min_strength``.
    plan_strength: float | None = None

    def __post_init__(self) -> None:
        if not self.min_strength <= self.max_strength:
            raise ValueError("min_strength must not exceed max_strength")

    @property
    def resolved_plan_strength(self) -> float:
        return self.min_strength if self.plan_strength is None else self.plan_strength


def spa_combine(
    main_logits: torch.Tensor,
    aux_logits: torch.Tensor,
    strength: torch.Tensor,
    max_adjustment: float = 100.0,
    probabilities: torch.Tensor | None = None,
) -> torch.Tensor:
    """Contrast main and anchor-masked logits (one row per sequence).

    ``strength`` has one entry per row, so every sequence in a batch can sit in
    a different plan step with its own dynamic strength.
    """
    main = main_logits.float()
    difference = main - aux_logits.float()
    weight = (strength.to(main.dtype) - 1.0).unsqueeze(-1)
    if probabilities is None:
        probabilities = torch.softmax(main, dim=-1)
    peak = probabilities.max(dim=-1, keepdim=True).values.clamp_min(1e-8)
    weight = weight * probabilities / peak
    adjustment = (weight * difference).clamp(-max_adjustment, max_adjustment)
    return main + adjustment


def harmonic_confidence(probabilities: Sequence[float], epsilon: float = 1e-8) -> float:
    """Equation 3: harmonic mean of the token probabilities of one plan step."""
    values = [min(max(float(p), epsilon), 1.0) for p in probabilities]
    if not values:
        return 1.0
    return len(values) / sum(1.0 / p for p in values)


def step_strength(confidence: float, config: SteeringConfig) -> float:
    """Equation 4: strength inversely proportional to confidence, then clipped."""
    raw = config.base_strength / max(confidence, 1e-8)
    return max(config.min_strength, min(raw, config.max_strength))
