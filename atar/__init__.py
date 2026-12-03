"""ATAR: Attention-Aligned Reasoning for Large Language Models."""

from .api import Atar, Solution, load_model
from .engine import AtarEngine, EncodedPrompt, Generation
from .steering import SteeringConfig, harmonic_confidence, spa_combine, step_strength
from .tracker import PlanActionTracker, TrackerEvent

__version__ = "1.0.0"

__all__ = [
    "Atar",
    "AtarEngine",
    "EncodedPrompt",
    "Generation",
    "PlanActionTracker",
    "Solution",
    "SteeringConfig",
    "TrackerEvent",
    "harmonic_confidence",
    "load_model",
    "spa_combine",
    "step_strength",
]
