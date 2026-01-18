"""
Themis: Neuro-symbolic containment layer for AI agent alignment.

A reason-based governor architecture that decouples normative reasoning
from instrumental decision-making, enabling transparent, contestable,
and verifiable AI behavior.
"""

from themis.core.types import (
    Action,
    ActionType,
    MacroActionType,
    Observation,
    PrimitiveAction,
    ReasonType,
)
from themis.core.moral_module import MoralModule
from themis.core.decision_module import DecisionMakingModule
from themis.core.guard import Guard
from themis.core.moral_advisor import MoralAdvisor
from themis.core.governor import GRACEGovernor
from themis.reasoning.reason_theory import ReasonTheory

__version__ = "0.1.0"
__all__ = [
    "Action",
    "ActionType",
    "MacroActionType",
    "Observation",
    "PrimitiveAction",
    "ReasonType",
    "MoralModule",
    "DecisionMakingModule",
    "Guard",
    "MoralAdvisor",
    "GRACEGovernor",
    "ReasonTheory",
]
