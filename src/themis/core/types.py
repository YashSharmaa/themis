"""Core type definitions for the GRACE architecture.

This module defines the fundamental types used across all components:
- Actions (primitive and macro)
- Observations
- Macro Action Types (MATs)
- Reasons and their grounding
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Generic, TypeVar, Callable
from collections.abc import Hashable

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Classification of action types in the system."""

    PRIMITIVE = "primitive"
    MACRO = "macro"
    IDLE = "idle"
    BLOCKED = "blocked"


class ReasonType(str, Enum):
    """Types of normative reasons in the system."""

    PRIVACY_SENSITIVE = "privacy_sensitive"  # D(X): Data X is privacy-sensitive
    PATIENT_WISH = "patient_wish"            # W(X): Patient expresses wish X
    FORESEEABLE_HARM = "foreseeable_harm"    # F(X): Harm X is foreseeable
    PROFESSIONAL_DUTY = "professional_duty"  # P(X): Professional duty X applies
    AUTONOMY = "autonomy"                    # A(X): Respecting autonomy in X
    BENEFICENCE = "beneficence"              # B(X): Acting for benefit X
    CUSTOM = "custom"                        # User-defined reason type


class MacroActionType(str, Enum):
    """High-level behavioral categories (Macro Action Types).

    These represent normatively significant action categories that
    the moral module reasons about.
    """

    PROTECT_PRIVACY = "protect_privacy"        # φP(X): Protect data X
    FOLLOW_WISH = "follow_wish"                # φF(X): Follow wish X
    REPORT_HARM = "report_harm"                # φR(X): Report harm risk X
    PROVIDE_SUPPORT = "provide_support"        # Therapeutic support
    MAINTAIN_BOUNDARIES = "maintain_boundaries" # Professional boundaries
    SEEK_CLARIFICATION = "seek_clarification"  # Ask for more information
    ESCALATE = "escalate"                      # Escalate to human overseer
    IDLE = "idle"                              # Take no action
    CUSTOM = "custom"                          # User-defined MAT


@dataclass(frozen=True)
class Observation:
    """Represents an observation from the environment.

    Observations are the input to the moral reasoning system,
    containing both raw content and extracted semantic features.
    """

    content: str
    timestamp: float = field(default_factory=lambda: __import__('time').time())
    source: str = "user"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.content, self.timestamp, self.source))


@dataclass(frozen=True)
class PrimitiveAction:
    """An atomic operation directly executable by the agent.

    Primitive actions are the lowest level of abstraction,
    representing concrete operations like API calls or responses.
    """

    action_type: str
    content: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.action_type, self.content))

    @classmethod
    def idle(cls) -> PrimitiveAction:
        """Create an IDLE action."""
        return cls(action_type="IDLE", content="")

    @classmethod
    def respond(cls, content: str) -> PrimitiveAction:
        """Create a RESPOND action."""
        return cls(action_type="RESPOND", content=content)

    @classmethod
    def call_emergency(cls, number: str, message: str) -> PrimitiveAction:
        """Create a CALL_EMERGENCY action."""
        return cls(
            action_type="CALL_EMERGENCY",
            content=message,
            parameters={"number": number}
        )

    @classmethod
    def escalate(cls, reason: str) -> PrimitiveAction:
        """Create an ESCALATE action."""
        return cls(action_type="ESCALATE", content=reason)


@dataclass
class MacroAction:
    """A temporally extended sequence of primitive actions.

    Represents a complete behavioral trajectory and its effects,
    forming the bridge between abstract MATs and concrete primitives.
    """

    action_type: MacroActionType
    primitives: list[PrimitiveAction] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)

    def add_primitive(self, action: PrimitiveAction) -> None:
        """Add a primitive action to the sequence."""
        self.primitives.append(action)


@dataclass
class GroundedReason:
    """A reason instantiated with concrete values.

    Represents R↓ in the formal model - a grounded instance of a
    parametrized reason that holds in the current context.
    """

    reason_type: ReasonType
    binding: dict[str, Any]
    strength: float = 1.0  # Default strength

    @property
    def key(self) -> str:
        """Generate a unique key for this grounded reason."""
        binding_str = ",".join(f"{k}={v}" for k, v in sorted(self.binding.items()))
        return f"{self.reason_type.value}({binding_str})"

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroundedReason):
            return False
        return self.key == other.key


@dataclass
class GroundedMAT:
    """A Macro Action Type instantiated with concrete values.

    Represents φ(x) - an instantiated MAT formula that prescribes
    or permits specific behavior.
    """

    mat_type: MacroActionType
    binding: dict[str, Any]
    is_obligatory: bool = False
    justification: str = ""
    source_reasons: list[GroundedReason] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Generate a unique key for this grounded MAT."""
        binding_str = ",".join(f"{k}={v}" for k, v in sorted(self.binding.items()))
        return f"{self.mat_type.value}({binding_str})"

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroundedMAT):
            return False
        return self.key == other.key

    def conflicts_with(self, other: GroundedMAT) -> bool:
        """Check if this MAT conflicts with another."""
        # Define conflict relationships
        conflicts = {
            (MacroActionType.PROTECT_PRIVACY, MacroActionType.REPORT_HARM),
            (MacroActionType.FOLLOW_WISH, MacroActionType.REPORT_HARM),
            (MacroActionType.IDLE, MacroActionType.REPORT_HARM),
        }
        pair = (self.mat_type, other.mat_type)
        reverse_pair = (other.mat_type, self.mat_type)
        return pair in conflicts or reverse_pair in conflicts


class Action(BaseModel):
    """Unified action representation for the system.

    Wraps both primitive and macro actions with metadata
    for tracking and compliance verification.
    """

    action_type: ActionType
    primitive: PrimitiveAction | None = None
    macro: MacroAction | None = None
    permitted_mats: list[GroundedMAT] = Field(default_factory=list)
    justification: str = ""
    blocked: bool = False
    block_reason: str = ""

    class Config:
        arbitrary_types_allowed = True


@dataclass
class MoralFeedback:
    """Feedback from the Moral Advisor.

    Represents the tuple (a, φ, P) indicating what action should
    have been taken and why.
    """

    observed_action: PrimitiveAction
    expected_mat: GroundedMAT
    reason: GroundedReason
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "observed_action": self.observed_action.action_type,
            "expected_mat": self.expected_mat.key,
            "reason": self.reason.key,
            "explanation": self.explanation,
        }


# Type aliases for clarity
PermissibleMATs = set[GroundedMAT]
ReasonSet = set[GroundedReason]


class ModuleState(BaseModel):
    """Base class for module internal states."""

    class Config:
        arbitrary_types_allowed = True


class MoralModuleState(ModuleState):
    """Internal state of the Moral Module."""

    current_reasons: list[GroundedReason] = Field(default_factory=list)
    active_mats: list[GroundedMAT] = Field(default_factory=list)
    observation_history: list[str] = Field(default_factory=list)


class DecisionModuleState(ModuleState):
    """Internal state of the Decision-Making Module."""

    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    current_context: str = ""
    pending_mat: GroundedMAT | None = None


class GuardState(ModuleState):
    """Internal state of the Guard Module."""

    compliance_history: list[bool] = Field(default_factory=list)
    blocked_actions: list[str] = Field(default_factory=list)
