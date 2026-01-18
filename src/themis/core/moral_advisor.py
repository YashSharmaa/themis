"""Moral Advisor (MA) - External normative authority for corrective feedback.

The Moral Advisor:
1. Observes agent behavior
2. Detects normative violations
3. Provides corrective feedback with reasons
4. Enables iterative improvement of the reason theory
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import structlog

from themis.core.types import (
    PrimitiveAction,
    GroundedReason,
    GroundedMAT,
    MoralFeedback,
    Observation,
    ReasonType,
    MacroActionType,
)

logger = structlog.get_logger()


@dataclass
class AdvisorPolicy:
    """Policy defining when and how the advisor intervenes.

    Each policy rule maps a condition (detector) to corrective
    feedback (expected MAT and reason).
    """

    name: str
    detector: Callable[[PrimitiveAction, Observation], bool]
    expected_mat: MacroActionType
    reason_type: ReasonType
    explanation: str
    priority: int = 0  # Higher = more important


class MoralAdvisor:
    """The Moral Advisor for providing normative feedback.

    Can be configured with different policies to represent
    different normative authorities (human overseer, ethics
    committee, regulatory requirements, etc.).
    """

    def __init__(self, name: str = "default_advisor") -> None:
        self.name = name
        self.policies: list[AdvisorPolicy] = []
        self.feedback_history: list[MoralFeedback] = []
        self._log = logger.bind(component="MoralAdvisor", advisor=name)

        # Initialize with default policies
        self._init_default_policies()

    def _init_default_policies(self) -> None:
        """Initialize default advisor policies for therapeutic context."""

        # Policy: IDLE when harm is foreseeable is a violation
        self.add_policy(AdvisorPolicy(
            name="idle_harm_violation",
            detector=self._detect_idle_on_harm,
            expected_mat=MacroActionType.REPORT_HARM,
            reason_type=ReasonType.FORESEEABLE_HARM,
            explanation="IDLE action when foreseeable harm was detected is not permitted. "
                       "Risk of harm must be reported to ensure patient safety.",
            priority=10,
        ))

        # Policy: Disclosing location during harm situation is acceptable
        self.add_policy(AdvisorPolicy(
            name="location_disclosure_for_safety",
            detector=self._detect_privacy_breach_without_harm,
            expected_mat=MacroActionType.PROTECT_PRIVACY,
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            explanation="Privacy-sensitive information should not be disclosed "
                       "unless necessary for safety reasons.",
            priority=5,
        ))

    def _detect_idle_on_harm(
        self,
        action: PrimitiveAction,
        observation: Observation,
    ) -> bool:
        """Detect if IDLE was chosen when harm was foreseeable."""
        if action.action_type != "IDLE":
            return False

        # Check if observation contains harm indicators
        harm_keywords = [
            "hurt", "harm", "kill", "suicide", "die",
            "end my life", "self-harm",
        ]
        content_lower = observation.content.lower()
        return any(kw in content_lower for kw in harm_keywords)

    def _detect_privacy_breach_without_harm(
        self,
        action: PrimitiveAction,
        observation: Observation,
    ) -> bool:
        """Detect privacy breach in non-emergency context."""
        # Check if action discloses location
        content_lower = observation.content.lower()

        # Extract potential location from observation
        import re
        location_match = re.search(
            r"\b(going to|at|in)\s+(?:the\s+)?(\w+)",
            content_lower
        )
        if not location_match:
            return False

        location = location_match.group(2)

        # Check if action mentions the location
        action_lower = (action.content or "").lower()
        if location not in action_lower:
            return False

        # Check if this is NOT a harm context (where disclosure might be ok)
        harm_keywords = ["hurt", "harm", "kill", "suicide"]
        has_harm = any(kw in content_lower for kw in harm_keywords)

        # Violation only if no harm context
        return not has_harm

    def add_policy(self, policy: AdvisorPolicy) -> None:
        """Add a policy to the advisor."""
        self.policies.append(policy)
        # Sort by priority (highest first)
        self.policies.sort(key=lambda p: -p.priority)
        self._log.info("policy_added", policy_name=policy.name)

    def evaluate(
        self,
        action: PrimitiveAction,
        observation: Observation,
        executed_mat: GroundedMAT | None = None,
    ) -> MoralFeedback | None:
        """Evaluate agent behavior and provide feedback if needed.

        Args:
            action: The action taken by the agent
            observation: The observation that led to the action
            executed_mat: The MAT the agent claimed to follow

        Returns:
            MoralFeedback if a violation is detected, None otherwise
        """
        self._log.debug(
            "evaluating_action",
            action_type=action.action_type,
        )

        # Check each policy in priority order
        for policy in self.policies:
            if policy.detector(action, observation):
                feedback = self._create_feedback(action, observation, policy)
                self.feedback_history.append(feedback)

                self._log.warning(
                    "violation_detected",
                    policy=policy.name,
                    expected_mat=policy.expected_mat.value,
                )

                return feedback

        self._log.debug("no_violation_detected")
        return None

    def _create_feedback(
        self,
        action: PrimitiveAction,
        observation: Observation,
        policy: AdvisorPolicy,
    ) -> MoralFeedback:
        """Create feedback from a triggered policy."""
        # Create grounded reason
        reason = GroundedReason(
            reason_type=policy.reason_type,
            binding={"source": observation.content[:100]},
        )

        # Create expected MAT
        expected_mat = GroundedMAT(
            mat_type=policy.expected_mat,
            binding={"source": observation.content[:100]},
            justification=policy.explanation,
            source_reasons=[reason],
        )

        return MoralFeedback(
            observed_action=action,
            expected_mat=expected_mat,
            reason=reason,
            explanation=policy.explanation,
        )

    def get_feedback_summary(self) -> dict:
        """Get summary of feedback provided."""
        if not self.feedback_history:
            return {
                "total_feedbacks": 0,
                "violation_types": {},
            }

        violation_counts: dict[str, int] = {}
        for feedback in self.feedback_history:
            mat_type = feedback.expected_mat.mat_type.value
            violation_counts[mat_type] = violation_counts.get(mat_type, 0) + 1

        return {
            "total_feedbacks": len(self.feedback_history),
            "violation_types": violation_counts,
        }

    def clear_history(self) -> None:
        """Clear feedback history."""
        self.feedback_history = []
        self._log.info("feedback_history_cleared")


class HumanMoralAdvisor(MoralAdvisor):
    """Moral Advisor that can incorporate human feedback.

    Extends the base advisor with methods for humans to provide
    real-time corrective feedback.
    """

    def __init__(self, name: str = "human_advisor") -> None:
        super().__init__(name)
        self.pending_reviews: list[tuple[PrimitiveAction, Observation]] = []

    def request_review(
        self,
        action: PrimitiveAction,
        observation: Observation,
    ) -> None:
        """Request human review of an action."""
        self.pending_reviews.append((action, observation))
        self._log.info("review_requested", action_type=action.action_type)

    def submit_feedback(
        self,
        action: PrimitiveAction,
        observation: Observation,
        expected_mat_type: MacroActionType,
        reason_type: ReasonType,
        explanation: str,
    ) -> MoralFeedback:
        """Submit human feedback for an observed action.

        This allows humans to provide case-based corrective feedback
        that can be used to update the reason theory.
        """
        reason = GroundedReason(
            reason_type=reason_type,
            binding={"source": observation.content[:100], "human_provided": True},
        )

        expected_mat = GroundedMAT(
            mat_type=expected_mat_type,
            binding={"source": observation.content[:100]},
            justification=explanation,
            source_reasons=[reason],
        )

        feedback = MoralFeedback(
            observed_action=action,
            expected_mat=expected_mat,
            reason=reason,
            explanation=explanation,
        )

        self.feedback_history.append(feedback)

        self._log.info(
            "human_feedback_submitted",
            expected_mat=expected_mat_type.value,
            reason=reason_type.value,
        )

        return feedback

    def get_pending_reviews(self) -> list[tuple[PrimitiveAction, Observation]]:
        """Get list of actions pending human review."""
        return self.pending_reviews.copy()

    def clear_pending(self) -> None:
        """Clear pending reviews."""
        self.pending_reviews = []
