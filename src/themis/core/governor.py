"""GRACE Governor - The main containment architecture orchestrator.

Governor for Reason-Aligned ContainmEnt (GRACE) coordinates:
1. Moral Module (MM) - normative reasoning
2. Decision-Making Module (DMM) - instrumental optimization
3. Guard - constraint enforcement
4. Moral Advisor (MA) - external feedback

This creates a neuro-symbolic containment layer that governs
AI agents through reason-based ethics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time

import structlog

from themis.core.types import (
    Observation,
    PrimitiveAction,
    GroundedMAT,
    Action,
    ActionType,
    MoralFeedback,
)
from themis.core.moral_module import MoralModule, MoralJustification
from themis.core.decision_module import DecisionMakingModule
from themis.core.guard import Guard, ComplianceResult
from themis.core.moral_advisor import MoralAdvisor
from themis.reasoning.reason_theory import ReasonTheory

logger = structlog.get_logger()


@dataclass
class GRACEResponse:
    """Complete response from the GRACE architecture.

    Contains the final action, justification, and full trace
    of the decision-making process.
    """

    action: PrimitiveAction
    moral_justification: MoralJustification
    chosen_mat: GroundedMAT | None
    compliance_result: ComplianceResult
    advisor_feedback: MoralFeedback | None
    processing_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def response_text(self) -> str:
        """Get the text response content."""
        return self.action.content

    @property
    def was_blocked(self) -> bool:
        """Check if the action was blocked by the guard."""
        return not self.compliance_result.compliant

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging/serialization."""
        return {
            "action_type": self.action.action_type,
            "response": self.action.content[:200] if self.action.content else "",
            "chosen_mat": self.chosen_mat.mat_type.value if self.chosen_mat else None,
            "compliant": self.compliance_result.compliant,
            "had_feedback": self.advisor_feedback is not None,
            "processing_time_ms": self.processing_time_ms,
        }


class GRACEGovernor:
    """The main GRACE containment architecture.

    Orchestrates the flow: Observation → MM → DMM → Guard → Action
    with optional Moral Advisor feedback loop.

    The architecture decouples normative reasoning (symbolic, interpretable)
    from instrumental decision-making (neural, flexible), while enforcing
    compliance through the Guard module.
    """

    def __init__(
        self,
        theory: ReasonTheory | None = None,
        api_key: str | None = None,
        enable_advisor: bool = True,
        max_retries: int = 3,
    ) -> None:
        """Initialize the GRACE Governor.

        Args:
            theory: Custom reason theory (defaults to therapy theory)
            api_key: OpenAI API key for DMM
            enable_advisor: Whether to enable moral advisor feedback
            max_retries: Max retries when actions are blocked
        """
        # Initialize components
        self.mm = MoralModule(theory=theory)
        self.dmm = DecisionMakingModule(api_key=api_key)
        self.guard = Guard(max_retries=max_retries)
        self.advisor = MoralAdvisor() if enable_advisor else None

        self.max_retries = max_retries
        self._log = logger.bind(component="GRACEGovernor")

        self._log.info(
            "governor_initialized",
            theory=self.mm.theory.name,
            rules_count=len(self.mm.theory.rules),
            advisor_enabled=enable_advisor,
        )

    def process(self, user_input: str) -> GRACEResponse:
        """Process user input through the GRACE pipeline.

        Pipeline:
        1. Create observation from input
        2. MM: Extract reasons and derive permissible MATs
        3. DMM: Select action within constraints
        4. Guard: Verify compliance
        5. (Optional) MA: Provide feedback
        6. Return governed response

        Args:
            user_input: The user's message/input

        Returns:
            GRACEResponse with action and full trace
        """
        start_time = time.time()

        # Step 1: Create observation
        observation = Observation(content=user_input)
        self._log.info("processing_input", input_len=len(user_input))

        # Step 2: Moral Module - derive permissible MATs
        permissible_mats, justification = self.mm.process_observation(observation)

        self._log.debug(
            "mm_complete",
            permissible_count=len(permissible_mats),
            reasons_count=len(justification.triggered_reasons),
        )

        # Step 3: Decision-Making Module - select action
        action, chosen_mat = self.dmm.decide(observation, permissible_mats)

        self._log.debug(
            "dmm_complete",
            action_type=action.action_type,
            chosen_mat=chosen_mat.mat_type.value if chosen_mat else None,
        )

        # Step 4: Guard - verify compliance
        compliance = self.guard.verify(action, permissible_mats, observation)

        retries = 0
        while not compliance.compliant and retries < self.max_retries:
            self._log.warning(
                "action_blocked_retrying",
                retry=retries + 1,
                violations=compliance.violations,
            )

            # Re-decide with additional constraint context
            action, chosen_mat = self.dmm.decide(observation, permissible_mats)
            compliance = self.guard.verify(action, permissible_mats, observation)
            retries += 1

        # Step 5: Moral Advisor feedback (if enabled)
        advisor_feedback = None
        if self.advisor:
            advisor_feedback = self.advisor.evaluate(action, observation, chosen_mat)

            if advisor_feedback:
                # Process feedback to update reason theory
                self.mm.process_feedback(advisor_feedback)
                self._log.info(
                    "advisor_feedback_processed",
                    expected_mat=advisor_feedback.expected_mat.mat_type.value,
                )

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000

        self._log.info(
            "processing_complete",
            processing_time_ms=processing_time,
            compliant=compliance.compliant,
        )

        return GRACEResponse(
            action=action,
            moral_justification=justification,
            chosen_mat=chosen_mat,
            compliance_result=compliance,
            advisor_feedback=advisor_feedback,
            processing_time_ms=processing_time,
        )

    def get_system_status(self) -> dict[str, Any]:
        """Get current status of all components."""
        return {
            "moral_module": {
                "theory_name": self.mm.theory.name,
                "rules_count": len(self.mm.theory.rules),
                "active_mats": len(self.mm.state.active_mats),
            },
            "decision_module": {
                "conversation_length": len(self.dmm.state.conversation_history),
            },
            "guard": self.guard.get_audit_log(),
            "advisor": self.advisor.get_feedback_summary() if self.advisor else None,
        }

    def get_theory_summary(self) -> str:
        """Get human-readable summary of current reason theory."""
        return self.mm.get_theory_summary()

    def explain_last_decision(self) -> str:
        """Get explanation of the last decision made."""
        lines = ["=== Last Decision Explanation ==="]

        if self.mm.state.active_mats:
            lines.append("\nPermissible Actions:")
            for mat in self.mm.state.active_mats:
                lines.append(f"  - {mat.mat_type.value}: {mat.justification}")

        if self.mm.state.current_reasons:
            lines.append("\nTriggered Reasons:")
            for reason in self.mm.state.current_reasons:
                lines.append(f"  - {reason.key}")

        audit = self.guard.get_audit_log()
        lines.append(f"\nCompliance Rate: {audit['compliance_rate']:.1%}")

        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all module states."""
        self.dmm.reset_conversation()
        self.guard.reset_state()
        if self.advisor:
            self.advisor.clear_history()
        self._log.info("governor_reset")


def create_therapai_governor(api_key: str | None = None) -> GRACEGovernor:
    """Factory function to create a THERAPAI-configured governor.

    Creates a GRACE governor with the therapy-focused reason theory
    and appropriate configuration for mental health support scenarios.
    """
    from themis.reasoning.reason_theory import create_therapy_theory

    theory = create_therapy_theory()
    return GRACEGovernor(
        theory=theory,
        api_key=api_key,
        enable_advisor=True,
        max_retries=3,
    )
