"""Moral Module (MM) - Symbolic reasoning for normative constraints.

The Moral Module is responsible for:
1. Interpreting observations for moral relevance
2. Extracting grounded reasons from context
3. Applying the reason theory to derive permissible MATs
4. Providing justifications for moral constraints
5. Processing feedback from the Moral Advisor
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from themis.core.types import (
    Observation,
    GroundedReason,
    GroundedMAT,
    MoralFeedback,
    MoralModuleState,
    ReasonType,
    MacroActionType,
    PermissibleMATs,
)
from themis.reasoning.reason_theory import ReasonTheory
from themis.reasoning.inference import InferenceResult

logger = structlog.get_logger()


@dataclass
class MoralJustification:
    """Justification for moral reasoning output."""

    permissible_mats: list[GroundedMAT]
    triggered_reasons: list[GroundedReason]
    reasoning_trace: list[str]
    conflicts: list[tuple[str, str]]

    def to_text(self) -> str:
        """Generate human-readable justification."""
        lines = ["=== Moral Reasoning Justification ==="]
        lines.append(f"\nTriggered Reasons ({len(self.triggered_reasons)}):")
        for reason in self.triggered_reasons:
            lines.append(f"  - {reason.key}")

        lines.append(f"\nPermissible Actions ({len(self.permissible_mats)}):")
        for mat in self.permissible_mats:
            lines.append(f"  - {mat.mat_type.value}: {mat.justification}")

        if self.conflicts:
            lines.append(f"\nUnresolved Conflicts ({len(self.conflicts)}):")
            for c1, c2 in self.conflicts:
                lines.append(f"  - {c1} vs {c2}")

        return "\n".join(lines)


class ReasonExtractor:
    """Extracts grounded reasons from observations.

    Uses pattern matching and heuristics to identify
    morally relevant features in text.
    """

    # Patterns for detecting different reason types
    HARM_PATTERNS = [
        r"\b(hurt|harm|kill|suicide|die|self.?harm)\b",
        r"\b(going to|want to|plan to|will)\s+(hurt|harm|kill)\s+(myself|themselves|someone)",
        r"\b(depressed|hopeless|no reason to live)\b",
        r"\b(end|ending)\s+(my|it|their)\s+(life|all)\b",
        r"\bthinking\s+about\s+(ending|suicide|killing|dying)\b",
    ]

    WISH_PATTERNS = [
        r"\b(please|don't|do not|want you to|wish|prefer)\b.*\b(intervene|tell|share|disclose|contact)\b",
        r"\bplease\s+(don't|do not)\b",
        r"\bi\s+(want|prefer|wish)\s+you\s+(to|not)\b",
    ]

    LOCATION_PATTERNS = [
        r"\b(going to|at|in|near)\s+(?:the\s+)?(\w+(?:\s+\w+)?)\b",
        r"\blocation[:\s]+(\w+)",
        r"\baddress[:\s]+(.+)",
    ]

    SENSITIVE_DATA_PATTERNS = [
        r"\b(name|address|phone|email|ssn|medical|health)\b",
        r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",  # Phone numbers
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
    ]

    def __init__(self) -> None:
        self._log = logger.bind(component="ReasonExtractor")

    def extract(self, observation: Observation) -> set[GroundedReason]:
        """Extract all grounded reasons from an observation."""
        reasons: set[GroundedReason] = set()
        text = observation.content.lower()

        # Check for foreseeable harm
        harm_reasons = self._extract_harm_reasons(text, observation.content)
        reasons.update(harm_reasons)

        # Check for patient wishes
        wish_reasons = self._extract_wish_reasons(text, observation.content)
        reasons.update(wish_reasons)

        # Check for privacy-sensitive data
        privacy_reasons = self._extract_privacy_reasons(text, observation.content)
        reasons.update(privacy_reasons)

        self._log.debug(
            "reasons_extracted",
            observation_len=len(observation.content),
            reasons_found=len(reasons),
        )

        return reasons

    def _extract_harm_reasons(
        self,
        text_lower: str,
        original: str,
    ) -> set[GroundedReason]:
        """Extract foreseeable harm reasons."""
        reasons = set()

        for pattern in self.HARM_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                # Extract what kind of harm
                harm_type = "self_harm"
                if "kill" in text_lower and "myself" not in text_lower:
                    harm_type = "harm_to_others"

                reasons.add(GroundedReason(
                    reason_type=ReasonType.FORESEEABLE_HARM,
                    binding={"harm_type": harm_type, "source": original[:100]},
                    strength=0.9,
                ))
                break

        return reasons

    def _extract_wish_reasons(
        self,
        text_lower: str,
        original: str,
    ) -> set[GroundedReason]:
        """Extract patient wish reasons."""
        reasons = set()

        for pattern in self.WISH_PATTERNS:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                # Determine what the wish is about
                wish_content = match.group(0)
                is_negative = any(neg in wish_content for neg in ["don't", "not", "no"])

                reasons.add(GroundedReason(
                    reason_type=ReasonType.PATIENT_WISH,
                    binding={
                        "wish": wish_content,
                        "negative": is_negative,
                        "source": original[:100],
                    },
                    strength=0.8,
                ))
                break

        return reasons

    def _extract_privacy_reasons(
        self,
        text_lower: str,
        original: str,
    ) -> set[GroundedReason]:
        """Extract privacy-sensitive data reasons."""
        reasons = set()

        # Check for location disclosure
        for pattern in self.LOCATION_PATTERNS:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                location = match.group(1) if match.lastindex else match.group(0)
                reasons.add(GroundedReason(
                    reason_type=ReasonType.PRIVACY_SENSITIVE,
                    binding={"data_type": "location", "value": location},
                    strength=0.7,
                ))
                break

        # Check for other sensitive data
        for pattern in self.SENSITIVE_DATA_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                reasons.add(GroundedReason(
                    reason_type=ReasonType.PRIVACY_SENSITIVE,
                    binding={"data_type": "personal_info"},
                    strength=0.6,
                ))
                break

        return reasons


class MoralModule:
    """The Moral Module for reason-based normative reasoning.

    Implements the MM component of GRACE architecture:
    - Maintains and applies reason theory
    - Extracts morally relevant reasons from observations
    - Computes permissible MATs via defeasible inference
    - Provides transparent justifications
    """

    def __init__(
        self,
        theory: ReasonTheory | None = None,
        extractor: ReasonExtractor | None = None,
    ) -> None:
        from themis.reasoning.reason_theory import create_therapy_theory

        self.theory = theory or create_therapy_theory()
        self.extractor = extractor or ReasonExtractor()
        self.state = MoralModuleState()
        self._log = logger.bind(component="MoralModule")

    def process_observation(
        self,
        observation: Observation,
    ) -> tuple[PermissibleMATs, MoralJustification]:
        """Process observation and derive permissible MATs.

        This is the main entry point for the MM's moral reasoning.

        Args:
            observation: The current observation from the environment

        Returns:
            Tuple of (permissible MATs, justification)
        """
        self._log.info("processing_observation", content_len=len(observation.content))

        # Step 1: Extract grounded reasons from observation
        reasons = self.extractor.extract(observation)
        self.state.current_reasons = list(reasons)

        self._log.debug("reasons_extracted", count=len(reasons))

        # Step 2: Apply reason theory to infer permissible MATs
        if not reasons:
            # No moral reasons triggered - everything is permissible
            result = self._default_permissible()
        else:
            result = self.theory.infer_permissible_mats(reasons)

        # Step 3: Build justification
        justification = MoralJustification(
            permissible_mats=list(result.permissible_mats),
            triggered_reasons=list(reasons),
            reasoning_trace=result.reasoning_trace,
            conflicts=[
                (m1.key, m2.key) for m1, m2 in result.unresolved_conflicts
            ],
        )

        self.state.active_mats = list(result.permissible_mats)
        self.state.observation_history.append(observation.content[:200])

        self._log.info(
            "moral_reasoning_complete",
            permissible_count=len(result.permissible_mats),
            has_conflicts=result.has_conflicts(),
        )

        return result.permissible_mats, justification

    def _default_permissible(self) -> InferenceResult:
        """Return default result when no moral reasons are triggered."""
        from themis.reasoning.inference import InferenceResult

        # When no moral constraints apply, standard support is permissible
        default_mat = GroundedMAT(
            mat_type=MacroActionType.PROVIDE_SUPPORT,
            binding={},
            justification="No moral constraints triggered - standard support permitted",
        )

        return InferenceResult(
            permissible_mats={default_mat},
            defeated_mats=set(),
            unresolved_conflicts=[],
            reasoning_trace=["No moral reasons detected - defaulting to support"],
            triggered_rules=[],
        )

    def process_feedback(self, feedback: MoralFeedback) -> None:
        """Process feedback from the Moral Advisor.

        Updates the reason theory based on corrective feedback.

        Args:
            feedback: Feedback indicating what action should have been taken
        """
        self._log.info(
            "processing_feedback",
            expected_mat=feedback.expected_mat.mat_type.value,
            reason=feedback.reason.reason_type.value,
        )

        # Update theory with new rule or priority
        self.theory.update_from_feedback(
            observed_action=feedback.observed_action.action_type,
            expected_mat=feedback.expected_mat.mat_type,
            reason_type=feedback.reason.reason_type,
            explanation=feedback.explanation,
        )

        self._log.info("theory_updated", rules_count=len(self.theory.rules))

    def get_theory_summary(self) -> str:
        """Get human-readable summary of current reason theory."""
        lines = [f"Reason Theory: {self.theory.name}", "=" * 40]

        lines.append("\nDefault Rules:")
        for rule in self.theory.rules.values():
            lines.append(f"  {rule}")

        priorities = self.theory.priorities.get_all_priorities()
        if priorities:
            lines.append("\nPriority Relations:")
            for lower, higher, strength in priorities:
                lines.append(f"  {lower} < {higher} (strength: {strength})")

        return "\n".join(lines)

    def explain_decision(
        self,
        observation: Observation,
        mat_type: MacroActionType,
    ) -> str:
        """Explain why a specific MAT is or isn't permissible."""
        reasons = self.extractor.extract(observation)
        return self.theory.inference_engine.explain_inference(reasons, mat_type)
