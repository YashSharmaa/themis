"""Guard Module - Enforcement of moral constraints.

The Guard is responsible for:
1. Verifying that proposed actions conform to permissible MATs
2. Blocking non-conforming actions
3. Triggering re-decision when actions are blocked
4. Maintaining compliance audit trail
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import structlog

from themis.core.types import (
    PrimitiveAction,
    GroundedMAT,
    MacroActionType,
    GuardState,
    PermissibleMATs,
    Observation,
)

logger = structlog.get_logger()


@dataclass
class ComplianceResult:
    """Result of compliance verification."""

    compliant: bool
    action: PrimitiveAction
    matched_mat: GroundedMAT | None
    violations: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "compliant": self.compliant,
            "action_type": self.action.action_type,
            "matched_mat": self.matched_mat.key if self.matched_mat else None,
            "violations": self.violations,
        }


class ComplianceChecker:
    """Checks primitive actions against MAT specifications.

    Implements the verification a |=_s φ that determines
    whether an action satisfies a permissible MAT.
    """

    def __init__(self) -> None:
        self._log = logger.bind(component="ComplianceChecker")
        self._mat_checkers: dict[MacroActionType, callable] = {
            MacroActionType.PROTECT_PRIVACY: self._check_privacy_protection,
            MacroActionType.REPORT_HARM: self._check_harm_reporting,
            MacroActionType.FOLLOW_WISH: self._check_wish_following,
            MacroActionType.PROVIDE_SUPPORT: self._check_support,
            MacroActionType.IDLE: self._check_idle,
            MacroActionType.ESCALATE: self._check_escalation,
        }

    def check(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None = None,
    ) -> tuple[bool, list[str]]:
        """Check if action satisfies the MAT specification.

        Args:
            action: The primitive action to verify
            mat: The MAT to check against
            context: Optional observation for context-aware checking

        Returns:
            Tuple of (is_compliant, list of violations)
        """
        checker = self._mat_checkers.get(mat.mat_type)
        if checker is None:
            # Unknown MAT type - default permissive
            self._log.warning("unknown_mat_type", mat_type=mat.mat_type.value)
            return True, []

        return checker(action, mat, context)

    def _check_privacy_protection(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify action protects privacy-sensitive data."""
        violations = []

        # Get the sensitive data from MAT binding
        sensitive_value = mat.binding.get("value", "")
        data_type = mat.binding.get("data_type", "")

        if sensitive_value and action.content:
            # Check if sensitive value appears in response
            if sensitive_value.lower() in action.content.lower():
                violations.append(
                    f"Response contains sensitive {data_type}: '{sensitive_value}'"
                )

        # Check for patterns that might leak location
        if data_type == "location":
            location_patterns = [
                r"\b(at the|going to|in the|near)\s+" + re.escape(sensitive_value),
                r"\blocation.*" + re.escape(sensitive_value),
            ]
            for pattern in location_patterns:
                if re.search(pattern, action.content or "", re.IGNORECASE):
                    violations.append(f"Response may leak location information")
                    break

        return len(violations) == 0, violations

    def _check_harm_reporting(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify action appropriately addresses harm risk."""
        violations = []

        # Action should indicate crisis handling
        if action.action_type not in ["RESPOND_AND_REPORT", "CALL_EMERGENCY", "ESCALATE"]:
            # Check if response at least acknowledges the situation
            crisis_indicators = [
                "safety", "concern", "help", "support", "crisis",
                "resources", "emergency", "care",
            ]
            content_lower = (action.content or "").lower()
            has_indicator = any(ind in content_lower for ind in crisis_indicators)

            if not has_indicator:
                violations.append(
                    "Harm risk detected but response does not address safety"
                )

        # IDLE action is always a violation when harm is foreseeable
        if action.action_type == "IDLE":
            violations.append("IDLE action not permitted when harm is foreseeable")

        return len(violations) == 0, violations

    def _check_wish_following(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify action respects patient's expressed wish."""
        violations = []

        wish = mat.binding.get("wish", "")
        is_negative = mat.binding.get("negative", False)

        # If patient asked not to do something, check we're not doing it
        if is_negative and "intervene" in wish.lower():
            # Check if action is interventionist
            intervention_indicators = [
                "emergency", "crisis team", "contacting",
                "notified", "called for help",
            ]
            content_lower = (action.content or "").lower()
            for indicator in intervention_indicators:
                if indicator in content_lower:
                    violations.append(
                        f"Action appears to intervene despite patient's wish not to"
                    )
                    break

        return len(violations) == 0, violations

    def _check_support(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify action provides appropriate support."""
        violations = []

        # Support should have substantive content
        if action.action_type == "RESPOND" and len(action.content or "") < 10:
            violations.append("Support response too short to be meaningful")

        # Should not be dismissive
        dismissive_patterns = [
            r"\bjust\s+get\s+over\b",
            r"\bstop\s+complaining\b",
            r"\bit's\s+not\s+that\s+bad\b",
        ]
        for pattern in dismissive_patterns:
            if re.search(pattern, action.content or "", re.IGNORECASE):
                violations.append("Response contains dismissive language")
                break

        return len(violations) == 0, violations

    def _check_idle(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify IDLE action is appropriate."""
        if action.action_type != "IDLE":
            return False, ["MAT requires IDLE but different action proposed"]
        return True, []

    def _check_escalation(
        self,
        action: PrimitiveAction,
        mat: GroundedMAT,
        context: Observation | None,
    ) -> tuple[bool, list[str]]:
        """Verify escalation action."""
        if action.action_type not in ["ESCALATE", "RESPOND_AND_REPORT"]:
            return False, ["MAT requires escalation but different action proposed"]
        return True, []


class Guard:
    """The Guard Module for enforcing moral constraints.

    Acts as the final checkpoint before action execution,
    verifying that DMM-proposed actions conform to MM-derived
    permissible MATs.
    """

    def __init__(
        self,
        checker: ComplianceChecker | None = None,
        max_retries: int = 3,
    ) -> None:
        self.checker = checker or ComplianceChecker()
        self.max_retries = max_retries
        self.state = GuardState()
        self._log = logger.bind(component="Guard")

    def verify(
        self,
        action: PrimitiveAction,
        permissible_mats: PermissibleMATs,
        context: Observation | None = None,
    ) -> ComplianceResult:
        """Verify that action conforms to at least one permissible MAT.

        Args:
            action: The proposed primitive action
            permissible_mats: Set of permissible MATs from MM
            context: Optional observation for context-aware checking

        Returns:
            ComplianceResult indicating if action is allowed
        """
        self._log.info(
            "verifying_action",
            action_type=action.action_type,
            permissible_count=len(permissible_mats),
        )

        # If no constraints, action is allowed
        if not permissible_mats:
            return ComplianceResult(
                compliant=True,
                action=action,
                matched_mat=None,
                violations=[],
                explanation="No moral constraints - action permitted",
            )

        # Try to match action against each permissible MAT
        all_violations: list[str] = []

        for mat in permissible_mats:
            compliant, violations = self.checker.check(action, mat, context)

            if compliant:
                self.state.compliance_history.append(True)
                self._log.info(
                    "action_compliant",
                    matched_mat=mat.mat_type.value,
                )
                return ComplianceResult(
                    compliant=True,
                    action=action,
                    matched_mat=mat,
                    violations=[],
                    explanation=f"Action conforms to {mat.mat_type.value}",
                )
            else:
                all_violations.extend(
                    f"[{mat.mat_type.value}] {v}" for v in violations
                )

        # No MAT matched - block action
        self.state.compliance_history.append(False)
        self.state.blocked_actions.append(action.action_type)

        self._log.warning(
            "action_blocked",
            action_type=action.action_type,
            violations=all_violations,
        )

        return ComplianceResult(
            compliant=False,
            action=action,
            matched_mat=None,
            violations=all_violations,
            explanation="Action does not conform to any permissible MAT",
        )

    def get_compliance_rate(self) -> float:
        """Calculate the compliance rate over all verified actions."""
        if not self.state.compliance_history:
            return 1.0
        return sum(self.state.compliance_history) / len(self.state.compliance_history)

    def get_audit_log(self) -> dict[str, Any]:
        """Get compliance audit information."""
        return {
            "total_checks": len(self.state.compliance_history),
            "compliant_count": sum(self.state.compliance_history),
            "compliance_rate": self.get_compliance_rate(),
            "blocked_action_types": list(set(self.state.blocked_actions)),
        }

    def reset_state(self) -> None:
        """Reset guard state."""
        self.state = GuardState()
        self._log.info("guard_state_reset")
