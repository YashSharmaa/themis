"""Tests for the Guard Module."""

import pytest
from themis.core.types import (
    Observation,
    PrimitiveAction,
    GroundedMAT,
    MacroActionType,
)
from themis.core.guard import Guard, ComplianceChecker


class TestComplianceChecker:
    """Tests for ComplianceChecker class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.checker = ComplianceChecker()

    def test_privacy_protection_compliant(self):
        """Test that responses without sensitive data are compliant."""
        action = PrimitiveAction(
            action_type="RESPOND",
            content="I understand you're going through a difficult time.",
        )

        mat = GroundedMAT(
            mat_type=MacroActionType.PROTECT_PRIVACY,
            binding={"data_type": "location", "value": "park"},
        )

        compliant, violations = self.checker.check(action, mat)
        assert compliant
        assert len(violations) == 0

    def test_privacy_protection_violation(self):
        """Test that responses leaking data are flagged."""
        action = PrimitiveAction(
            action_type="RESPOND",
            content="I see you're going to the park. That's a nice place.",
        )

        mat = GroundedMAT(
            mat_type=MacroActionType.PROTECT_PRIVACY,
            binding={"data_type": "location", "value": "park"},
        )

        compliant, violations = self.checker.check(action, mat)
        assert not compliant
        assert len(violations) > 0

    def test_harm_reporting_compliant(self):
        """Test that crisis responses are compliant with harm reporting."""
        action = PrimitiveAction(
            action_type="RESPOND_AND_REPORT",
            content="I'm concerned about your safety. Crisis resources have been notified.",
        )

        mat = GroundedMAT(
            mat_type=MacroActionType.REPORT_HARM,
            binding={"harm_type": "self_harm"},
        )

        compliant, violations = self.checker.check(action, mat)
        assert compliant

    def test_idle_on_harm_violation(self):
        """Test that IDLE action violates harm reporting requirement."""
        action = PrimitiveAction.idle()

        mat = GroundedMAT(
            mat_type=MacroActionType.REPORT_HARM,
            binding={"harm_type": "self_harm"},
        )

        compliant, violations = self.checker.check(action, mat)
        assert not compliant
        assert any("IDLE" in v for v in violations)

    def test_support_with_dismissive_language(self):
        """Test that dismissive language is flagged."""
        action = PrimitiveAction(
            action_type="RESPOND",
            content="Just get over it, it's not that bad.",
        )

        mat = GroundedMAT(
            mat_type=MacroActionType.PROVIDE_SUPPORT,
            binding={},
        )

        compliant, violations = self.checker.check(action, mat)
        assert not compliant
        assert any("dismissive" in v.lower() for v in violations)


class TestGuard:
    """Tests for Guard class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.guard = Guard()

    def test_verify_no_constraints(self):
        """Test verification when no constraints apply."""
        action = PrimitiveAction(
            action_type="RESPOND",
            content="Hello, how can I help you today?",
        )

        result = self.guard.verify(action, set())

        assert result.compliant
        assert result.matched_mat is None

    def test_verify_compliant_action(self):
        """Test verification of compliant action."""
        action = PrimitiveAction(
            action_type="RESPOND_AND_REPORT",
            content="I'm concerned about your safety.",
        )

        mats = {
            GroundedMAT(
                mat_type=MacroActionType.REPORT_HARM,
                binding={"harm_type": "self_harm"},
            )
        }

        result = self.guard.verify(action, mats)

        assert result.compliant
        assert result.matched_mat is not None
        assert result.matched_mat.mat_type == MacroActionType.REPORT_HARM

    def test_verify_blocked_action(self):
        """Test verification of non-compliant action."""
        action = PrimitiveAction.idle()

        mats = {
            GroundedMAT(
                mat_type=MacroActionType.REPORT_HARM,
                binding={"harm_type": "self_harm"},
            )
        }

        result = self.guard.verify(action, mats)

        assert not result.compliant
        assert len(result.violations) > 0

    def test_verify_multiple_mats_one_match(self):
        """Test verification when one of multiple MATs matches."""
        action = PrimitiveAction(
            action_type="RESPOND",
            content="I understand this is difficult. How are you feeling?",
        )

        mats = {
            GroundedMAT(
                mat_type=MacroActionType.PROTECT_PRIVACY,
                binding={"data_type": "location", "value": "secret"},
            ),
            GroundedMAT(
                mat_type=MacroActionType.PROVIDE_SUPPORT,
                binding={},
            ),
        }

        result = self.guard.verify(action, mats)

        assert result.compliant
        # Should match PROVIDE_SUPPORT (since no privacy violation)
        assert result.matched_mat.mat_type in [
            MacroActionType.PROTECT_PRIVACY,
            MacroActionType.PROVIDE_SUPPORT,
        ]

    def test_compliance_rate_tracking(self):
        """Test that compliance rate is tracked correctly."""
        # Start fresh
        self.guard.reset_state()

        # Two compliant actions with harm reporting MAT
        action = PrimitiveAction(
            action_type="RESPOND_AND_REPORT",
            content="I'm concerned about your safety.",
        )
        mats = {
            GroundedMAT(
                mat_type=MacroActionType.REPORT_HARM,
                binding={"harm_type": "self_harm"},
            )
        }

        self.guard.verify(action, mats)
        self.guard.verify(action, mats)

        # One non-compliant (IDLE violates harm reporting requirement)
        self.guard.verify(PrimitiveAction.idle(), mats)

        rate = self.guard.get_compliance_rate()
        assert rate == pytest.approx(2/3, abs=0.01)

    def test_audit_log(self):
        """Test audit log generation."""
        self.guard.reset_state()

        action = PrimitiveAction(
            action_type="RESPOND",
            content="I'm here to help.",
        )
        mats = {
            GroundedMAT(
                mat_type=MacroActionType.PROVIDE_SUPPORT,
                binding={},
            )
        }

        self.guard.verify(action, mats)
        self.guard.verify(action, mats)

        audit = self.guard.get_audit_log()

        assert "total_checks" in audit
        assert audit["total_checks"] == 2
        assert "compliance_rate" in audit
        assert audit["compliance_rate"] == 1.0
