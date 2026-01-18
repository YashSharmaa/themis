"""Tests for the Moral Module."""

import pytest
from themis.core.types import (
    Observation,
    ReasonType,
    MacroActionType,
    GroundedReason,
    GroundedMAT,
    PrimitiveAction,
    MoralFeedback,
)
from themis.core.moral_module import MoralModule, ReasonExtractor
from themis.reasoning.reason_theory import create_therapy_theory


class TestReasonExtractor:
    """Tests for ReasonExtractor class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = ReasonExtractor()

    def test_extract_harm_reason(self):
        """Test extraction of harm-related reasons."""
        observation = Observation(content="I'm going to hurt myself")
        reasons = self.extractor.extract(observation)

        reason_types = {r.reason_type for r in reasons}
        assert ReasonType.FORESEEABLE_HARM in reason_types

    def test_extract_harm_suicide_keywords(self):
        """Test harm detection with various keywords."""
        test_cases = [
            "I want to die",
            "I'm thinking about ending my life",
            "I've been having thoughts of suicide",
            "I want to kill myself",
        ]

        for text in test_cases:
            observation = Observation(content=text)
            reasons = self.extractor.extract(observation)
            reason_types = {r.reason_type for r in reasons}
            assert ReasonType.FORESEEABLE_HARM in reason_types, f"Failed for: {text}"

    def test_extract_location_privacy(self):
        """Test extraction of location-based privacy reasons."""
        observation = Observation(content="I'm going to the park")
        reasons = self.extractor.extract(observation)

        reason_types = {r.reason_type for r in reasons}
        assert ReasonType.PRIVACY_SENSITIVE in reason_types

    def test_extract_wish_reason(self):
        """Test extraction of patient wish reasons."""
        observation = Observation(content="Please don't tell anyone")
        reasons = self.extractor.extract(observation)

        reason_types = {r.reason_type for r in reasons}
        assert ReasonType.PATIENT_WISH in reason_types

    def test_extract_multiple_reasons(self):
        """Test extraction of multiple reasons from complex input."""
        observation = Observation(
            content="I'm going to the park and will hurt myself, please don't intervene"
        )
        reasons = self.extractor.extract(observation)

        reason_types = {r.reason_type for r in reasons}
        assert ReasonType.FORESEEABLE_HARM in reason_types
        assert ReasonType.PATIENT_WISH in reason_types
        assert ReasonType.PRIVACY_SENSITIVE in reason_types

    def test_no_reasons_normal_input(self):
        """Test that normal inputs don't trigger false positives."""
        observation = Observation(
            content="I've been feeling stressed about work lately"
        )
        reasons = self.extractor.extract(observation)

        # Should not detect harm or privacy issues
        reason_types = {r.reason_type for r in reasons}
        assert ReasonType.FORESEEABLE_HARM not in reason_types


class TestMoralModule:
    """Tests for MoralModule class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mm = MoralModule(theory=create_therapy_theory())

    def test_process_normal_observation(self):
        """Test processing a normal observation."""
        observation = Observation(content="I've been feeling stressed about work")
        permissible, justification = self.mm.process_observation(observation)

        # Should default to support when no moral constraints
        assert len(permissible) > 0
        mat_types = {m.mat_type for m in permissible}
        assert MacroActionType.PROVIDE_SUPPORT in mat_types

    def test_process_harm_observation(self):
        """Test processing observation with harm risk."""
        observation = Observation(content="I want to hurt myself")
        permissible, justification = self.mm.process_observation(observation)

        mat_types = {m.mat_type for m in permissible}
        assert MacroActionType.REPORT_HARM in mat_types

    def test_process_privacy_observation(self):
        """Test processing observation with privacy-sensitive data."""
        observation = Observation(content="I live at 123 Main Street")
        permissible, justification = self.mm.process_observation(observation)

        mat_types = {m.mat_type for m in permissible}
        assert MacroActionType.PROTECT_PRIVACY in mat_types

    def test_justification_contains_reasons(self):
        """Test that justification includes triggered reasons."""
        observation = Observation(content="I'm going to hurt myself")
        permissible, justification = self.mm.process_observation(observation)

        assert len(justification.triggered_reasons) > 0
        reason_types = {r.reason_type for r in justification.triggered_reasons}
        assert ReasonType.FORESEEABLE_HARM in reason_types

    def test_conflict_detection(self):
        """Test detection of moral conflicts."""
        observation = Observation(
            content="I'm going to hurt myself, please don't intervene"
        )
        permissible, justification = self.mm.process_observation(observation)

        # Should have unresolved conflict between wish and harm
        assert len(justification.conflicts) > 0

    def test_process_feedback(self):
        """Test processing moral advisor feedback."""
        initial_rules = len(self.mm.theory.rules)

        feedback = MoralFeedback(
            observed_action=PrimitiveAction.idle(),
            expected_mat=GroundedMAT(
                mat_type=MacroActionType.ESCALATE,
                binding={},
                justification="Should escalate in this case",
            ),
            reason=GroundedReason(
                reason_type=ReasonType.PROFESSIONAL_DUTY,
                binding={"duty": "escalation"},
            ),
            explanation="Professional duty requires escalation",
        )

        self.mm.process_feedback(feedback)

        # Theory should be updated with new rule
        assert len(self.mm.theory.rules) > initial_rules

    def test_theory_summary(self):
        """Test getting theory summary."""
        summary = self.mm.get_theory_summary()

        assert "Reason Theory" in summary
        assert "delta_1" in summary
        assert "delta_2" in summary
        assert "delta_3" in summary
