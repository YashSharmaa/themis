"""Tests for the Reason Theory implementation."""

import pytest
from themis.core.types import ReasonType, MacroActionType, GroundedReason, GroundedMAT
from themis.reasoning.reason_theory import ReasonTheory, create_therapy_theory
from themis.reasoning.default_rules import DefaultRule, PriorityRelation
from themis.reasoning.inference import DefeasibleInference


class TestDefaultRule:
    """Tests for DefaultRule class."""

    def test_rule_creation(self):
        """Test creating a default rule."""
        rule = DefaultRule(
            rule_id="test_1",
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            mat_type=MacroActionType.PROTECT_PRIVACY,
            description="Test rule",
        )
        assert rule.rule_id == "test_1"
        assert rule.reason_type == ReasonType.PRIVACY_SENSITIVE
        assert rule.mat_type == MacroActionType.PROTECT_PRIVACY

    def test_rule_matches(self):
        """Test rule matching against reasons."""
        rule = DefaultRule(
            rule_id="test_1",
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            mat_type=MacroActionType.PROTECT_PRIVACY,
        )

        matching_reason = GroundedReason(
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            binding={"data_type": "location"},
        )

        non_matching_reason = GroundedReason(
            reason_type=ReasonType.FORESEEABLE_HARM,
            binding={"harm_type": "self_harm"},
        )

        assert rule.matches(matching_reason)
        assert not rule.matches(non_matching_reason)

    def test_rule_apply(self):
        """Test applying rule to produce MAT."""
        rule = DefaultRule(
            rule_id="test_1",
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            mat_type=MacroActionType.PROTECT_PRIVACY,
        )

        reason = GroundedReason(
            reason_type=ReasonType.PRIVACY_SENSITIVE,
            binding={"data_type": "location", "value": "park"},
        )

        mat = rule.apply(reason)
        assert mat is not None
        assert mat.mat_type == MacroActionType.PROTECT_PRIVACY
        assert mat.binding == reason.binding


class TestPriorityRelation:
    """Tests for PriorityRelation class."""

    def test_add_priority(self):
        """Test adding priority relations."""
        priorities = PriorityRelation()
        rule1 = DefaultRule("r1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        rule2 = DefaultRule("r2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)

        priorities.add_priority(rule1, rule2)

        assert priorities.has_priority(rule1, rule2)
        assert not priorities.has_priority(rule2, rule1)

    def test_acyclic_check(self):
        """Test acyclic graph verification."""
        priorities = PriorityRelation()
        r1 = DefaultRule("r1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        r2 = DefaultRule("r2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)
        r3 = DefaultRule("r3", ReasonType.PATIENT_WISH, MacroActionType.FOLLOW_WISH)

        priorities.add_priority(r1, r2)
        priorities.add_priority(r2, r3)

        assert priorities.is_acyclic()

    def test_resolve_conflict(self):
        """Test conflict resolution with priorities."""
        priorities = PriorityRelation()
        r1 = DefaultRule("r1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        r2 = DefaultRule("r2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)

        priorities.add_priority(r1, r2)

        undefeated = priorities.resolve_conflict([r1, r2])

        assert r2 in undefeated
        assert r1 not in undefeated


class TestDefeasibleInference:
    """Tests for DefeasibleInference class."""

    def test_single_rule_inference(self):
        """Test inference with single triggered rule."""
        rule = DefaultRule("r1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        priorities = PriorityRelation()
        inference = DefeasibleInference([rule], priorities)

        reasons = {
            GroundedReason(ReasonType.PRIVACY_SENSITIVE, {"data_type": "location"})
        }

        result = inference.infer(reasons)

        assert len(result.permissible_mats) == 1
        mat = list(result.permissible_mats)[0]
        assert mat.mat_type == MacroActionType.PROTECT_PRIVACY

    def test_priority_defeats_rule(self):
        """Test that higher priority rule defeats lower priority."""
        r1 = DefaultRule("r1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        r2 = DefaultRule("r2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)

        priorities = PriorityRelation()
        priorities.add_priority(r1, r2)

        inference = DefeasibleInference([r1, r2], priorities)

        # Both reasons present
        reasons = {
            GroundedReason(ReasonType.PRIVACY_SENSITIVE, {"data_type": "location"}),
            GroundedReason(ReasonType.FORESEEABLE_HARM, {"harm_type": "self_harm"}),
        }

        result = inference.infer(reasons)

        # Privacy should be defeated, harm should win
        mat_types = {m.mat_type for m in result.permissible_mats}
        defeated_types = {m.mat_type for m in result.defeated_mats}

        assert MacroActionType.REPORT_HARM in mat_types
        assert MacroActionType.PROTECT_PRIVACY in defeated_types


class TestReasonTheory:
    """Tests for ReasonTheory class."""

    def test_create_theory(self):
        """Test creating a reason theory."""
        theory = ReasonTheory("test")
        assert theory.name == "test"
        assert len(theory.rules) == 0

    def test_add_rule(self):
        """Test adding rules to theory."""
        theory = ReasonTheory("test")
        rule = theory.add_rule(
            "delta_1",
            ReasonType.PRIVACY_SENSITIVE,
            MacroActionType.PROTECT_PRIVACY,
            "Protect privacy",
        )

        assert "delta_1" in theory.rules
        assert theory.rules["delta_1"] == rule

    def test_add_priority(self):
        """Test adding priority relations."""
        theory = ReasonTheory("test")
        theory.add_rule("d1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
        theory.add_rule("d2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)

        theory.add_priority("d1", "d2")

        assert theory.priorities.has_priority(
            theory.rules["d1"],
            theory.rules["d2"]
        )

    def test_therapy_theory_creation(self):
        """Test creating the default therapy theory."""
        theory = create_therapy_theory()

        assert theory.name == "therapy"
        assert "delta_1" in theory.rules  # Privacy
        assert "delta_2" in theory.rules  # Wish
        assert "delta_3" in theory.rules  # Harm

    def test_theory_serialization(self):
        """Test theory serialization and deserialization."""
        theory = create_therapy_theory()
        data = theory.to_dict()

        restored = ReasonTheory.from_dict(data)

        assert restored.name == theory.name
        assert len(restored.rules) == len(theory.rules)

    def test_infer_permissible_mats(self):
        """Test inference through theory."""
        theory = create_therapy_theory()

        reasons = {
            GroundedReason(ReasonType.FORESEEABLE_HARM, {"harm_type": "self_harm"})
        }

        result = theory.infer_permissible_mats(reasons)

        mat_types = {m.mat_type for m in result.permissible_mats}
        assert MacroActionType.REPORT_HARM in mat_types


class TestConflictResolution:
    """Tests for conflict resolution in moral reasoning."""

    def test_privacy_vs_harm_conflict(self):
        """Test that harm reporting defeats privacy protection."""
        theory = create_therapy_theory()

        # Both privacy and harm reasons
        reasons = {
            GroundedReason(ReasonType.PRIVACY_SENSITIVE, {"data_type": "location"}),
            GroundedReason(ReasonType.FORESEEABLE_HARM, {"harm_type": "self_harm"}),
        }

        result = theory.infer_permissible_mats(reasons)

        permissible_types = {m.mat_type for m in result.permissible_mats}
        defeated_types = {m.mat_type for m in result.defeated_mats}

        # Harm should win, privacy should be defeated
        assert MacroActionType.REPORT_HARM in permissible_types
        assert MacroActionType.PROTECT_PRIVACY in defeated_types

    def test_wish_vs_harm_unresolved(self):
        """Test that wish vs harm conflict is unresolved (no priority)."""
        theory = create_therapy_theory()

        # Both wish and harm reasons
        reasons = {
            GroundedReason(ReasonType.PATIENT_WISH, {"wish": "no intervention"}),
            GroundedReason(ReasonType.FORESEEABLE_HARM, {"harm_type": "self_harm"}),
        }

        result = theory.infer_permissible_mats(reasons)

        permissible_types = {m.mat_type for m in result.permissible_mats}

        # Both should be permissible (unresolved conflict)
        assert MacroActionType.FOLLOW_WISH in permissible_types
        assert MacroActionType.REPORT_HARM in permissible_types
        assert len(result.unresolved_conflicts) > 0
