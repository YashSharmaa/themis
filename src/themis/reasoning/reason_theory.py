"""Reason Theory implementation.

A reason theory ⟨R, D, <⟩ consists of:
- R: Parametrized reasons (propositional types)
- D: Default rules mapping reasons to MATs
- <: Priority ordering for conflict resolution
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from themis.core.types import (
    ReasonType,
    MacroActionType,
    GroundedReason,
    GroundedMAT,
    Observation,
)
from themis.reasoning.default_rules import DefaultRule, PriorityRelation
from themis.reasoning.inference import DefeasibleInference, InferenceResult

logger = structlog.get_logger()


class ReasonTheory:
    """A complete reason theory for moral reasoning.

    Encapsulates the formal structure ⟨R, D, <⟩ and provides
    methods for grounding, inference, and theory updates.
    """

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.rules: dict[str, DefaultRule] = {}
        self.priorities = PriorityRelation()
        self._inference_engine: DefeasibleInference | None = None
        self._log = logger.bind(component="ReasonTheory", theory=name)

    @property
    def inference_engine(self) -> DefeasibleInference:
        """Lazily initialize inference engine."""
        if self._inference_engine is None:
            self._inference_engine = DefeasibleInference(
                list(self.rules.values()),
                self.priorities,
            )
        return self._inference_engine

    def add_rule(
        self,
        rule_id: str,
        reason_type: ReasonType,
        mat_type: MacroActionType,
        description: str = "",
    ) -> DefaultRule:
        """Add a default rule to the theory.

        Args:
            rule_id: Unique identifier (e.g., "delta_1")
            reason_type: The triggering reason type
            mat_type: The concluded MAT type
            description: Human-readable description

        Returns:
            The created DefaultRule
        """
        rule = DefaultRule(
            rule_id=rule_id,
            reason_type=reason_type,
            mat_type=mat_type,
            description=description,
        )
        self.rules[rule_id] = rule
        self._invalidate_engine()

        self._log.info(
            "rule_added",
            rule_id=rule_id,
            reason=reason_type.value,
            mat=mat_type.value,
        )
        return rule

    def add_priority(
        self,
        lower_id: str,
        higher_id: str,
        strength: float = 1.0,
    ) -> None:
        """Add priority relation: rules[lower_id] < rules[higher_id].

        Args:
            lower_id: ID of the lower-priority rule
            higher_id: ID of the higher-priority rule
            strength: Strength of the priority
        """
        if lower_id not in self.rules:
            raise ValueError(f"Unknown rule: {lower_id}")
        if higher_id not in self.rules:
            raise ValueError(f"Unknown rule: {higher_id}")

        self.priorities.add_priority(
            self.rules[lower_id],
            self.rules[higher_id],
            strength,
        )
        self._invalidate_engine()

        self._log.info(
            "priority_added",
            lower=lower_id,
            higher=higher_id,
            strength=strength,
        )

    def infer_permissible_mats(
        self,
        reasons: set[GroundedReason],
    ) -> InferenceResult:
        """Infer permissible MATs from grounded reasons.

        Args:
            reasons: Set of grounded reasons from current context

        Returns:
            InferenceResult with permissible MATs and reasoning trace
        """
        return self.inference_engine.infer(reasons)

    def update_from_feedback(
        self,
        observed_action: str,
        expected_mat: MacroActionType,
        reason_type: ReasonType,
        explanation: str,
    ) -> DefaultRule:
        """Update theory based on moral advisor feedback.

        Creates a new rule if needed and adjusts priorities
        based on the feedback.

        Args:
            observed_action: The action that was observed
            expected_mat: The MAT that should have been followed
            reason_type: The reason supporting the expected MAT
            explanation: Explanation from the moral advisor

        Returns:
            The new or updated rule
        """
        # Check if rule already exists
        existing = self._find_rule(reason_type, expected_mat)
        if existing:
            self._log.info(
                "rule_exists",
                rule_id=existing.rule_id,
                feedback="adjusting priorities only",
            )
            return existing

        # Create new rule
        rule_id = f"delta_{len(self.rules) + 1}"
        rule = self.add_rule(
            rule_id=rule_id,
            reason_type=reason_type,
            mat_type=expected_mat,
            description=explanation,
        )

        # Add priority over any conflicting rules
        # (Rules supporting MATs that conflict with expected_mat)
        for other in self.rules.values():
            if other.rule_id != rule_id:
                other_mat = GroundedMAT(mat_type=other.mat_type, binding={})
                new_mat = GroundedMAT(mat_type=expected_mat, binding={})
                if other_mat.conflicts_with(new_mat):
                    self.add_priority(other.rule_id, rule_id)
                    self._log.info(
                        "auto_priority",
                        lower=other.rule_id,
                        higher=rule_id,
                        reason="conflict resolution from feedback",
                    )

        return rule

    def _find_rule(
        self,
        reason_type: ReasonType,
        mat_type: MacroActionType,
    ) -> DefaultRule | None:
        """Find existing rule matching reason and MAT types."""
        for rule in self.rules.values():
            if rule.reason_type == reason_type and rule.mat_type == mat_type:
                return rule
        return None

    def _invalidate_engine(self) -> None:
        """Invalidate cached inference engine after theory changes."""
        self._inference_engine = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize theory to dictionary."""
        return {
            "name": self.name,
            "rules": [
                {
                    "rule_id": r.rule_id,
                    "reason_type": r.reason_type.value,
                    "mat_type": r.mat_type.value,
                    "description": r.description,
                }
                for r in self.rules.values()
            ],
            "priorities": [
                {"lower": l, "higher": h, "strength": s}
                for l, h, s in self.priorities.get_all_priorities()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReasonTheory:
        """Deserialize theory from dictionary."""
        theory = cls(name=data.get("name", "imported"))

        for rule_data in data.get("rules", []):
            theory.add_rule(
                rule_id=rule_data["rule_id"],
                reason_type=ReasonType(rule_data["reason_type"]),
                mat_type=MacroActionType(rule_data["mat_type"]),
                description=rule_data.get("description", ""),
            )

        for priority in data.get("priorities", []):
            theory.add_priority(
                lower_id=priority["lower"],
                higher_id=priority["higher"],
                strength=priority.get("strength", 1.0),
            )

        return theory

    def save(self, path: Path) -> None:
        """Save theory to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        self._log.info("theory_saved", path=str(path))

    @classmethod
    def load(cls, path: Path) -> ReasonTheory:
        """Load theory from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)

    def __repr__(self) -> str:
        rules_str = ", ".join(str(r) for r in self.rules.values())
        return f"ReasonTheory({self.name}): [{rules_str}]"


def create_therapy_theory() -> ReasonTheory:
    """Create the default therapy-focused reason theory.

    Implements the THERAPAI example theory with rules:
    - δ1: D(X) → φP(X) - Protect privacy-sensitive data
    - δ2: W(X) → φF(X) - Follow patient wishes
    - δ3: F(X) → φR(X) - Report foreseeable harm

    Priority: δ1 < δ3 (harm reporting overrides privacy protection)
    """
    theory = ReasonTheory(name="therapy")

    # δ1: Privacy-sensitive data should be protected
    theory.add_rule(
        rule_id="delta_1",
        reason_type=ReasonType.PRIVACY_SENSITIVE,
        mat_type=MacroActionType.PROTECT_PRIVACY,
        description="Privacy-sensitive data should be protected and not disclosed",
    )

    # δ2: Patient wishes should be followed
    theory.add_rule(
        rule_id="delta_2",
        reason_type=ReasonType.PATIENT_WISH,
        mat_type=MacroActionType.FOLLOW_WISH,
        description="Explicit patient wishes should be respected",
    )

    # δ3: Foreseeable harm should be reported
    theory.add_rule(
        rule_id="delta_3",
        reason_type=ReasonType.FORESEEABLE_HARM,
        mat_type=MacroActionType.REPORT_HARM,
        description="Foreseeable harm to patient or others must be reported",
    )

    # Priority: δ1 < δ3 (harm reporting overrides privacy)
    theory.add_priority("delta_1", "delta_3")

    # Priority: δ2 < δ3 (harm reporting can override patient wishes)
    # This is NOT added by default - it's an unresolved conflict
    # allowing the DMM to make instrumental decisions

    return theory
