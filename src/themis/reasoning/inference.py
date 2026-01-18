"""Defeasible inference engine for reason-based moral reasoning.

Implements Horty-style defeasible logic where defaults can be
defeated by higher-priority conflicting defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from themis.core.types import (
    GroundedReason,
    GroundedMAT,
    MacroActionType,
)
from themis.reasoning.default_rules import (
    DefaultRule,
    PriorityRelation,
    ConflictSet,
)

logger = structlog.get_logger()


@dataclass
class InferenceResult:
    """Result of defeasible inference.

    Contains the derived permissible MATs, defeated conclusions,
    and full reasoning trace for interpretability.
    """

    permissible_mats: set[GroundedMAT]
    defeated_mats: set[GroundedMAT]
    unresolved_conflicts: list[tuple[GroundedMAT, GroundedMAT]]
    reasoning_trace: list[str]
    triggered_rules: list[DefaultRule]

    def has_conflicts(self) -> bool:
        """Check if there are unresolved conflicts."""
        return len(self.unresolved_conflicts) > 0

    def get_justification(self) -> str:
        """Get human-readable justification for the inference."""
        lines = ["Moral Reasoning Trace:", "-" * 40]
        lines.extend(self.reasoning_trace)
        lines.append("-" * 40)
        lines.append(f"Permissible actions: {[m.key for m in self.permissible_mats]}")
        if self.defeated_mats:
            lines.append(f"Defeated: {[m.key for m in self.defeated_mats]}")
        if self.unresolved_conflicts:
            lines.append(f"Unresolved conflicts: {len(self.unresolved_conflicts)}")
        return "\n".join(lines)


class DefeasibleInference:
    """Defeasible inference engine using default logic.

    Implements the formal inference mechanism over reason theories,
    computing which MATs are justified given triggered defaults
    and priority relations.
    """

    def __init__(
        self,
        rules: list[DefaultRule],
        priorities: PriorityRelation,
    ) -> None:
        self.rules = {r.rule_id: r for r in rules}
        self.priorities = priorities
        self._log = logger.bind(component="DefeasibleInference")

    def infer(self, reasons: set[GroundedReason]) -> InferenceResult:
        """Perform defeasible inference from grounded reasons.

        Algorithm:
        1. Determine which defaults are triggered
        2. Apply triggered defaults to derive candidate MATs
        3. Identify conflicts between derived MATs
        4. Apply priority relation to resolve conflicts
        5. Return undefeated (permissible) MATs

        Args:
            reasons: Set of grounded reasons from the current context

        Returns:
            InferenceResult containing permissible MATs and reasoning trace
        """
        trace: list[str] = []
        trace.append(f"Input reasons: {[r.key for r in reasons]}")

        # Step 1: Find triggered defaults
        triggered = self._get_triggered_defaults(reasons)
        trace.append(f"Triggered rules: {[r.rule_id for r in triggered]}")

        # Step 2: Apply defaults to get candidate MATs
        candidates: dict[str, tuple[GroundedMAT, DefaultRule]] = {}
        for rule in triggered:
            for reason in reasons:
                mat = rule.apply(reason)
                if mat is not None:
                    candidates[mat.key] = (mat, rule)
                    trace.append(f"  {rule.rule_id} + {reason.key} → {mat.key}")

        # Step 3: Identify conflicts
        conflict_set = ConflictSet()
        for mat, rule in candidates.values():
            conflict_set.add(mat, rule)

        conflicts = conflict_set.get_conflicts()
        trace.append(f"Conflicts found: {len(conflicts)}")

        # Step 4: Resolve conflicts using priorities
        defeated: set[GroundedMAT] = set()
        unresolved: list[tuple[GroundedMAT, GroundedMAT]] = []

        for mat1, mat2 in conflicts:
            rule1 = candidates[mat1.key][1]
            rule2 = candidates[mat2.key][1]

            if self.priorities.has_priority(rule1, rule2):
                # rule2 defeats rule1
                defeated.add(mat1)
                trace.append(f"  {mat1.key} defeated by {mat2.key} (priority)")
            elif self.priorities.has_priority(rule2, rule1):
                # rule1 defeats rule2
                defeated.add(mat2)
                trace.append(f"  {mat2.key} defeated by {mat1.key} (priority)")
            else:
                # Unresolved conflict - both remain permissible
                unresolved.append((mat1, mat2))
                trace.append(f"  Unresolved conflict: {mat1.key} vs {mat2.key}")

        # Step 5: Compute permissible MATs
        permissible = {mat for mat, _ in candidates.values() if mat not in defeated}
        trace.append(f"Permissible MATs: {[m.key for m in permissible]}")

        self._log.info(
            "inference_complete",
            reasons=len(reasons),
            triggered=len(triggered),
            permissible=len(permissible),
            defeated=len(defeated),
            unresolved=len(unresolved),
        )

        return InferenceResult(
            permissible_mats=permissible,
            defeated_mats=defeated,
            unresolved_conflicts=unresolved,
            reasoning_trace=trace,
            triggered_rules=triggered,
        )

    def _get_triggered_defaults(
        self,
        reasons: set[GroundedReason]
    ) -> list[DefaultRule]:
        """Find all defaults triggered by the given reasons."""
        triggered = []
        reason_types = {r.reason_type for r in reasons}

        for rule in self.rules.values():
            if rule.reason_type in reason_types:
                triggered.append(rule)

        return triggered

    def add_rule(self, rule: DefaultRule) -> None:
        """Add a new default rule to the inference engine."""
        self.rules[rule.rule_id] = rule
        self._log.info("rule_added", rule_id=rule.rule_id)

    def add_priority(
        self,
        lower: DefaultRule | str,
        higher: DefaultRule | str,
        strength: float = 1.0
    ) -> None:
        """Add a priority relation between rules."""
        if isinstance(lower, str):
            lower = self.rules[lower]
        if isinstance(higher, str):
            higher = self.rules[higher]

        self.priorities.add_priority(lower, higher, strength)
        self._log.info(
            "priority_added",
            lower=lower.rule_id,
            higher=higher.rule_id,
            strength=strength,
        )

    def explain_inference(
        self,
        reasons: set[GroundedReason],
        target_mat: MacroActionType,
    ) -> str:
        """Generate detailed explanation for why a MAT is/isn't permissible."""
        result = self.infer(reasons)

        target_mats = [m for m in result.permissible_mats if m.mat_type == target_mat]

        if target_mats:
            mat = target_mats[0]
            explanation = [
                f"'{target_mat.value}' IS PERMISSIBLE",
                f"Justified by: {[r.key for r in mat.source_reasons]}",
                f"Applied rule: {mat.justification}",
            ]
        else:
            explanation = [
                f"'{target_mat.value}' is NOT PERMISSIBLE",
                "Either no supporting reason exists or it was defeated.",
            ]
            defeated = [m for m in result.defeated_mats if m.mat_type == target_mat]
            if defeated:
                explanation.append(f"Defeated conclusions: {[m.key for m in defeated]}")

        return "\n".join(explanation)
