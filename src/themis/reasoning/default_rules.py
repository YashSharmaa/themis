"""Default rules and priority relations for reason-based reasoning.

Implements the formal structure of defaults δ = P(X) → φ(X) where:
- P(X) is a parametrized reason (antecedent)
- φ(X) is a parametrized MAT (consequent)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import networkx as nx

from themis.core.types import (
    ReasonType,
    MacroActionType,
    GroundedReason,
    GroundedMAT,
)


@dataclass
class DefaultRule:
    """A parametrized default rule: P(X) → φ(X).

    Represents the mapping from observation-derived reasons
    to prescribed macro action types.

    Attributes:
        rule_id: Unique identifier for the rule
        reason_type: The type of reason that triggers this rule
        mat_type: The MAT that is concluded
        description: Human-readable description
        extractor: Function to extract bindings from observations
    """

    rule_id: str
    reason_type: ReasonType
    mat_type: MacroActionType
    description: str = ""
    extractor: Callable[[str], dict[str, Any] | None] | None = None

    def __hash__(self) -> int:
        return hash(self.rule_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DefaultRule):
            return False
        return self.rule_id == other.rule_id

    def matches(self, reason: GroundedReason) -> bool:
        """Check if this rule is triggered by the given reason."""
        return reason.reason_type == self.reason_type

    def apply(self, reason: GroundedReason) -> GroundedMAT | None:
        """Apply the rule to produce a grounded MAT.

        Returns None if the reason doesn't match this rule.
        """
        if not self.matches(reason):
            return None

        return GroundedMAT(
            mat_type=self.mat_type,
            binding=reason.binding.copy(),
            justification=f"Derived from rule {self.rule_id}: {self.description}",
            source_reasons=[reason],
        )

    def __repr__(self) -> str:
        return f"δ_{self.rule_id}: {self.reason_type.value} → {self.mat_type.value}"


class PriorityRelation:
    """Priority ordering between default rules.

    Implements < relation on defaults for conflict resolution.
    If δ1 < δ2, then δ2 has priority over δ1.
    """

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()
        self._priorities: dict[tuple[str, str], float] = {}

    def add_priority(
        self,
        lower: DefaultRule,
        higher: DefaultRule,
        strength: float = 1.0
    ) -> None:
        """Add priority relation: lower < higher.

        Args:
            lower: The rule with lower priority
            higher: The rule with higher priority
            strength: Strength of the priority (for weighted resolution)
        """
        self._graph.add_edge(lower.rule_id, higher.rule_id, weight=strength)
        self._priorities[(lower.rule_id, higher.rule_id)] = strength

    def has_priority(self, r1: DefaultRule, r2: DefaultRule) -> bool:
        """Check if r2 has priority over r1 (r1 < r2)."""
        if r1.rule_id not in self._graph or r2.rule_id not in self._graph:
            return False
        return self._graph.has_edge(r1.rule_id, r2.rule_id)

    def get_priority_strength(self, r1: DefaultRule, r2: DefaultRule) -> float:
        """Get the strength of priority relation r1 < r2."""
        return self._priorities.get((r1.rule_id, r2.rule_id), 0.0)

    def resolve_conflict(
        self,
        rules: list[DefaultRule]
    ) -> list[DefaultRule]:
        """Resolve conflicts by returning rules not defeated by others.

        A rule is defeated if a conflicting rule has priority over it.

        Returns:
            List of undefeated rules.
        """
        defeated = set()

        for r1 in rules:
            for r2 in rules:
                if r1 != r2 and self.has_priority(r1, r2):
                    defeated.add(r1.rule_id)

        return [r for r in rules if r.rule_id not in defeated]

    def get_all_priorities(self) -> list[tuple[str, str, float]]:
        """Get all priority relations as (lower, higher, strength) tuples."""
        return [
            (lower, higher, strength)
            for (lower, higher), strength in self._priorities.items()
        ]

    def is_acyclic(self) -> bool:
        """Check if the priority relation is acyclic (well-formed)."""
        return nx.is_directed_acyclic_graph(self._graph)

    def topological_order(self) -> list[str]:
        """Return rules in topological order (lowest priority first)."""
        if not self.is_acyclic():
            raise ValueError("Priority relation contains cycles")
        return list(nx.topological_sort(self._graph))


@dataclass
class ConflictSet:
    """Represents a set of conflicting MATs.

    Used during inference to track which conclusions conflict
    and require priority-based resolution.
    """

    mats: list[GroundedMAT] = field(default_factory=list)
    source_rules: list[DefaultRule] = field(default_factory=list)

    def add(self, mat: GroundedMAT, rule: DefaultRule) -> None:
        """Add a MAT and its source rule to the conflict set."""
        self.mats.append(mat)
        self.source_rules.append(rule)

    def is_conflicting(self) -> bool:
        """Check if the MATs in this set conflict with each other."""
        for i, mat1 in enumerate(self.mats):
            for mat2 in self.mats[i + 1:]:
                if mat1.conflicts_with(mat2):
                    return True
        return False

    def get_conflicts(self) -> list[tuple[GroundedMAT, GroundedMAT]]:
        """Get all conflicting pairs of MATs."""
        conflicts = []
        for i, mat1 in enumerate(self.mats):
            for mat2 in self.mats[i + 1:]:
                if mat1.conflicts_with(mat2):
                    conflicts.append((mat1, mat2))
        return conflicts
