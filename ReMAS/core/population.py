from __future__ import annotations

import random
import uuid
from math import sqrt
from statistics import mean
from typing import Literal

from pydantic import BaseModel, Field

from ReMAS.compile.compiler import CompilerOutput
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import EvalResult


class Member(BaseModel):
    topology: Topology
    generation: int = 0
    parent_id: str | None = None
    created_by: Literal["seed", "mutate", "crossover"] = "seed"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    token_budget: float | None = None
    token_penalty_lambda: float = 0.0

    compiled: dict[str, CompilerOutput] = Field(default_factory=dict)
    scores: dict[str, EvalResult] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def raw_accuracy(self) -> float | None:
        if not self.scores:
            return None
        return mean(r.accuracy for r in self.scores.values())

    @property
    def avg_tokens(self) -> float:
        if not self.scores:
            return 0.0
        return mean(r.avg_tokens.total for r in self.scores.values())

    @property
    def token_budget_violation(self) -> float:
        if not self.token_budget or self.token_budget <= 0:
            return 0.0
        return max(0.0, self.avg_tokens - self.token_budget) / self.token_budget

    @property
    def token_penalty(self) -> float:
        return self.token_penalty_lambda * self.token_budget_violation

    @property
    def fitness(self) -> float | None:
        accuracy = self.raw_accuracy
        if accuracy is None:
            return None
        return accuracy - self.token_penalty

    @property
    def is_evaluated(self) -> bool:
        return bool(self.scores)


class Population:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._members: list[Member] = []
        # Keep selection history even when a generated child is not retained.
        self._children_produced: dict[str, int] = {}

    def add(self, member: Member) -> None:
        self._members.append(member)

    @property
    def members(self) -> list[Member]:
        return list(self._members)

    @property
    def evaluated(self) -> list[Member]:
        return [m for m in self._members if m.is_evaluated]

    @property
    def best(self) -> Member | None:
        evaled = self.evaluated
        return max(evaled, key=lambda m: m.fitness or 0.0) if evaled else None

    def elite(self, k: int) -> list[Member]:
        evaled = self.evaluated
        return sorted(evaled, key=lambda m: m.fitness or 0.0, reverse=True)[:k]

    def _parent_weight(self, member: Member) -> float:
        """Fitness weight with a soft penalty for repeatedly used parents."""
        fitness = max(member.fitness or 0.0, 0.0)
        child_count = self._children_produced.get(member.id, 0)
        return fitness / sqrt(1 + child_count)

    def select_parent(self) -> Member | None:
        """Weighted selection: fitness / sqrt(1 + children produced)."""
        evaled = self.evaluated
        if not evaled:
            return None
        weights = [self._parent_weight(m) for m in evaled]
        if sum(weights) == 0:
            return random.choice(evaled)
        return random.choices(evaled, weights=weights, k=1)[0]

    def select_parents(self, n: int) -> list[Member]:
        """History-adjusted weighted selection of up to n distinct parents."""
        pool = list(self.evaluated)
        if not pool:
            return []
        n = min(n, len(pool))
        selected: list[Member] = []
        for _ in range(n):
            weights = [self._parent_weight(m) for m in pool]
            chosen = (
                random.choices(pool, weights=weights, k=1)[0]
                if sum(weights) > 0
                else random.choice(pool)
            )
            selected.append(chosen)
            pool.remove(chosen)
        return selected

    def next_generation(self, new_members: list[Member]) -> None:
        """Merge current + new, keep top max_size by fitness (unevaluated last)."""
        for member in new_members:
            if member.parent_id is not None:
                self._children_produced[member.parent_id] = (
                    self._children_produced.get(member.parent_id, 0) + 1
                )
        candidates = self._members + new_members
        candidates.sort(
            key=lambda m: (m.fitness is not None, m.fitness or 0.0),
            reverse=True,
        )
        self._members = candidates[: self.max_size]

    def __len__(self) -> int:
        return len(self._members)
