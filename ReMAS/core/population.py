from __future__ import annotations

import random
import uuid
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

    compiled: dict[str, CompilerOutput] = Field(default_factory=dict)
    scores: dict[str, EvalResult] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def fitness(self) -> float | None:
        if not self.scores:
            return None
        return mean(r.accuracy for r in self.scores.values())

    @property
    def avg_tokens(self) -> float:
        if not self.scores:
            return 0.0
        return mean(r.avg_tokens.total for r in self.scores.values())

    @property
    def total_tokens_spent(self) -> float:
        if not self.scores:
            return 0.0
        return sum(
            r.avg_tokens.total * r.n_examples + r.loser_selection_tokens
            for r in self.scores.values()
        )

    @property
    def is_evaluated(self) -> bool:
        return bool(self.scores)


class Population:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._members: list[Member] = []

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

    def select_parent(self) -> Member | None:
        """Weighted-probability selection: prob ∝ fitness."""
        evaled = self.evaluated
        if not evaled:
            return None
        weights = [m.fitness or 0.0 for m in evaled]
        return random.choices(evaled, weights=weights, k=1)[0]

    def select_parents(self, n: int) -> list[Member]:
        """Weighted without-replacement selection of up to n distinct parents."""
        pool = list(self.evaluated)
        if not pool:
            return []
        n = min(n, len(pool))
        selected: list[Member] = []
        for _ in range(n):
            weights = [m.fitness or 0.0 for m in pool]
            chosen = random.choices(pool, weights=weights, k=1)[0]
            selected.append(chosen)
            pool.remove(chosen)
        return selected

    def next_generation(self, new_members: list[Member]) -> None:
        """Merge current + new, keep top max_size by fitness (unevaluated last)."""
        candidates = self._members + new_members
        candidates.sort(
            key=lambda m: (m.fitness is not None, m.fitness or 0.0),
            reverse=True,
        )
        self._members = candidates[: self.max_size]

    def __len__(self) -> int:
        return len(self._members)
