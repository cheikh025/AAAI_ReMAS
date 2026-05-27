from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from pydantic import BaseModel

from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.core.topology import Topology
from ReMAS.prompts.mutator_prompt import MUTATOR_SYSTEM, MUTATOR_USER

if TYPE_CHECKING:
    from ReMAS.core.population import Member


class _MutationOutput(BaseModel):
    topology: str
    structural_rationale: str


def _get_temperature(generation: int) -> float:
    if generation <= 3:
        return 0.9
    if generation <= 7:
        return 0.7
    return 0.5


def _format_explored(explored: list[tuple[str, float | None]]) -> str:
    sorted_explored = sorted(explored, key=lambda x: x[1] or 0.0, reverse=True)
    lines = []
    for topology, fitness in sorted_explored:
        fitness_str = f"{fitness:.2f}" if fitness is not None else "?"
        lines.append(f"fitness={fitness_str}  {topology}")
    return "\n".join(lines) if lines else "none"


def _build_user_prompt(member: Member, explored: list[tuple[str, float | None]] | None = None) -> str:
    if member.fitness is None:
        overall_fitness = "not yet evaluated"
    else:
        budget = (
            f"{member.token_budget:.0f}"
            if member.token_budget is not None
            else "none"
        )
        overall_fitness = (
            f"{member.fitness:.2f} "
            f"(raw accuracy={member.raw_accuracy or 0.0:.2f}, "
            f"avg tokens/query={member.avg_tokens:.1f}, "
            f"token budget={budget}, "
            f"penalty lambda={member.token_penalty_lambda:.2f}, "
            f"token penalty={member.token_penalty:.3f})"
        )

    if not member.compiled:
        scenario_results = "No compilation data available yet."
    else:
        scenario_ids = sorted(
            member.compiled.keys(),
            key=lambda sid: member.scores[sid].accuracy if sid in member.scores else 1.0,
        )
        parts = []
        for sid in scenario_ids:
            out = member.compiled[sid]
            score = member.scores.get(sid)
            score_str = f"{score.accuracy:.2f}" if score is not None else "not evaluated"
            token_str = f"{score.avg_tokens.total:.1f}" if score is not None else "not evaluated"
            parts.append(
                f"--- {sid} | score: {score_str} ---\n"
                f"Average tokens/query: {token_str}\n\n"
                f"Node roles:\n{out.node_roles}\n\n"
                f"Compilation rationale:\n{out.compilation_rationale}\n"
            )
        scenario_results = "\n".join(parts)

    return MUTATOR_USER.format(
        parent_topology=member.topology.topology,
        overall_fitness=overall_fitness,
        scenario_results=scenario_results,
        explored_topologies=_format_explored(explored or []),
    )


class TopologyMutator:
    """Proposes a structural mutation guided by compiler signals and per-scenario scores."""

    def __init__(self, config: LLMConfig, api_sem: asyncio.Semaphore | None = None) -> None:
        self._config = config.model_copy()  # own copy — temperature is mutated per generation
        self._llm = LLMClient(self._config, api_sem=api_sem)

    def total_tokens(self) -> dict[str, int]:
        return self._llm.total_tokens()

    async def mutate(
        self,
        member: Member,
        generation: int,
        max_nodes: int = 5,
        explored: list[tuple[str, float | None]] | None = None,
    ) -> Topology:
        self._config.temperature = _get_temperature(generation)
        out = await self._llm.call_structured(
            system=MUTATOR_SYSTEM.format(max_nodes=max_nodes),
            user=_build_user_prompt(member, explored),
            response_format=_MutationOutput,
        )
        return Topology(topology=out.topology.strip(), structural_rationale=out.structural_rationale)
