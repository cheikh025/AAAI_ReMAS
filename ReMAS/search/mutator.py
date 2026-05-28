from __future__ import annotations

import asyncio
import re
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


def _fingerprint(topology: str) -> str:
    normalized = re.sub(r"\s+", "", topology.lower().strip())
    return re.sub(r"n\d+", "", normalized)


def _format_explored(explored: list[tuple[str, float | None]]) -> str:
    unique: dict[str, str] = {}
    for topology, _fitness in explored:
        unique.setdefault(_fingerprint(topology), topology)
    lines = sorted(unique.values())
    return "\n".join(lines) if lines else "none"


def _build_user_prompt(
    member: Member,
    explored: list[tuple[str, float | None]] | None = None,
    retry_feedback: str | None = None,
) -> str:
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

    prompt = MUTATOR_USER.format(
        parent_topology=member.topology.topology,
        overall_fitness=overall_fitness,
        scenario_results=scenario_results,
        explored_topologies=_format_explored(explored or []),
    )
    if retry_feedback:
        prompt += f"\n\nRETRY NOTE\n{retry_feedback}\n"
    return prompt


def _explored_fingerprints(explored: list[tuple[str, float | None]] | None) -> set[str]:
    return {_fingerprint(topology) for topology, _fitness in explored or []}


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
        max_duplicate_attempts: int = 3,
    ) -> Topology:
        self._config.temperature = _get_temperature(generation)
        forbidden = _explored_fingerprints(explored)
        retry_feedback: str | None = None
        last_topology = ""

        for _attempt in range(max_duplicate_attempts):
            out = await self._llm.call_structured(
                system=MUTATOR_SYSTEM.format(max_nodes=max_nodes),
                user=_build_user_prompt(member, explored, retry_feedback),
                response_format=_MutationOutput,
            )
            topology = out.topology.strip()
            last_topology = topology
            if _fingerprint(topology) not in forbidden:
                return Topology(
                    topology=topology,
                    structural_rationale=out.structural_rationale,
                )
            retry_feedback = (
                "Your previous topology was already explored. "
                "Output a structurally different topology."
            )

        raise RuntimeError(
            "Mutator returned an already explored topology after "
            f"{max_duplicate_attempts} attempt(s): {last_topology}"
        )
