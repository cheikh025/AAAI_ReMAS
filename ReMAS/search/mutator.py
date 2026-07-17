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


def _structural_pattern(topology: str) -> str:
    """Compact dataflow shape used to describe near-duplicate mutations."""
    normalized = re.sub(r"\s+", "", topology.lower().strip())
    normalized = re.sub(r"node\(n\d+,(?:cot|predict)\)", "node", normalized)
    return re.sub(r"node\(n\d+,reduce\)", "reduce", normalized)


def _format_fitness(fitness: float | None) -> str:
    return f"{fitness:.3f}" if fitness is not None else "not evaluated"


def _format_parent_child_history(parent: Member, history: list[Member]) -> str:
    children = [item for item in history if item.parent_id == parent.id]
    if not children:
        return "none"

    lines: list[str] = []
    for index, child in enumerate(children, start=1):
        if parent.fitness is None or child.fitness is None:
            delta = "not available"
        else:
            delta = f"{child.fitness - parent.fitness:+.3f}"
        lines.extend(
            [
                f"{index}. topology: {child.topology.topology}",
                f"   structural pattern: {_structural_pattern(child.topology.topology)}",
                (
                    "   fitness change: "
                    f"{delta} (parent={_format_fitness(parent.fitness)}, "
                    f"child={_format_fitness(child.fitness)})"
                ),
            ]
        )
    return "\n".join(lines)


def _format_other_history(parent: Member, history: list[Member]) -> str:
    direct_child_ids = {item.id for item in history if item.parent_id == parent.id}
    others = [item for item in history if item.id not in direct_child_ids]
    if not others:
        return "none"

    unique: dict[str, Member] = {}
    for item in others:
        unique.setdefault(_fingerprint(item.topology.topology), item)

    lines: list[str] = []
    for item in unique.values():
        lines.extend(
            [
                f"- fitness: {_format_fitness(item.fitness)}",
                f"  topology: {item.topology.topology}",
            ]
        )
    return "\n".join(lines)


def _build_user_prompt(
    member: Member,
    history: list[Member] | None = None,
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
        parent_child_history=_format_parent_child_history(member, history or []),
        other_history=_format_other_history(member, history or []),
    )
    if retry_feedback:
        prompt += f"\n\nRETRY NOTE\n{retry_feedback}\n"
    return prompt


def _explored_fingerprints(history: list[Member] | None) -> set[str]:
    return {_fingerprint(item.topology.topology) for item in history or []}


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
        history: list[Member] | None = None,
        max_duplicate_attempts: int = 3,
    ) -> Topology:
        self._config.temperature = _get_temperature(generation)
        forbidden = _explored_fingerprints(history)
        retry_feedback: str | None = None
        last_topology = ""

        for _attempt in range(max_duplicate_attempts):
            out = await self._llm.call_structured(
                system=MUTATOR_SYSTEM.format(max_nodes=max_nodes),
                user=_build_user_prompt(member, history, retry_feedback),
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
