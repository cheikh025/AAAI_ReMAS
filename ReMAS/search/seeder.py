import asyncio
import re

from pydantic import BaseModel

from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.core.topology import Topology
from ReMAS.prompts.seeder_prompt import SEEDER_SYSTEM, SEEDER_USER


class _TopologyItem(BaseModel):
    topology: str
    structural_rationale: str


class _SeederOutput(BaseModel):
    topologies: list[_TopologyItem]


def _fingerprint(topology: str) -> str:
    # Lowercase and remove all whitespace
    t = topology.lower().replace(" ", "").strip()
    # Remove node IDs (e.g., N1, N2) but keep the node() wrapper and operators
    # This ensures that seq(node(N1, cot)) and seq(node(N2, cot)) are seen as the same structure,
    # but seq(node(N1, cot)) and seq(node(N1, predict)) are correctly seen as different.
    return re.sub(r"n\d+", "", t)


class TopologySeeder:
    """Single-call population seeder. Returns N structurally diverse DSL topologies."""

    def __init__(self, config: LLMConfig, api_sem: asyncio.Semaphore | None = None) -> None:
        self._llm = LLMClient(config, api_sem=api_sem)

    def total_tokens(self) -> dict[str, int]:
        return self._llm.total_tokens()

    async def seed(
        self,
        task: str,
        n: int = 8,
        max_nodes: int = 6,
        max_retries: int = 3,
    ) -> list[Topology]:
        seen_fps: set[str] = set()
        results: list[Topology] = []
        remaining = n

        for _ in range(max_retries):
            if remaining <= 0:
                break
            out = await self._llm.call_structured(
                system=SEEDER_SYSTEM.format(max_nodes=max_nodes),
                user=SEEDER_USER.format(task=task, n=remaining),
                response_format=_SeederOutput,
            )
            for item in out.topologies:
                if not item.topology.strip():
                    continue
                fp = _fingerprint(item.topology)
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                results.append(Topology(topology=item.topology, structural_rationale=item.structural_rationale))
                if len(results) >= n:
                    break
            remaining = n - len(results)

        return results
