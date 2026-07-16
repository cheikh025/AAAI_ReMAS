from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ReMAS.core.population import Member, Population
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import EvalResult


def _write_json(path: Path, data: dict[str, Any] | list[Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class PersistenceManager:
    """Owns the optimizer run artifact layout and JSON serialization."""

    def __init__(self, output_dir: Path, scenarios: list[dict]) -> None:
        self._output_dir = output_dir
        self._scenarios = scenarios

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def members_dir(self) -> Path:
        return self._output_dir / "members"

    def generations_dir(self) -> Path:
        return self._output_dir / "generations"

    def member_dir(self, member: Member) -> Path:
        return self.members_dir() / member.id

    def initialize_run(self) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self.members_dir().mkdir(exist_ok=True)
        self.generations_dir().mkdir(exist_ok=True)

    def save_config(self, config: dict[str, Any]) -> None:
        _write_json(self._output_dir / "config.json", config)

    def save_token_usage(self, usage: dict[str, dict[str, int]]) -> None:
        _write_json(self._output_dir / "token_usage.json", usage)

    def save_scenario_descriptions(self, scenarios: list[dict]) -> None:
        _write_json(
            self._output_dir / "scenario_descriptions.json",
            [
                {"scenario_id": scenario["id"], "description": scenario["description"]}
                for scenario in scenarios
            ],
        )

    def save_eval_data(self, eval_data: dict[str, list[dict]]) -> None:
        """Persist the sampled per-scenario eval examples as one JSONL file.

        One record per line: {"scenario_id": ..., <all original example fields>}.
        Aggregated across the full scenario family so the entire run's training
        slice is reproducible from a single file alongside config.json.
        """
        out_path = self._output_dir / "eval_data.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for sid, examples in eval_data.items():
                for ex in examples:
                    record = {"scenario_id": sid, **ex}
                    f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")

    def save_seeder_output(self, topologies: list[Topology]) -> None:
        _write_json(
            self._output_dir / "seeder_output.json",
            [
                {
                    "topology": topology.topology,
                    "structural_rationale": topology.structural_rationale,
                }
                for topology in topologies
            ],
        )

    def save_member(self, member: Member) -> None:
        member_dir = self.member_dir(member)
        member_dir.mkdir(parents=True, exist_ok=True)
        _write_json(member_dir / "topology.json", member.topology.model_dump())
        _write_json(member_dir / "member.json", self._member_summary(member))

    def save_generation(self, generation: int, population: Population) -> None:
        members = self._rank_members(population)
        best = population.best
        _write_json(
            self.generations_dir() / f"g{generation:03d}.json",
            {
                "generation": generation,
                "population_size": len(members),
                "best_member_id": best.id if best else None,
                "best_fitness": best.fitness if best else None,
                "members": [
                    self._member_summary(member, include_topology=True)
                    for member in members
                ],
            },
        )

    def save_final_results(self, generation_reached: int, population: Population) -> None:
        members = self._rank_members(population)
        best = population.best
        _write_json(
            self._output_dir / "final_results.json",
            {
                "generation_reached": generation_reached,
                "best_member_id": best.id if best else None,
                "best_fitness": best.fitness if best else None,
                "members": [
                    self._member_summary(member, include_topology=True)
                    for member in members
                ],
            },
        )

    @staticmethod
    def _rank_members(population: Population) -> list[Member]:
        return sorted(
            population.members,
            key=lambda member: (member.fitness is not None, member.fitness or 0.0),
            reverse=True,
        )

    @staticmethod
    def _scenario_score_summary(score: EvalResult) -> dict[str, Any]:
        return {
            "accuracy": score.accuracy,
            "n_examples": score.n_examples,
            "n_scored_units": score.n_scored_units,
            "n_token_units": score.n_token_units,
            "n_errors": score.n_errors,
            "avg_tokens": score.avg_tokens.model_dump(),
            "metrics": score.metrics,
        }

    def _member_summary(self, member: Member, include_topology: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": member.id,
            "generation": member.generation,
            "parent_id": member.parent_id,
            "created_by": member.created_by,
            "fitness": member.fitness,
            "raw_accuracy": member.raw_accuracy,
            "avg_tokens": member.avg_tokens,
            "token_budget": member.token_budget,
            "token_penalty_lambda": member.token_penalty_lambda,
            "token_budget_violation": member.token_budget_violation,
            "token_penalty": member.token_penalty,
            "completed_scenarios": sorted(member.scores.keys()),
            "total_scenarios": len(self._scenarios),
            "scenarios": {
                sid: self._scenario_score_summary(score)
                for sid, score in member.scores.items()
            },
        }
        if include_topology:
            data["topology"] = member.topology.topology
            data["structural_rationale"] = member.topology.structural_rationale
        return data
