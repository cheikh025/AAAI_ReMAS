from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.compile.compiler import CompilerOutput, TopologyCompiler
from ReMAS.core.topology import Topology
from ReMAS.evaluate.prompt_optimizer import PromptOptimizer
from ReMAS.evaluate.runner import EvalResult, FailureTrace, WorkflowRunner, WorkflowValidationError

if TYPE_CHECKING:
    from ReMAS.core.population import Member

logger = logging.getLogger(__name__)


def _write_json(path: Path, data: dict[str, Any] | list[Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _candidate_name(index: int) -> str:
    return f"c{index}"


def _candidate_meta(
    candidate: str,
    compiled: CompilerOutput,
    quick_eval: EvalResult | None = None,
) -> dict[str, Any]:
    return {
        "candidate": candidate,
        "node_roles": compiled.node_roles,
        "compilation_rationale": compiled.compilation_rationale,
        "quick_eval": quick_eval.model_dump() if quick_eval is not None else None,
    }


def _repair_feedback(
    compiled: CompilerOutput,
    error: WorkflowValidationError,
    attempt: int,
    max_attempts: int,
) -> str:
    return (
        "The previous workflow_code failed validation before it could be accepted.\n"
        f"Validation stage: {error.stage}\n"
        f"Repair attempt: {attempt} of {max_attempts}\n\n"
        "Traceback:\n"
        f"{error.traceback_text}\n\n"
        "Failed workflow_code:\n"
        "```python\n"
        f"{compiled.workflow_code.strip()}\n"
        "```\n\n"
        "Return a corrected complete workflow_code. Use the same topology and "
        "fix the validation error.\n\n"
    )


class CompilationSelector:
    """
    Multi-candidate compilation with immediate candidate persistence and optional
    post-selection COPRO refinement.
    """

    def __init__(
        self,
        compiler: TopologyCompiler,
        runner: WorkflowRunner,
        optimizer: PromptOptimizer,
        benchmark: Benchmark,
        compilations_per_scenario: int = 3,
        max_compile_repair_attempts: int = 3,
    ) -> None:
        if compilations_per_scenario < 1:
            raise ValueError("compilations_per_scenario must be at least 1.")
        if max_compile_repair_attempts < 0:
            raise ValueError("max_compile_repair_attempts must be non-negative.")
        self._compiler = compiler
        self._runner = runner
        self._optimizer = optimizer
        self._benchmark = benchmark
        self._compilations_per_scenario = compilations_per_scenario
        self._max_compile_repair_attempts = max_compile_repair_attempts

    def total_tokens(self) -> dict[str, int]:
        return self._compiler.total_tokens()

    def _candidate_dir(self, scenario_dir: Path, index: int) -> Path:
        return scenario_dir / "candidates" / _candidate_name(index)

    def _save_candidate(
        self,
        scenario_dir: Path,
        index: int,
        compiled: CompilerOutput,
        quick_eval: EvalResult | None = None,
    ) -> None:
        candidate_dir = self._candidate_dir(scenario_dir, index)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "workflow.py").write_text(compiled.workflow_code.strip(), encoding="utf-8")
        _write_json(
            candidate_dir / "meta.json",
            _candidate_meta(_candidate_name(index), compiled, quick_eval),
        )

    def _save_selection(
        self,
        scenario_dir: Path,
        best_idx: int,
        quick_results: list[EvalResult] | None = None,
        skipped: bool = False,
    ) -> None:
        _write_json(
            scenario_dir / "selection.json",
            {
                "selected_candidate": _candidate_name(best_idx),
                "selection_skipped": skipped,
                "candidates": (
                    [
                        {
                            "candidate": _candidate_name(i),
                            "accuracy": result.accuracy,
                            "n_errors": result.n_errors,
                            "n_examples": result.n_examples,
                        }
                        for i, result in enumerate(quick_results or [])
                    ]
                ),
            },
        )

    async def _compile_validated(
        self,
        topology: Topology,
        scenario: dict,
        previous: list[CompilerOutput],
        bench: Benchmark,
        dry_run_example: dict | None,
        traces: list[FailureTrace] | None = None,
        prior_code: str | None = None,
        prior_score: float | None = None,
        modification_history: list[dict] | None = None,
        parent_topology: str | None = None,
        parent_workflow_code: str | None = None,
        parent_score: float | None = None,
    ) -> CompilerOutput:
        repair_feedback: str | None = None
        last_output: CompilerOutput | None = None

        for attempt in range(self._max_compile_repair_attempts + 1):
            # In repair attempts, suppress context so the LLM focuses only on the broken code.
            in_repair = repair_feedback is not None
            out = await self._compiler.compile(
                topology,
                scenario,
                previous=previous,
                repair_feedback=repair_feedback,
                traces=traces,
                prior_code=None if in_repair else prior_code,
                prior_score=None if in_repair else prior_score,
                modification_history=None if in_repair else modification_history,
                parent_topology=None if in_repair else parent_topology,
                parent_workflow_code=None if in_repair else parent_workflow_code,
                parent_score=None if in_repair else parent_score,
            )
            last_output = out
            try:
                await self._runner.validate_workflow_code(
                    out.workflow_code,
                    dry_run_example,
                    bench,
                    scenario["id"],
                )
                return out
            except WorkflowValidationError as exc:
                if attempt >= self._max_compile_repair_attempts:
                    logger.exception(
                        "Compiled workflow for scenario '%s' failed validation after %d repair attempt(s).",
                        scenario["id"],
                        self._max_compile_repair_attempts,
                    )
                    break

                logger.warning(
                    "Compiled workflow for scenario '%s' failed %s validation; requesting repair %d/%d.",
                    scenario["id"],
                    exc.stage,
                    attempt + 1,
                    self._max_compile_repair_attempts,
                )
                repair_feedback = _repair_feedback(
                    out,
                    exc,
                    attempt + 1,
                    self._max_compile_repair_attempts,
                )

        if last_output is None:
            raise RuntimeError("Compiler did not return any candidate workflow.")
        return last_output

    async def select(
        self,
        topology: Topology,
        scenario: dict,
        output_dir: Path,
        selection_data: list[dict],
        eval_data: list[dict],
        parent_member: Member | None = None,
    ) -> tuple[CompilerOutput, EvalResult]:
        scenario_dir = output_dir / scenario["id"]
        scenario_dir.mkdir(parents=True, exist_ok=True)
        (scenario_dir / "candidates").mkdir(exist_ok=True)

        bench = scenario.get("benchmark") or self._benchmark
        dry_run_example = selection_data[0] if selection_data else None
        D = self._compilations_per_scenario

        sid = scenario["id"]
        parent_topology = parent_member.topology.topology if parent_member else None
        parent_compiled = parent_member.compiled.get(sid) if parent_member else None
        parent_score_val = (
            parent_member.scores[sid].accuracy
            if parent_member and sid in parent_member.scores
            else None
        )
        parent_workflow_code = parent_compiled.workflow_code if parent_compiled else None

        if D == 1:
            out = await self._compile_validated(
                topology, scenario, previous=[], bench=bench,
                dry_run_example=dry_run_example,
                parent_topology=parent_topology,
                parent_workflow_code=parent_workflow_code,
                parent_score=parent_score_val,
            )
            self._save_candidate(scenario_dir, 0, out)
            self._save_selection(scenario_dir, 0, skipped=True)
            result = await self._runner.evaluate(
                out.workflow_code, eval_data, bench, scenario["id"]
            )
            _write_json(scenario_dir / "final_score.json", result.model_dump())
            return out, result

        # D > 1: sequential refinement chain.
        # Each step receives the previous candidate's full code, score, failure
        # traces, and a running modification history so it can build on or
        # correct what came before rather than recompiling from scratch.
        step_compilations: list[CompilerOutput] = []
        step_results: list[EvalResult] = []
        current_traces: list[FailureTrace] = []
        step_history: list[dict] = []

        for i in range(D):
            out = await self._compile_validated(
                topology,
                scenario,
                previous=[],
                bench=bench,
                dry_run_example=dry_run_example,
                traces=current_traces if current_traces else None,
                prior_code=step_compilations[i - 1].workflow_code if i > 0 else None,
                prior_score=step_results[i - 1].accuracy if i > 0 else None,
                modification_history=step_history[:] if step_history else None,
                parent_topology=parent_topology if i == 0 else None,
                parent_workflow_code=parent_workflow_code if i == 0 else None,
                parent_score=parent_score_val if i == 0 else None,
            )
            step_compilations.append(out)

            eval_result, current_traces = await self._runner.evaluate_with_traces(
                out.workflow_code, selection_data, bench, scenario["id"]
            )
            step_results.append(eval_result)
            self._save_candidate(scenario_dir, i, out, eval_result)

            if i > 0:
                prev_acc = step_results[i - 1].accuracy
                if eval_result.accuracy > prev_acc:
                    outcome = "improved"
                elif eval_result.accuracy < prev_acc:
                    outcome = "regressed"
                else:
                    outcome = "equal"
                step_history.append({
                    "step": i,
                    "rationale": out.compilation_rationale,
                    "score": eval_result.accuracy,
                    "outcome": outcome,
                })

        best_idx = max(range(D), key=lambda i: (step_results[i].accuracy, i))
        best_compilation = step_compilations[best_idx]
        winner_selection_result = step_results[best_idx]

        loser_tokens = sum(
            step_results[i].avg_tokens.total * step_results[i].n_examples
            for i in range(D)
            if i != best_idx
        )
        winner_selection_result = winner_selection_result.model_copy(
            update={"loser_selection_tokens": loser_tokens}
        )
        self._save_selection(scenario_dir, best_idx, step_results)

        remaining_data = eval_data[len(selection_data):]
        remaining_result = await self._runner.evaluate(
            best_compilation.workflow_code, remaining_data, bench, scenario["id"]
        )

        result = EvalResult.merge(winner_selection_result, remaining_result)
        _write_json(scenario_dir / "final_score.json", result.model_dump())

        return best_compilation, result
