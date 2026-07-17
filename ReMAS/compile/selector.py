from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.compile.compiler import CompilerOutput, TopologyCompiler, format_failure_traces
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import (
    EvalResult,
    FailureTrace,
    WorkflowRunner,
    WorkflowValidationError,
    sample_failure_traces,
)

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
    fidelity: str | None = None,
) -> dict[str, Any]:
    if quick_eval is not None and fidelity is None:
        fidelity = "full"
    return {
        "candidate": candidate,
        "node_roles": compiled.node_roles,
        "compilation_rationale": compiled.compilation_rationale,
        "quick_eval": quick_eval.model_dump() if quick_eval is not None else None,
        "fidelity": fidelity,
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
    Multi-candidate compilation with immediate candidate persistence and
    sequential refinement; the best-scoring candidate is selected.
    """

    def __init__(
        self,
        compiler: TopologyCompiler,
        runner: WorkflowRunner,
        benchmark: Benchmark,
        compilations_per_scenario: int = 3,
        max_compile_repair_attempts: int = 3,
        screen_size: int = 6,
        screen_subset_dir: Path | None = None,
    ) -> None:
        if compilations_per_scenario < 1:
            raise ValueError("compilations_per_scenario must be at least 1.")
        if max_compile_repair_attempts < 0:
            raise ValueError("max_compile_repair_attempts must be non-negative.")
        if screen_size < 0:
            raise ValueError("screen_size must be non-negative.")
        self._compiler = compiler
        self._runner = runner
        self._benchmark = benchmark
        self._compilations_per_scenario = compilations_per_scenario
        self._max_compile_repair_attempts = max_compile_repair_attempts
        self._screen_size = screen_size
        self._screen_subset_dir = screen_subset_dir
        # scenario_id -> staged screening indices into that scenario's fixed
        # eval_data list; derived once from the seed member's full baseline.
        self._screen_splits: dict[str, dict[str, Any]] = {}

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
        fidelity: str | None = None,
    ) -> None:
        candidate_dir = self._candidate_dir(scenario_dir, index)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "workflow.py").write_text(compiled.workflow_code.strip(), encoding="utf-8")
        _write_json(
            candidate_dir / "meta.json",
            _candidate_meta(_candidate_name(index), compiled, quick_eval, fidelity),
        )

    def _save_selection(
        self,
        scenario_dir: Path,
        best_idx: int,
        quick_results: list[EvalResult] | None = None,
        skipped: bool = False,
        skip_reason: str | None = None,
        fidelities: list[str] | None = None,
        screen_accuracies: list[float] | None = None,
        screen_indices: list[int] | None = None,
        confirmation_accuracies: list[float | None] | None = None,
        confirmation_indices: list[int] | None = None,
    ) -> None:
        _write_json(
            scenario_dir / "selection.json",
            {
                "selected_candidate": _candidate_name(best_idx),
                "selection_skipped": skipped,
                "selection_skip_reason": skip_reason,
                "screen_indices": screen_indices,
                "confirmation_indices": confirmation_indices,
                "candidates": (
                    [
                        {
                            "candidate": _candidate_name(i),
                            "accuracy": result.accuracy,
                            "n_errors": result.n_errors,
                            "n_examples": result.n_examples,
                            "n_scored_units": result.n_scored_units,
                            "n_token_units": result.n_token_units,
                            "avg_tokens_total": result.avg_tokens.total,
                            "metrics": result.metrics,
                            "fidelity": fidelities[i] if fidelities else "full",
                            "screen_accuracy": (
                                screen_accuracies[i] if screen_accuracies else None
                            ),
                            "confirmation_accuracy": (
                                confirmation_accuracies[i]
                                if confirmation_accuracies is not None
                                else None
                            ),
                        }
                        for i, result in enumerate(quick_results or [])
                    ]
                ),
            },
        )

    def _save_refiner_traces(
        self,
        scenario_dir: Path,
        index: int,
        traces: list[FailureTrace],
    ) -> None:
        if not traces:
            return
        candidate_dir = self._candidate_dir(scenario_dir, index)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        trace_text = format_failure_traces(traces).strip()
        if trace_text:
            (candidate_dir / "refiner_traces.txt").write_text(
                trace_text + "\n",
                encoding="utf-8",
            )

    # ── Screening helpers ─────────────────────────────────────────────────────

    def _screening_active(self, eval_data: list[dict]) -> bool:
        return (
            self._compilations_per_scenario > 1
            and self._screen_size > 0
            and len(eval_data) >= 2 * self._screen_size
        )

    @staticmethod
    def _weighted_accuracy(records: list[dict[str, Any]]) -> float:
        weights = [max(0, int(r.get("score_weight", 1))) for r in records]
        total = sum(weights)
        if total <= 0:
            return 0.0
        return sum(
            float(r.get("score", 0.0)) * w for r, w in zip(records, weights)
        ) / total

    @staticmethod
    def _screen_margin(records: list[dict[str, Any]]) -> float:
        """Screen-accuracy margin equivalent to one scored unit of the subset."""
        units = sum(max(0, int(r.get("score_weight", 1))) for r in records)
        return 1.0 / max(1, units)

    @staticmethod
    def _stratified_batch(
        failures: list[int],
        successes: list[int],
        *,
        size: int,
        failure_target: int,
    ) -> list[int]:
        """Select one failure/success batch and backfill from either stratum."""
        success_target = max(0, size - failure_target)
        chosen = failures[:failure_target] + successes[:success_target]
        if len(chosen) < size:
            used = set(chosen)
            remaining = [i for i in failures + successes if i not in used]
            chosen.extend(remaining[: size - len(chosen)])
        return sorted(chosen)

    def _derive_split(
        self,
        sid: str,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Fix the scenario's two screening stages from baseline scores.

        The default first stage is four baseline failures plus two successes.
        If either stratum is too small, the other one fills every open slot. A
        four-example confirmation stage targets two additional failures and two
        additional successes. Both stages are reused for every later candidate.
        """
        k = self._screen_size
        scores = [float(r.get("score", 0.0)) for r in records]
        failures = sorted(
            (i for i, score in enumerate(scores) if score < 1.0 - 1e-12),
            key=lambda i: (scores[i], i),
        )
        successes = [i for i, score in enumerate(scores) if score >= 1.0 - 1e-12]

        if k == 1:
            initial_failure_target = 1
        else:
            initial_failure_target = min(k - 1, max(1, round(2 * k / 3)))
        initial = self._stratified_batch(
            failures,
            successes,
            size=k,
            failure_target=initial_failure_target,
        )

        initial_set = set(initial)
        remaining_failures = [i for i in failures if i not in initial_set]
        remaining_successes = [i for i in successes if i not in initial_set]
        confirmation_size = min(4, len(records) - len(initial))
        confirmation_failure_target = (confirmation_size + 1) // 2
        confirmation = self._stratified_batch(
            remaining_failures,
            remaining_successes,
            size=confirmation_size,
            failure_target=confirmation_failure_target,
        )

        info: dict[str, Any] = {
            "initial": initial,
            "confirmation": confirmation,
            "baseline_scores": scores,
            "baseline_failure_count": len(failures),
            "baseline_success_count": len(successes),
            "initial_failure_count": sum(scores[i] < 1.0 - 1e-12 for i in initial),
            "initial_success_count": sum(scores[i] >= 1.0 - 1e-12 for i in initial),
            "confirmation_failure_count": sum(
                scores[i] < 1.0 - 1e-12 for i in confirmation
            ),
            "confirmation_success_count": sum(
                scores[i] >= 1.0 - 1e-12 for i in confirmation
            ),
        }
        if self._screen_subset_dir is not None:
            self._screen_subset_dir.mkdir(parents=True, exist_ok=True)
            _write_json(
                self._screen_subset_dir / f"{sid}.json",
                {
                    "scenario_id": sid,
                    "source": "baseline_failure_success_stratified",
                    "screen_size": k,
                    "screen_indices": initial,
                    "screen_example_ids": [records[i].get("example_id") for i in initial],
                    "confirmation_indices": confirmation,
                    "confirmation_example_ids": [
                        records[i].get("example_id") for i in confirmation
                    ],
                    "rest_indices": [
                        i
                        for i in range(len(records))
                        if i not in initial_set and i not in set(confirmation)
                    ],
                    "baseline_scores": scores,
                    "baseline_failure_count": info["baseline_failure_count"],
                    "baseline_success_count": info["baseline_success_count"],
                    "screen_failure_count": info["initial_failure_count"],
                    "screen_success_count": info["initial_success_count"],
                    "confirmation_failure_count": info["confirmation_failure_count"],
                    "confirmation_success_count": info["confirmation_success_count"],
                },
            )
        return info

    @staticmethod
    def _stratum_accuracy(
        records: list[dict[str, Any]],
        indices: list[int],
        baseline_scores: list[float],
        *,
        failure: bool,
    ) -> float | None:
        selected = [
            record
            for record, index in zip(records, indices)
            if (baseline_scores[index] < 1.0 - 1e-12) == failure
        ]
        if not selected:
            return None
        return CompilationSelector._weighted_accuracy(selected)

    @classmethod
    def _stratified_accuracy(
        cls,
        records: list[dict[str, Any]],
        indices: list[int],
        baseline_scores: list[float],
    ) -> float:
        """Estimate full accuracy using the baseline strata's true proportions."""
        total = len(baseline_scores)
        failure_total = sum(score < 1.0 - 1e-12 for score in baseline_scores)
        success_total = total - failure_total
        failure_accuracy = cls._stratum_accuracy(
            records, indices, baseline_scores, failure=True
        )
        success_accuracy = cls._stratum_accuracy(
            records, indices, baseline_scores, failure=False
        )
        if failure_total and failure_accuracy is None:
            return cls._weighted_accuracy(records)
        if success_total and success_accuracy is None:
            return cls._weighted_accuracy(records)
        return (
            failure_total * float(failure_accuracy or 0.0)
            + success_total * float(success_accuracy or 0.0)
        ) / max(1, total)

    async def _compile_validated(
        self,
        topology: Topology,
        scenario: dict,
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
        eval_data: list[dict],
        parent_member: Member | None = None,
    ) -> tuple[CompilerOutput, EvalResult]:
        scenario_dir = output_dir / scenario["id"]
        scenario_dir.mkdir(parents=True, exist_ok=True)
        (scenario_dir / "candidates").mkdir(exist_ok=True)

        bench = scenario.get("benchmark") or self._benchmark
        dry_run_example = eval_data[0] if eval_data else None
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
                topology, scenario, bench=bench,
                dry_run_example=dry_run_example,
                parent_topology=parent_topology,
                parent_workflow_code=parent_workflow_code,
                parent_score=parent_score_val,
            )
            self._save_candidate(scenario_dir, 0, out)
            result = await self._runner.evaluate(
                out.workflow_code, eval_data, bench, scenario["id"]
            )
            self._save_candidate(scenario_dir, 0, out, result)
            self._save_selection(
                scenario_dir,
                0,
                [result],
                skipped=True,
                skip_reason="single_candidate",
            )
            _write_json(scenario_dir / "final_score.json", result.model_dump())
            return out, result

        if self._screening_active(eval_data):
            return await self._select_screened(
                topology,
                scenario,
                scenario_dir,
                eval_data,
                bench=bench,
                dry_run_example=dry_run_example,
                parent_topology=parent_topology,
                parent_workflow_code=parent_workflow_code,
                parent_score_val=parent_score_val,
            )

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
                out.workflow_code, eval_data, bench, scenario["id"]
            )
            step_results.append(eval_result)
            self._save_candidate(scenario_dir, i, out, eval_result)

            if i == 0 and eval_result.accuracy == 1.0:
                result = eval_result
                self._save_selection(
                    scenario_dir,
                    0,
                    step_results,
                    skipped=True,
                    skip_reason="perfect_c0",
                )
                _write_json(scenario_dir / "final_score.json", result.model_dump())
                return out, result

            if i < D - 1:
                self._save_refiner_traces(scenario_dir, i, current_traces)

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

        best_idx = max(
            range(len(step_results)),
            key=lambda i: (
                step_results[i].accuracy,
                -step_results[i].n_errors,
                -step_results[i].avg_tokens.total,
                -i,
            ),
        )
        best_compilation = step_compilations[best_idx]
        winner_result = step_results[best_idx]

        result = winner_result
        self._save_selection(scenario_dir, best_idx, step_results)
        _write_json(scenario_dir / "final_score.json", result.model_dump())

        return best_compilation, result

    async def _select_screened(
        self,
        topology: Topology,
        scenario: dict,
        scenario_dir: Path,
        eval_data: list[dict],
        bench: Benchmark,
        dry_run_example: dict | None,
        parent_topology: str | None,
        parent_workflow_code: str | None,
        parent_score_val: float | None,
    ) -> tuple[CompilerOutput, EvalResult]:
        """Sequential refinement with a baseline-derived 6 -> 10 -> full race."""
        sid = scenario["id"]
        D = self._compilations_per_scenario
        split_info = self._screen_splits.get(sid)

        compilations: list[CompilerOutput] = []
        stage_results: list[EvalResult] = []
        full_results: list[EvalResult | None] = []
        full_record_cache: list[list[dict[str, Any]] | None] = []
        comparison_records: list[list[dict[str, Any]]] = []
        comparison_indices: list[list[int]] = []
        stage_tokens: list[dict[str, int]] = []
        screen_accs: list[float] = []
        confirmation_accs: list[float | None] = []
        fidelities: list[str] = []
        current_traces: list[FailureTrace] = []
        step_history: list[dict] = []

        for i in range(D):
            out = await self._compile_validated(
                topology,
                scenario,
                bench=bench,
                dry_run_example=dry_run_example,
                traces=current_traces if current_traces else None,
                prior_code=compilations[i - 1].workflow_code if i > 0 else None,
                prior_score=screen_accs[i - 1] if i > 0 else None,
                modification_history=step_history[:] if step_history else None,
                parent_topology=parent_topology if i == 0 else None,
                parent_workflow_code=parent_workflow_code if i == 0 else None,
                parent_score=parent_score_val if i == 0 else None,
            )
            compilations.append(out)

            if split_info is None:
                # First candidate of the run for this scenario (the seed
                # member's c0): its full evaluation defines both race stages.
                result, records, tokens = await self._runner.evaluate_records(
                    out.workflow_code, eval_data, bench, sid
                )
                split_info = self._derive_split(sid, records)
                self._screen_splits[sid] = split_info
                initial_indices = list(split_info["initial"])
                s_records = [records[j] for j in initial_indices]
                screen_acc = self._weighted_accuracy(s_records)
                full_results.append(result)
                full_record_cache.append(records)
                fidelities.append("full")
            else:
                initial_indices = list(split_info["initial"])
                subset = [eval_data[j] for j in initial_indices]
                result, records, tokens = await self._runner.evaluate_records(
                    out.workflow_code, subset, bench, sid
                )
                s_records = records
                screen_acc = result.accuracy
                full_results.append(None)
                full_record_cache.append(None)
                fidelities.append("screen")

            stage_results.append(result)
            comparison_records.append(s_records)
            comparison_indices.append(initial_indices[:])
            stage_tokens.append(tokens)
            screen_accs.append(screen_acc)
            confirmation_accs.append(None)
            self._save_candidate(scenario_dir, i, out, result, fidelity=fidelities[i])

            if i == 0 and full_results[0] is not None and full_results[0].accuracy == 1.0:
                self._save_selection(
                    scenario_dir,
                    0,
                    stage_results,
                    skipped=True,
                    skip_reason="perfect_c0",
                    fidelities=fidelities,
                    screen_accuracies=screen_accs,
                    screen_indices=list(split_info["initial"]),
                    confirmation_accuracies=confirmation_accs,
                    confirmation_indices=list(split_info["confirmation"]),
                )
                _write_json(scenario_dir / "final_score.json", full_results[0].model_dump())
                return out, full_results[0]

            if i > 0:
                prev_acc = screen_accs[i - 1]
                if screen_acc > prev_acc:
                    outcome = "improved"
                elif screen_acc < prev_acc:
                    outcome = "regressed"
                else:
                    outcome = "equal"
                step_history.append({
                    "step": i,
                    "rationale": out.compilation_rationale,
                    "score": screen_acc,
                    "outcome": outcome,
                })

            if i < D - 1:
                current_traces = sample_failure_traces(s_records, sid)
                self._save_refiner_traces(scenario_dir, i, current_traces)

        assert split_info is not None
        baseline_scores = list(split_info["baseline_scores"])
        initial_indices = list(split_info["initial"])
        confirmation_indices = list(split_info["confirmation"])
        n_candidates = len(compilations)

        # Stage 1 only eliminates a candidate when another candidate is no
        # worse on both baseline strata and leads by more than one scored unit.
        failure_accs = [
            self._stratum_accuracy(
                records,
                indices,
                baseline_scores,
                failure=True,
            )
            for records, indices in zip(comparison_records, comparison_indices)
        ]
        success_accs = [
            self._stratum_accuracy(
                records,
                indices,
                baseline_scores,
                failure=False,
            )
            for records, indices in zip(comparison_records, comparison_indices)
        ]

        def no_worse(left: float | None, right: float | None) -> bool:
            return left is None or right is None or left >= right - 1e-12

        stage_one_survivors = [
            i
            for i in range(n_candidates)
            if not any(
                j != i
                and no_worse(failure_accs[j], failure_accs[i])
                and no_worse(success_accs[j], success_accs[i])
                and screen_accs[j] - screen_accs[i]
                > self._screen_margin(comparison_records[j]) + 1e-9
                for j in range(n_candidates)
            )
        ]

        # Stage 2: ambiguous candidates receive the same four additional
        # examples. Their score is reweighted using the baseline failure and
        # success proportions so the 4/2 screen does not bias the estimate.
        confirmation_used = len(stage_one_survivors) > 1 and bool(confirmation_indices)
        if confirmation_used:
            confirmation_data = [eval_data[j] for j in confirmation_indices]

            async def _confirm(i: int) -> None:
                cached = full_record_cache[i]
                if cached is not None:
                    extra_records = [cached[j] for j in confirmation_indices]
                else:
                    _, extra_records, extra_tokens = await self._runner.evaluate_records(
                        compilations[i].workflow_code,
                        confirmation_data,
                        bench,
                        sid,
                    )
                    stage_tokens[i] = {
                        key: stage_tokens[i][key] + extra_tokens[key]
                        for key in ("prompt_tokens", "completion_tokens", "total")
                    }
                comparison_records[i] = comparison_records[i] + extra_records
                comparison_indices[i] = comparison_indices[i] + confirmation_indices
                confirmation_accs[i] = self._stratified_accuracy(
                    comparison_records[i],
                    comparison_indices[i],
                    baseline_scores,
                )
                if cached is None:
                    stage_results[i] = WorkflowRunner.result_from_records(
                        comparison_records[i],
                        stage_tokens[i],
                        sid,
                        len(comparison_records[i]),
                        bench,
                    )
                    fidelities[i] = "stage10"
                    self._save_candidate(
                        scenario_dir,
                        i,
                        compilations[i],
                        stage_results[i],
                        fidelity="stage10",
                    )

            await asyncio.gather(*[_confirm(i) for i in stage_one_survivors])

            confirmation_winner = max(
                stage_one_survivors,
                key=lambda i: (
                    float(confirmation_accs[i] or 0.0),
                    -stage_results[i].n_errors,
                    -stage_results[i].avg_tokens.total,
                    -i,
                ),
            )
            confirmation_margin = self._screen_margin(
                comparison_records[confirmation_winner]
            )
            promoted = [
                i
                for i in stage_one_survivors
                if float(confirmation_accs[confirmation_winner] or 0.0)
                - float(confirmation_accs[i] or 0.0)
                <= confirmation_margin + 1e-9
            ]
        else:
            promoted = stage_one_survivors

        async def _promote(i: int) -> None:
            evaluated = set(comparison_indices[i])
            rest_data = [ex for j, ex in enumerate(eval_data) if j not in evaluated]
            _, rest_records, rest_tokens = await self._runner.evaluate_records(
                compilations[i].workflow_code, rest_data, bench, sid
            )
            combined_tokens = {
                key: stage_tokens[i][key] + rest_tokens[key]
                for key in ("prompt_tokens", "completion_tokens", "total")
            }
            full_results[i] = WorkflowRunner.result_from_records(
                comparison_records[i] + rest_records,
                combined_tokens,
                sid,
                len(eval_data),
                bench,
            )
            fidelities[i] = "full"
            self._save_candidate(
                scenario_dir, i, compilations[i], full_results[i], fidelity="full"
            )

        await asyncio.gather(
            *[_promote(i) for i in promoted if full_results[i] is None]
        )

        eligible = [i for i in range(n_candidates) if full_results[i] is not None]
        best_idx = max(
            eligible,
            key=lambda i: (
                full_results[i].accuracy,
                -full_results[i].n_errors,
                -full_results[i].avg_tokens.total,
                -i,
            ),
        )
        result = full_results[best_idx]
        final_results = [
            full_results[i] if full_results[i] is not None else stage_results[i]
            for i in range(n_candidates)
        ]
        self._save_selection(
            scenario_dir,
            best_idx,
            final_results,
            fidelities=fidelities,
            screen_accuracies=screen_accs,
            screen_indices=initial_indices,
            confirmation_accuracies=confirmation_accs,
            confirmation_indices=confirmation_indices if confirmation_used else [],
        )
        _write_json(scenario_dir / "final_score.json", result.model_dump())
        return compilations[best_idx], result
