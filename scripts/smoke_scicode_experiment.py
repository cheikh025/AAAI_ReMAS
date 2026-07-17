#!/usr/bin/env python3
"""Run a tiny SciCode experiment while preserving the full artifact pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.scicode_benchmark import (
    SCICODE_FIELD_LABELS,
    SciCodeBenchmark,
)
from ReMAS.core.logging_utils import configure_logging
from ReMAS.experiments.common import (
    add_common_llm_args,
    build_executor_llm_config,
    build_optimizer_llms,
    get_api_key,
    print_run_header,
    print_run_summary,
    resolve_llm_args,
    save_population_report,
)


configure_logging(level=logging.WARNING, package_level=logging.DEBUG)

OUTPUT_ROOT = ROOT / "artifacts" / "scicode_smoke"
SMOKE_PROBLEMS = {
    "mathematics": "1",          # one scored step
    "physics": "6",              # one scored step
    "material_science": "47",    # four scored steps
}
LOCAL_FILES = ("problems_dev.jsonl", "problems_test.jsonl")


class OneProblemSciCodeBenchmark(SciCodeBenchmark):
    """Production SciCode trajectory/evaluator backed by one local problem."""

    def __init__(
        self,
        problem: dict[str, Any],
        *,
        field: str,
        path: str,
        h5py_file: str,
        evaluation_timeout: int,
    ) -> None:
        self._smoke_problem = problem
        super().__init__(
            field=field,
            path=path,
            h5py_file=h5py_file,
            evaluation_timeout=evaluation_timeout,
            search_problems=1,
            evaluation_problems=1,
        )

    def _load_data(self) -> None:
        # The smoke run is intentionally local and never downloads benchmark data.
        self._dev_data = [self._smoke_problem]
        self._test_data = []
        self._train_data = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the real SciCode optimizer/compiler/evaluator/persistence path "
            "with one local problem per field."
        )
    )
    add_common_llm_args(parser)
    parser.add_argument("--scicode-data-dir", default="~/.ReMAS/data/scicode")
    parser.add_argument("--scicode-h5py-file", default=None)
    parser.add_argument("--scicode-evaluation-timeout", type=int, default=1800)
    parser.add_argument("--api-concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--token-budget", type=float, default=4000.0)
    parser.add_argument("--token-penalty-lambda", type=float, default=0.25)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate local inputs and print the tiny run plan without API calls.",
    )
    parser.set_defaults(executor_temperature=1.0)
    args = parser.parse_args()
    resolve_llm_args(args)

    # Fixed tiny-run controls. These deliberately cannot drift into a full search.
    args.population_size = 1
    args.generation_limit = 0
    args.mutations_per_generation = 0
    args.compilations_per_scenario = 1
    args.final_eval_examples = 1
    args.screening_examples = 0
    args.max_topology_nodes = 5
    args.enable_prompt_optimization = False
    args.enable_scenario_grounding = False
    return args


def load_local_problems(data_dir: Path) -> dict[str, dict[str, Any]]:
    wanted = set(SMOKE_PROBLEMS.values())
    found: dict[str, dict[str, Any]] = {}
    for filename in LOCAL_FILES:
        path = data_dir / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                problem = json.loads(line)
                problem_id = str(problem.get("problem_id"))
                if problem_id in wanted:
                    found[problem_id] = problem

    missing = sorted(wanted - set(found), key=int)
    if missing:
        raise FileNotFoundError(
            f"Local SciCode JSONL data is missing smoke problem IDs: {missing}"
        )
    return found


def task_uses_scicode_package(problem: dict[str, Any]) -> bool:
    tests = "\n".join(
        str(test)
        for step in problem.get("sub_steps", [])
        for test in (step.get("test_cases") or [])
    )
    return "from scicode" in tests or "import scicode" in tests or "scicode." in tests


def build_scenarios(
    args: argparse.Namespace,
    data_dir: Path,
    h5py_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    problems = load_local_problems(data_dir)
    scenarios: list[dict[str, Any]] = []
    step_counts: dict[str, int] = {}

    for field, problem_id in SMOKE_PROBLEMS.items():
        problem = problems[problem_id]
        if task_uses_scicode_package(problem):
            raise RuntimeError(
                f"Smoke problem {problem_id} unexpectedly imports the scicode package."
            )
        benchmark = OneProblemSciCodeBenchmark(
            problem,
            field=field,
            path=str(data_dir),
            h5py_file=str(h5py_file),
            evaluation_timeout=args.scicode_evaluation_timeout,
        )
        benchmark.ensure_evaluator_ready()
        step_counts[field] = benchmark.score_weight_for_example(problem)
        scenarios.append(
            {
                "id": field,
                "description": (
                    f"Solve the next subproblem in an ordered SciCode "
                    f"{SCICODE_FIELD_LABELS[field]} research-coding trajectory. "
                    "Use the provided background, function signature, dependencies, "
                    "and previously generated functions. Return executable Python code."
                ),
                "input_fields": "problem",
                "output_fields": "code",
                "benchmark": benchmark,
                "search_mode": "dev",
            }
        )
    return scenarios, step_counts


def force_deepseek_openrouter_provider(*configs: Any) -> None:
    """Honor the smoke run's explicit DeepSeek-only OpenRouter requirement."""

    for config in configs:
        config.provider = {"order": ["deepseek"], "allow_fallbacks": False}


def print_artifact_index(run_dir: Path, member_id: str) -> None:
    member_dir = run_dir / "members" / member_id
    print("\n  Key artifacts:")
    for path in (
        run_dir / "config.json",
        run_dir / "eval_data.jsonl",
        member_dir / "topology.json",
        member_dir / "member.json",
        run_dir / "generations" / "g000.json",
        run_dir / "final_results.json",
        run_dir / "token_usage.json",
    ):
        print(f"    {path}")
    print("\n  Per-field candidate artifacts:")
    for field in SMOKE_PROBLEMS:
        field_dir = member_dir / field
        print(f"    {field_dir / 'candidates' / 'c0' / 'workflow.py'}")
        print(f"    {field_dir / 'candidates' / 'c0' / 'meta.json'}")
        print(f"    {field_dir / 'selection.json'}")
        print(f"    {field_dir / 'final_score.json'}")


async def run() -> int:
    args = parse_args()
    data_dir = Path(args.scicode_data_dir).expanduser().resolve()
    h5py_file = (
        Path(args.scicode_h5py_file).expanduser().resolve()
        if args.scicode_h5py_file
        else data_dir / "test_data.h5"
    )
    if not h5py_file.is_file():
        raise FileNotFoundError(f"SciCode numeric targets are missing: {h5py_file}")

    scenarios, step_counts = build_scenarios(args, data_dir, h5py_file)
    total_steps = sum(step_counts.values())

    print("=" * 72)
    print("SCICODE TINY FULL-EXPERIMENT SMOKE TEST")
    print("=" * 72)
    print("This runs the real compiler, workflow evaluator, selector, and artifact writer.")
    print("Fixed limits: 1 member, generation 0, 1 candidate, 1 problem per field.")
    print("Selected local problems:")
    for field, problem_id in SMOKE_PROBLEMS.items():
        print(f"  {field:<20} problem={problem_id:<3} scored_steps={step_counts[field]}")
    print(f"Compiler generations: {len(scenarios)}")
    print(f"Unscored workflow-validation forwards: {len(scenarios)}")
    print(f"Scored workflow forwards: {total_steps}")
    print(
        "Minimum successful API requests for the single-agent seed: "
        f"{len(scenarios) * 2 + total_steps}"
    )
    print("Retries, structured-output fallbacks, or compile repairs can add requests.")
    print("Official scicode package needed by these tasks: no")
    print(f"H5 targets: {h5py_file}")

    if args.check_only:
        print("\nCHECK PASSED - no API calls or artifacts were created.")
        return 0

    if args.llm_backend == "openrouter" and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set; no API calls were made.")

    api_key = get_api_key(args)
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)
    if args.llm_backend == "openrouter":
        force_deepseek_openrouter_provider(
            topology_llm,
            compiler_llm,
            executor_llm,
        )

    run_dir = OUTPUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    benchmark_config = {
        "data_dir": str(data_dir),
        "h5py_file": str(h5py_file),
        "source": "local_official_jsonl",
        "with_background": True,
        "primary_fitness": "field_macro_subproblem_pass_rate",
        "reported_metric": "main_problem_resolve_rate",
        "problem_ids": dict(SMOKE_PROBLEMS),
        "scored_steps": step_counts,
        "search_problems_per_scenario": 1,
        "compilations_per_scenario": 1,
        "smoke_test": True,
        "requires_scicode_package_for_selected_tasks": False,
        "openrouter_provider": "deepseek_only" if args.llm_backend == "openrouter" else None,
        "executor_temperature": args.executor_temperature,
    }

    print_run_header(
        "ReMAS — SciCode Tiny Full-Experiment Smoke Test",
        args,
        scenario_label="Fields",
        scenario_values=list(SMOKE_PROBLEMS),
        extra_lines=[
            ("Execution unit", "complete main problem"),
            ("Problems/field", 1),
            ("Total steps", total_steps),
            ("Artifacts", run_dir),
        ],
    )

    from ReMAS.core.optimizer import RobustOptimizer

    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_llm=executor_llm,
        benchmark=scenarios[0]["benchmark"],
        scenarios=scenarios,
        task_description=(
            "Generate correct Python implementations for sequential subproblems "
            "from realistic scientific research-coding problems. Each main problem "
            "is an ordered trajectory and every subproblem is tested independently."
        ),
        output_dir=run_dir,
        population_size=1,
        max_topology_nodes=5,
        compilations_per_scenario=1,
        generation_limit=0,
        final_eval_examples=1,
        screening_examples=0,
        seed=args.seed,
        mutations_per_generation=0,
        token_budget=args.token_budget,
        token_penalty_lambda=args.token_penalty_lambda,
        enable_prompt_optimization=False,
        enable_scenario_grounding=False,
        api_concurrency=args.api_concurrency,
        benchmark_config=benchmark_config,
    )

    result = await optimizer.run()
    print_run_summary(result, run_dir, score_width=20)
    save_population_report(
        optimizer,
        run_dir,
        args,
        title="ReMAS — SciCode Tiny Full-Experiment Smoke Results",
        filename_prefix="scicode_smoke_experiment",
        scenario_label="Fields",
        scenario_values=list(SMOKE_PROBLEMS),
        score_width=20,
    )
    print_artifact_index(run_dir, result.best_member.id)
    return 0


def main() -> int:
    try:
        return asyncio.run(run())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print("=" * 72)
        print("SCICODE EXPERIMENT SMOKE TEST COULD NOT START OR COMPLETE")
        print("=" * 72)
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
