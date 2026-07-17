#!/usr/bin/env python3
"""ReMAS SciCode experiment over complete scientific-code trajectories."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.scicode_benchmark import (
    SCICODE_FIELD_LABELS,
    MaterialScienceSciCodeBenchmark,
    MathematicsSciCodeBenchmark,
    PhysicsSciCodeBenchmark,
)
from ReMAS.core.logging_utils import configure_logging
from ReMAS.experiments.common import (
    add_common_experiment_args,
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

OUTPUT_DIR = ROOT / "artifacts" / "scicode"
SCENARIO_IDS = ("mathematics", "physics", "material_science")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS SciCode Experiment")
    add_common_experiment_args(parser)
    add_common_llm_args(parser)
    parser.add_argument(
        "--scicode-data-dir",
        default=os.path.expanduser("~/.ReMAS/data/scicode"),
        help="Dataset cache and default test_data.h5 directory.",
    )
    parser.add_argument(
        "--scicode-h5py-file",
        default=None,
        help="Path to the official SciCode test_data.h5 file.",
    )
    parser.add_argument(
        "--scicode-evaluation-timeout",
        type=int,
        default=1800,
        help="Official per-subproblem Python execution timeout in seconds.",
    )
    parser.set_defaults(
        final_eval_examples=3,
        executor_temperature=1.0,
        api_concurrency=3,
    )
    args = parser.parse_args()
    resolve_llm_args(args)
    return args


def build_scenarios(args: argparse.Namespace) -> list[dict]:
    benchmark_kwargs = {
        "path": args.scicode_data_dir,
        "h5py_file": args.scicode_h5py_file,
        "split_seed": args.seed,
        "search_problems": 3,
        "evaluation_problems": 10,
        "evaluation_timeout": args.scicode_evaluation_timeout,
    }
    benchmarks = {
        "mathematics": MathematicsSciCodeBenchmark(**benchmark_kwargs),
        "physics": PhysicsSciCodeBenchmark(**benchmark_kwargs),
        "material_science": MaterialScienceSciCodeBenchmark(**benchmark_kwargs),
    }
    return [
        {
            "id": field,
            "description": (
                f"Solve the next subproblem in an ordered SciCode "
                f"{SCICODE_FIELD_LABELS[field]} research-coding trajectory. "
                "Use the scientist-provided background, required function signature, "
                "dependencies, and previously generated functions in the prompt. "
                "Return only executable Python code for the current subproblem."
            ),
            "input_fields": "problem",
            "output_fields": "code",
            "benchmark": benchmarks[field],
            "search_mode": "dev",
        }
        for field in SCENARIO_IDS
    ]


async def main() -> None:
    args = parse_args()
    from ReMAS.core.optimizer import RobustOptimizer

    api_key = get_api_key(args)
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)
    scenarios = build_scenarios(args)
    for scenario in scenarios:
        scenario["benchmark"].ensure_evaluator_ready()

    manifests = {
        scenario["id"]: scenario["benchmark"].split_manifest()
        for scenario in scenarios
    }
    print_run_header(
        "ReMAS — SciCode Experiment",
        args,
        scenario_label="Fields",
        scenario_values=[SCICODE_FIELD_LABELS[field] for field in SCENARIO_IDS],
        extra_lines=[
            ("Execution unit", "complete main problem"),
            ("Fitness", "subproblem pass rate"),
            ("Reported metric", "main problem resolve rate"),
            ("Search problems", 3),
            ("Held-out max", 10),
        ],
    )
    print("  Fixed problem split:")
    for field, manifest in manifests.items():
        print(
            f"    {field:<20} search={manifest['search']}  "
            f"heldout={manifest['evaluation']}"
        )

    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_llm=executor_llm,
        benchmark=scenarios[0]["benchmark"],
        scenarios=scenarios,
        task_description=(
            "Generate correct Python implementations for sequential subproblems "
            "from realistic scientific research-coding problems. A main problem "
            "is executed as an ordered trajectory, and every non-skipped subproblem "
            "is tested independently by the official SciCode evaluator."
        ),
        output_dir=OUTPUT_DIR,
        population_size=args.population_size,
        max_topology_nodes=args.max_topology_nodes,
        compilations_per_scenario=args.compilations_per_scenario,
        generation_limit=args.generation_limit,
        final_eval_examples=args.final_eval_examples,
        screening_examples=args.screening_examples,
        seed=args.seed,
        mutations_per_generation=args.mutations_per_generation,
        token_budget=args.token_budget,
        token_penalty_lambda=args.token_penalty_lambda,
        enable_prompt_optimization=args.enable_prompt_optimization,
        enable_scenario_grounding=args.enable_scenario_grounding,
        api_concurrency=args.api_concurrency,
    )

    result = await optimizer.run()
    print_run_summary(result, OUTPUT_DIR, score_width=24)
    save_population_report(
        optimizer,
        OUTPUT_DIR,
        args,
        title="ReMAS — SciCode Experiment Results",
        filename_prefix="scicode_experiment",
        scenario_label="Fields",
        scenario_values=[SCICODE_FIELD_LABELS[field] for field in SCENARIO_IDS],
        score_width=24,
    )


if __name__ == "__main__":
    asyncio.run(main())
