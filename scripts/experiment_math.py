#!/usr/bin/env python3
"""ReMAS MATH Experiment: Evolutionary topology search over competition mathematics."""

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

from ReMAS.benchmark.math_benchmark import MATH
from ReMAS.benchmark.subject_math_benchmark import SubjectMATHBenchmark
from ReMAS.core.logging_utils import configure_logging
from ReMAS.experiments.common import (
    add_common_experiment_args,
    add_common_llm_args,
    build_executor_llm_config,
    build_optimizer_llms,
    print_run_header,
    print_run_summary,
    save_population_report,
)

configure_logging(level=logging.WARNING, package_level=logging.DEBUG)

OUTPUT_DIR = ROOT / "artifacts" / "math"

SUBJECTS = [
    (
        "Number Theory",
        "Solve competition-level number theory problems step by step and state the final answer inside \\boxed{}.",
    ),
    (
        "Precalculus",
        "Solve competition-level precalculus problems step by step and state the final answer inside \\boxed{}.",
    ),
    (
        "Counting & Probability",
        "Solve competition-level counting and probability problems step by step and state the final answer inside \\boxed{}.",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS MATH Experiment")
    add_common_experiment_args(parser)
    add_common_llm_args(parser)
    return parser.parse_args()


def build_scenarios() -> list[dict]:
    return [
        {
            "id": subject.lower().replace(" ", "_").replace("&", "and"),
            "description": description,
            "input_fields": "problem",
            "output_fields": "solution",
            "benchmark": SubjectMATHBenchmark(subject=subject, level="Level 5"),
        }
        for subject, description in SUBJECTS
    ]


async def main() -> None:
    args = parse_args()
    from ReMAS.core.optimizer import RobustOptimizer

    api_key = os.getenv("OPENROUTER_API_KEY", "local")
    is_local = api_key == "local"

    if not is_local and not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY is not set. "
              "For local LLMs, set OPENROUTER_API_KEY=local and configure *_BASE_URL above.")
        sys.exit(1)

    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)
    scenarios = build_scenarios()
    subject_names = [s for s, _ in SUBJECTS]

    print_run_header(
        "ReMAS — MATH Experiment",
        args,
        scenario_label="Subjects",
        scenario_values=subject_names,
    )

    benchmark = MATH()
    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_llm=executor_llm,
        benchmark=benchmark,
        scenarios=scenarios,
        task_description=(
            "Solve competition mathematics problems across multiple subjects "
            "(algebra, geometry, number theory, counting and probability). "
            "Produce a complete step-by-step solution with the final answer in \\boxed{}."
        ),
        output_dir=OUTPUT_DIR,
        seed_population_size=args.seed_population_size,
        population_size=args.population_size,
        max_topology_nodes=args.max_topology_nodes,
        compilations_per_scenario=args.compilations_per_scenario,
        generation_limit=args.generation_limit,
        final_eval_examples=args.final_eval_examples,
        seed=args.seed,
        mutations_per_generation=args.mutations_per_generation,
        token_budget=args.token_budget,
        token_penalty_lambda=args.token_penalty_lambda,
        enable_prompt_optimization=args.enable_prompt_optimization,
        enable_scenario_grounding=args.enable_scenario_grounding,
        api_concurrency=args.api_concurrency,
    )

    result = await optimizer.run()
    print_run_summary(result, OUTPUT_DIR, score_width=30)
    save_population_report(
        optimizer,
        OUTPUT_DIR,
        args,
        title="ReMAS — MATH Experiment Results",
        filename_prefix="math_experiment",
        scenario_label="Subjects",
        scenario_values=subject_names,
        score_width=30,
    )


if __name__ == "__main__":
    asyncio.run(main())
