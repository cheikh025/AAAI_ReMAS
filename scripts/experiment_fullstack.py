#!/usr/bin/env python3
"""ReMAS FullStackBench Experiment: Evolutionary topology search over code generation tasks."""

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

from ReMAS.benchmark.fullstack_benchmark import FullStackBench
from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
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

OUTPUT_DIR = ROOT / "artifacts" / "fullstack"

CATEGORIES = {
    "Advanced Programming": (
        "Advanced programming involves developing complex software solutions and focuses "
        "on creating efficient, scalable, and robust applications while implementing "
        "sophisticated algorithms, data structures, and design patterns."
    ),
    "Scientific Computing": (
        "Scientific computing solves complex scientific and engineering problems, which "
        "encompasses the tasks of numerical analysis, and high-performance computing to "
        "simulate, model, and analyze phenomena across various scientific disciplines."
    ),
    "Data Analysis": (
        "Data analysis is the cleaning, processing, and analysis of collected data to "
        "discover meaningful patterns and relationships to make data-driven decisions."
    ),
    "Desktop and Web Development": (
        "Desktop development encompasses a wide range of programming languages, "
        "frameworks, and tools to design, build, and maintain user-friendly interfaces "
        "and robust backend systems."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS FullStackBench Experiment")
    add_common_experiment_args(parser)
    add_common_llm_args(parser)
    parser.add_argument("--sandbox-endpoint", default=os.getenv("SANDBOX_FUSION_ENDPOINT", "http://localhost:8080"))
    parser.add_argument("--sandbox-compile-timeout", type=int, default=120)
    parser.add_argument("--sandbox-run-timeout", type=int, default=120)
    return parser.parse_args()


def build_scenarios(benchmark: FullStackBench, args: argparse.Namespace) -> list[dict]:
    input_keys = benchmark.get_input_keys() or []
    output_keys = benchmark.get_output_keys() or []
    if not input_keys or not output_keys:
        raise ValueError("FullStackBench must define non-empty input and output keys.")

    input_fields = ", ".join(input_keys)
    output_fields = ", ".join(output_keys)

    return [
        {
            "id": category.lower().replace(" ", "_").replace("&", "and"),
            "description": description,
            "input_fields": input_fields,
            "output_fields": output_fields,
            "benchmark": SubjectFullStackBench(
                category=category,
                sandbox_endpoint=args.sandbox_endpoint,
                compile_timeout=args.sandbox_compile_timeout,
                run_timeout=args.sandbox_run_timeout,
                n_hard=10,
                n_medium=10,
                build_seed=42,
            ),
        }
        for category, description in CATEGORIES.items()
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

    benchmark = FullStackBench(
        sandbox_endpoint=args.sandbox_endpoint,
        compile_timeout=args.sandbox_compile_timeout,
        run_timeout=args.sandbox_run_timeout,
    )
    scenarios = build_scenarios(benchmark, args)
    category_names = list(CATEGORIES.keys())

    print_run_header(
        "ReMAS — FullStackBench Experiment",
        args,
        scenario_label="Categories",
        scenario_values=category_names,
        extra_lines=[("Sandbox", args.sandbox_endpoint)],
    )

    task_desc = (
        "A family of code generation tasks spanning multiple application domains "
        "including advanced algorithmic programming, scientific computing, data analysis, "
        "and desktop/web development. Each scenario presents a domain-specific coding "
        "problem where the solution must be a complete, executable program or function "
        "in the appropriate programming language."
    )

    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_llm=executor_llm,
        benchmark=benchmark,
        scenarios=scenarios,
        task_description=task_desc,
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
    print_run_summary(result, OUTPUT_DIR, score_width=40)
    save_population_report(
        optimizer,
        OUTPUT_DIR,
        args,
        title="ReMAS — FullStackBench Experiment Results",
        filename_prefix="fullstack_experiment",
        scenario_label="Categories",
        scenario_values=category_names,
        score_width=40,
    )


if __name__ == "__main__":
    asyncio.run(main())
