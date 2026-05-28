#!/usr/bin/env python3
"""ReMAS MMLU-Pro Experiment: Evolutionary topology search over academic multiple-choice questions."""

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

from ReMAS.benchmark.category_mmlu_pro_benchmark import CategoryMMLUProBenchmark
from ReMAS.benchmark.mmlu_pro_benchmark import MMLUPro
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

OUTPUT_DIR = ROOT / "artifacts" / "mmlu_pro"

CATEGORIES = {
    "physics": "Multiple-choice questions involving physical principles and problem-solving in areas such as mechanics, energy, forces, waves, electricity, thermodynamics, and related concepts. The answer is selected from options A to J.",

    "economics": "Multiple-choice questions involving economic principles and reasoning about markets, incentives, tradeoffs, microeconomics, macroeconomics, and related concepts. The answer is selected from options A to J.",

    "philosophy": "Multiple-choice questions involving philosophical concepts, arguments, ethics, logic, knowledge, reality, and related ideas. The answer is selected from options A to J.",

    "engineering": "Multiple-choice questions involving engineering concepts, applied science, systems, mechanics, design principles, formula derivations, and multi-step problem solving. The answer is selected from options A to J.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS MMLU-Pro Experiment")
    add_common_experiment_args(parser)
    add_common_llm_args(parser)
    args = parser.parse_args()
    resolve_llm_args(args)
    return args


def build_scenarios(benchmark: MMLUPro) -> list[dict]:
    input_keys = benchmark.get_input_keys() or []
    output_keys = benchmark.get_output_keys() or []
    if not input_keys or not output_keys:
        raise ValueError("MMLU-Pro benchmark must define non-empty input and output keys.")

    input_fields = ", ".join(input_keys)
    output_fields = ", ".join(output_keys)

    return [
        {
            "id": category,
            "description": description,
            "input_fields": input_fields,
            "output_fields": output_fields,
            "benchmark": CategoryMMLUProBenchmark(category=category),
        }
        for category, description in CATEGORIES.items()
    ]


async def main() -> None:
    args = parse_args()
    from ReMAS.core.optimizer import RobustOptimizer

    api_key = get_api_key(args)
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)

    benchmark = MMLUPro()
    scenarios = build_scenarios(benchmark)

    print_run_header(
        "ReMAS — MMLU-Pro Experiment",
        args,
        scenario_label="Categories",
        scenario_values=CATEGORIES,
    )

    task_desc = (
        "A family of expert-level 10-way multiple-choice question-answering scenarios "
        "spanning academic disciplines such as law, history, philosophy, engineering, "
        "and related fields. Each scenario represents one discipline-specific slice of "
        "this family, while all scenarios share the same task format: a domain-specific "
        "question followed by ten labeled answer options, with one correct answer given "
        "as a single letter A-J."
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
    print_run_summary(result, OUTPUT_DIR, score_width=30)
    save_population_report(
        optimizer,
        OUTPUT_DIR,
        args,
        title="ReMAS — MMLU-Pro Experiment Results",
        filename_prefix="mmlu_pro_experiment",
        scenario_label="Categories",
        scenario_values=CATEGORIES,
        score_width=30,
    )


if __name__ == "__main__":
    asyncio.run(main())
