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
    build_executor_lm_kwargs,
    build_optimizer_llms,
    print_run_header,
    print_run_summary,
    save_population_report,
)

configure_logging(level=logging.WARNING, package_level=logging.DEBUG)

OUTPUT_DIR = ROOT / "artifacts" / "mmlu_pro"

CATEGORIES = {
    "physics": "Multiple-choice questions from the MMLU-Pro physics category, involving physical principles and problem-solving in areas such as mechanics, energy, forces, waves, electricity, thermodynamics, and related concepts. The answer is selected from options A to J.",

    "economics": "Multiple-choice questions from the MMLU-Pro economics category, involving economic principles and reasoning about markets, incentives, tradeoffs, microeconomics, macroeconomics, and related concepts. The answer is selected from options A to J.",

    "philosophy": "Multiple-choice questions from the MMLU-Pro philosophy category, involving philosophical concepts, arguments, ethics, logic, knowledge, reality, and related ideas. The answer is selected from options A to J.",

    "engineering": "Multiple-choice questions from the MMLU-Pro engineering category, involving engineering concepts, applied science, systems, mechanics, design principles, formula derivations, and multi-step problem solving. The answer is selected from options A to J.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS MMLU-Pro Experiment")
    add_common_experiment_args(
        parser,
        population_default=3,
        selection_examples_default=20,
        executor_max_tokens_default=4096,
    )
    add_common_llm_args(parser)
    return parser.parse_args()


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

    api_key = os.getenv("OPENROUTER_API_KEY", "local")
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_lm_kwargs = build_executor_lm_kwargs(args, api_key)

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
        executor_lm_kwargs=executor_lm_kwargs,
        benchmark=benchmark,
        scenarios=scenarios,
        task_description=task_desc,
        output_dir=OUTPUT_DIR,
        initial_population_size=args.initial_population_size,
        compilations_per_scenario=args.compilations_per_scenario,
        generation_limit=args.generation_limit,
        compilation_selection_examples=args.compilation_selection_examples,
        final_eval_examples=args.final_eval_examples,
        seed=args.seed,
        mutations_per_generation=args.mutations_per_generation,
        enable_prompt_optimization=args.enable_prompt_optimization,
        enable_scenario_grounding=args.enable_scenario_grounding,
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
