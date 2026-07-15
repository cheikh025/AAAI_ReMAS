#!/usr/bin/env python3
"""ReMAS Mind2Web Experiment: Evolutionary topology search over offline web-agent tasks.

Offline, text-only Mind2Web (osunlp/Mind2Web train split). Each scenario is one
top-level domain; each example is a whole task evaluated as a teacher-forced episode
(per-step element + operation prediction from a candidate list). Fitness is the strict
Task Success Rate (all steps correct); element accuracy, operation F1, and step
success rate are reported alongside. See ReMAS/benchmark/mind2web_benchmark.py.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.mind2web_benchmark import DomainMind2WebBenchmark, Mind2Web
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

OUTPUT_DIR = ROOT / "artifacts" / "mind2web"

# Top-level Mind2Web domains used as scenarios. Each is one evolutionary search target.
DOMAINS = {
    "Travel": "Web tasks on travel and transportation sites (flights, hotels, trains, car rental, restaurant reservations, ride-hailing).",
    "Shopping": "Web tasks on e-commerce and retail sites (searching products, filtering, adding to cart, managing orders).",
    "Entertainment": "Web tasks on entertainment sites (movies, music, events, streaming, ticket booking, sports).",
    "Service": "Web tasks on service and utility sites (account management, support, government, finance, scheduling).",
    "Information": "Web tasks on information and education sites (search, browsing references, looking up listings and details).",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS Mind2Web Experiment")
    add_common_experiment_args(parser)
    add_common_llm_args(parser)
    parser.add_argument(
        "--n-candidates",
        type=int,
        default=20,
        help="Candidate elements per step (gold + distractors) in the multi-choice list.",
    )
    args = parser.parse_args()
    resolve_llm_args(args)
    return args


def build_scenarios(n_candidates: int) -> list[dict]:
    description_suffix = (
        " INPUT: `task` is the natural-language objective; `steps` is a JSON list of"
        " action steps, each with `step` (index), `previous_actions` (the gold actions"
        " already taken), and `candidates` (a lettered list of candidate HTML elements)."
        " For EVERY step, choose the single correct element and predict its operation."
        " OUTPUT: `actions` must be a JSON array with one object per step, aligned by"
        ' index, each like {"step": <int>, "element": "<letter>", "operation":'
        ' "CLICK|TYPE|SELECT", "value": "<text for TYPE/SELECT, empty for CLICK>"}.'
    )
    return [
        {
            "id": domain.lower().replace(" ", "_"),
            "description": description + description_suffix,
            "input_fields": "task, steps",
            "output_fields": "actions",
            "benchmark": DomainMind2WebBenchmark(domain=domain, n_candidates=n_candidates),
        }
        for domain, description in DOMAINS.items()
    ]


async def main() -> None:
    args = parse_args()
    from ReMAS.core.optimizer import RobustOptimizer

    api_key = get_api_key(args)
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)

    benchmark = Mind2Web(n_candidates=args.n_candidates)
    scenarios = build_scenarios(args.n_candidates)

    print_run_header(
        "ReMAS — Mind2Web Experiment",
        args,
        scenario_label="Domains",
        scenario_values=list(DOMAINS.keys()),
    )

    task_desc = (
        "A family of web-agent scenarios spanning real-world websites across domains "
        "such as travel, shopping, entertainment, and services. Each scenario is one "
        "domain; the shared task is to complete a multi-step web task by, at each step, "
        "selecting the correct page element from a candidate list and predicting the "
        "operation (CLICK, TYPE, or SELECT) and any typed/selected value. The full "
        "action sequence is evaluated offline against the human demonstration."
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
        title="ReMAS — Mind2Web Experiment Results",
        filename_prefix="mind2web_experiment",
        scenario_label="Domains",
        scenario_values=list(DOMAINS.keys()),
        score_width=30,
    )


if __name__ == "__main__":
    asyncio.run(main())
