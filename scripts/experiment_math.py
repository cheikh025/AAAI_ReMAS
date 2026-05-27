#!/usr/bin/env python3
"""ReMAS MATH Experiment: Evolutionary topology search over competition mathematics."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logging.getLogger("ReMAS").setLevel(logging.DEBUG)

from ReMAS.benchmark.math_benchmark import MATH
from ReMAS.benchmark.subject_math_benchmark import SubjectMATHBenchmark
from ReMAS.core.llm import LLMConfig
from ReMAS.core.logging_utils import configure_logging
from ReMAS.core.optimizer import RobustOptimizer

configure_logging(level=logging.WARNING, package_level=logging.DEBUG)

# ─── Paths ────────────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "artifacts" / "math"

# ─── Scenarios ────────────────────────────────────────────────────────────────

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

# ─── Helpers ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReMAS MATH Experiment")

    # Hyperparameters
    parser.add_argument("--population-size", type=int, default=10, dest="initial_population_size")
    parser.add_argument("--mutations-per-generation", type=int, default=1)
    parser.add_argument("--generation-limit", type=int, default=10)
    parser.add_argument("--compilations-per-scenario", type=int, default=2)
    parser.add_argument("--compilation-selection-examples", type=int, default=20)
    parser.add_argument("--final-eval-examples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-prompt-optimization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-scenario-grounding", action=argparse.BooleanOptionalAction, default=True)

    # Topology LLM
    parser.add_argument("--topology-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--topology-temperature", type=float, default=0.8)

    # Compiler LLM
    parser.add_argument("--compiler-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--compiler-temperature", type=float, default=0.8)

    # Optimizer
    parser.add_argument("--search-seed", type=int, default=None)
    parser.add_argument("--optimizer-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--optimizer-provider", type=json.loads, default={"order": ["alibaba", "deepseek"], "allow_fallbacks": True})
    parser.add_argument("--optimizer-reasoning", type=json.loads, default={"effort": "medium"})

    # Executor LLM
    parser.add_argument("--executor-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--executor-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--executor-temperature", type=float, default=1.0)
    parser.add_argument("--executor-max-tokens", type=int, default=16384)
    parser.add_argument("--executor-provider", type=json.loads, default={"order": ["alibaba", "deepseek"], "allow_fallbacks": True})
    parser.add_argument("--executor-reasoning", type=json.loads, default={"effort": "none"})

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


def save_results(optimizer: RobustOptimizer, output_dir: Path, args: argparse.Namespace) -> None:
    population = optimizer._population.members
    sorted_pop = sorted(
        [m for m in population if m.fitness is not None],
        key=lambda m: m.fitness or 0.0,
        reverse=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"math_experiment_{timestamp}.txt"

    lines = [
        "ReMAS — MATH Experiment Results",
        f"Timestamp     : {timestamp}",
        f"Seed          : {args.seed}",
        f"Population    : {args.initial_population_size}",
        f"Generations   : {args.generation_limit}",
        f"Children/gen  : {args.mutations_per_generation}",
        f"Compilations  : {args.compilations_per_scenario}",
        f"Selection ex. : {args.compilation_selection_examples}",
        f"Final eval ex.: {args.final_eval_examples}",
        f"Subjects      : {[s for s, _ in SUBJECTS]}",
        "",
        "─" * 60,
        "FINAL POPULATION (ranked by fitness)",
        "─" * 60,
    ]

    for rank, member in enumerate(sorted_pop, 1):
        lines.append(f"\n#{rank}  id={member.id}  fitness={member.fitness or 0.0:.4f}  gen={member.generation}")
        lines.append(f"    topology: {member.topology.topology}")
        for sid, result in member.scores.items():
            lines.append(f"    {sid:<30} accuracy={result.accuracy:.4f}  errors={result.n_errors}")

    results_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nResults saved to: {results_file}")


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    args = parse_args()
    api_key = os.getenv("OPENROUTER_API_KEY", "local")
    is_local = api_key == "local"

    if not is_local and not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY is not set. "
              "For local LLMs, set OPENROUTER_API_KEY=local and configure *_BASE_URL above.")
        sys.exit(1)

    topology_llm = LLMConfig(
        model=args.topology_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.topology_temperature,
        provider=args.optimizer_provider,
        reasoning=args.optimizer_reasoning,
        ssl_verify=not is_local,
        seed=args.search_seed,
    )
    compiler_llm = LLMConfig(
        model=args.compiler_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.compiler_temperature,
        provider=args.optimizer_provider,
        reasoning=args.optimizer_reasoning,
        ssl_verify=not is_local,
        seed=args.search_seed,
    )
    executor_lm_kwargs: dict = {
        "model": args.executor_model,
        "api_key": api_key,
        "base_url": args.executor_base_url,
        "temperature": args.executor_temperature,
        "cache": False,
    }
    executor_extra_body: dict = {}
    if args.executor_provider is not None:
        executor_extra_body["provider"] = args.executor_provider
    if args.executor_reasoning is not None:
        executor_extra_body["reasoning"] = args.executor_reasoning
    if executor_extra_body:
        executor_lm_kwargs["extra_body"] = executor_extra_body
    if args.executor_max_tokens is not None:
        executor_lm_kwargs["max_tokens"] = args.executor_max_tokens

    scenarios = build_scenarios()

    print("═" * 64)
    print("  ReMAS — MATH Experiment")
    print("═" * 64)
    print(f"  Topology model  : {args.topology_model} (temp={args.topology_temperature}, reasoning={args.optimizer_reasoning})")
    print(f"  Compiler model  : {args.compiler_model} (temp={args.compiler_temperature}, reasoning={args.optimizer_reasoning})")
    print(
        f"  Executor model  : {args.executor_model}"
        f" (temp={args.executor_temperature}, max_tokens={args.executor_max_tokens}, reasoning={args.executor_reasoning})"
    )
    print(f"  Subjects        : {[s for s, _ in SUBJECTS]}")
    print(
        f"  Population      : {args.initial_population_size}"
        f"  |  Generations: {args.generation_limit}"
        f"  |  Children/gen: {args.mutations_per_generation}"
    )
    print(
        f"  Compilations/scenario={args.compilations_per_scenario}"
        f"  |  Selection examples={args.compilation_selection_examples}"
        f"  |  Final eval examples={args.final_eval_examples}"
        f"  |  seed={args.seed}"
    )
    print(f"  Prompt optimization : {'on' if args.enable_prompt_optimization else 'off'}")
    print("═" * 64)

    benchmark = MATH()

    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_lm_kwargs=executor_lm_kwargs,
        benchmark=benchmark,
        scenarios=scenarios,
        task_description=(
            "Solve competition mathematics problems across multiple subjects "
            "(algebra, geometry, number theory, counting and probability). "
            "Produce a complete step-by-step solution with the final answer in \\boxed{}."
        ),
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

    print("\n" + "═" * 64)
    print("  Run complete")
    print("═" * 64)
    print(f"  Generations reached : {result.generation_reached}")
    print(f"  Best fitness        : {result.best_member.fitness or 0.0:.4f}")
    print(f"  Best member id      : {result.best_member.id}")
    print(f"  Best topology       : {result.best_member.topology.topology}")
    print("\n  Per-scenario scores:")
    for sid, score in result.best_member.scores.items():
        print(f"    {sid:<30} {score.accuracy:.4f}")

    print(f"\n  Artifacts           : {OUTPUT_DIR}")
    save_results(optimizer, OUTPUT_DIR, args)


if __name__ == "__main__":
    asyncio.run(main())
