from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ReMAS.core.llm import LLMConfig


def add_common_experiment_args(
    parser: argparse.ArgumentParser,
    *,
    population_default: int,
    selection_examples_default: int,
    executor_max_tokens_default: int,
) -> None:
    parser.set_defaults(_executor_max_tokens_default=executor_max_tokens_default)

    parser.add_argument("--population-size", type=int, default=population_default, dest="initial_population_size")
    parser.add_argument("--mutations-per-generation", type=int, default=1)
    parser.add_argument("--generation-limit", type=int, default=10)
    parser.add_argument("--compilations-per-scenario", type=int, default=2)
    parser.add_argument("--compilation-selection-examples", type=int, default=selection_examples_default)
    parser.add_argument("--final-eval-examples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-prompt-optimization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-scenario-grounding", action=argparse.BooleanOptionalAction, default=True)


def add_common_llm_args(parser: argparse.ArgumentParser) -> None:
    executor_max_tokens_default = parser.get_default("_executor_max_tokens_default")

    parser.add_argument("--topology-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--topology-temperature", type=float, default=0.8)

    parser.add_argument("--compiler-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--compiler-temperature", type=float, default=0.8)

    parser.add_argument("--search-seed", type=int, default=None)
    parser.add_argument("--optimizer-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--optimizer-provider", type=json.loads, default={"order": ["alibaba", "deepseek"], "allow_fallbacks": True})
    parser.add_argument("--optimizer-reasoning", type=json.loads, default={"effort": "medium"})

    parser.add_argument("--executor-model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--executor-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--executor-temperature", type=float, default=1.0)
    parser.add_argument("--executor-max-tokens", type=int, default=executor_max_tokens_default)
    parser.add_argument("--executor-provider", type=json.loads, default={"order": ["alibaba", "deepseek"], "allow_fallbacks": True})
    parser.add_argument("--executor-reasoning", type=json.loads, default={"effort": "none"})


def build_optimizer_llms(args: argparse.Namespace, api_key: str) -> tuple[LLMConfig, LLMConfig]:
    topology_llm = LLMConfig(
        model=args.topology_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.topology_temperature,
        provider=args.optimizer_provider,
        reasoning=args.optimizer_reasoning,
        seed=args.search_seed,
    )
    compiler_llm = LLMConfig(
        model=args.compiler_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.compiler_temperature,
        provider=args.optimizer_provider,
        reasoning=args.optimizer_reasoning,
        seed=args.search_seed,
    )
    return topology_llm, compiler_llm


def build_executor_lm_kwargs(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    executor_lm_kwargs: dict[str, Any] = {
        "model": args.executor_model,
        "api_key": api_key,
        "base_url": args.executor_base_url,
        "temperature": args.executor_temperature,
        "cache": False,
    }
    executor_extra_body: dict[str, Any] = {}
    if args.executor_provider is not None:
        executor_extra_body["provider"] = args.executor_provider
    if args.executor_reasoning is not None:
        executor_extra_body["reasoning"] = args.executor_reasoning
    if executor_extra_body:
        executor_lm_kwargs["extra_body"] = executor_extra_body
    if args.executor_max_tokens is not None:
        executor_lm_kwargs["max_tokens"] = args.executor_max_tokens
    return executor_lm_kwargs


def print_run_header(
    title: str,
    args: argparse.Namespace,
    *,
    scenario_label: str,
    scenario_values: Any,
    extra_lines: list[tuple[str, Any]] | None = None,
) -> None:
    print("═" * 64)
    print(f"  {title}")
    print("═" * 64)
    print(f"  Topology model  : {args.topology_model} (temp={args.topology_temperature}, reasoning={args.optimizer_reasoning})")
    print(f"  Compiler model  : {args.compiler_model} (temp={args.compiler_temperature}, reasoning={args.optimizer_reasoning})")
    print(
        f"  Executor model  : {args.executor_model}"
        f" (temp={args.executor_temperature}, max_tokens={args.executor_max_tokens}, reasoning={args.executor_reasoning})"
    )
    for label, value in extra_lines or []:
        print(f"  {label:<16}: {value}")
    print(f"  {scenario_label:<16}: {scenario_values}")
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


def print_run_summary(result: Any, output_dir: Path, score_width: int) -> None:
    print("\n" + "═" * 64)
    print("  Run complete")
    print("═" * 64)
    print(f"  Generations reached : {result.generation_reached}")
    print(f"  Best fitness        : {result.best_member.fitness or 0.0:.4f}")
    print(f"  Best member id      : {result.best_member.id}")
    print(f"  Best topology       : {result.best_member.topology.topology}")
    print("\n  Per-scenario scores:")
    for sid, score in result.best_member.scores.items():
        print(f"    {sid:<{score_width}} {score.accuracy:.4f}")
    print(f"\n  Artifacts           : {output_dir}")


def save_population_report(
    optimizer: Any,
    output_dir: Path,
    args: argparse.Namespace,
    *,
    title: str,
    filename_prefix: str,
    scenario_label: str,
    scenario_values: Any,
    score_width: int,
) -> None:
    population = optimizer._population.members
    sorted_pop = sorted(
        [m for m in population if m.fitness is not None],
        key=lambda m: m.fitness or 0.0,
        reverse=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"{filename_prefix}_{timestamp}.txt"

    lines = [
        title,
        f"Timestamp     : {timestamp}",
        f"Seed          : {args.seed}",
        f"Population    : {args.initial_population_size}",
        f"Generations   : {args.generation_limit}",
        f"Children/gen  : {args.mutations_per_generation}",
        f"Compilations  : {args.compilations_per_scenario}",
        f"Selection ex. : {args.compilation_selection_examples}",
        f"Final eval ex.: {args.final_eval_examples}",
        f"{scenario_label:<14}: {scenario_values}",
        "",
        "─" * 60,
        "FINAL POPULATION (ranked by fitness)",
        "─" * 60,
    ]

    for rank, member in enumerate(sorted_pop, 1):
        lines.append(f"\n#{rank}  id={member.id}  fitness={member.fitness or 0.0:.4f}  gen={member.generation}")
        lines.append(f"    topology: {member.topology.topology}")
        for sid, result in member.scores.items():
            lines.append(f"    {sid:<{score_width}} accuracy={result.accuracy:.4f}  errors={result.n_errors}")

    results_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nResults saved to: {results_file}")
