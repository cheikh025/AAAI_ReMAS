from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from ReMAS.core.llm import LLMConfig


# ── Backend presets ────────────────────────────────────────────────────────────
# Each entry fully describes the LLM routing for optimizer (topology + compiler)
# and executor stacks. Individual CLI flags (--topology-model, etc.) can still
# override specific values after resolve_llm_args() is called.

BACKENDS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "topology_model": "deepseek/deepseek-v4-flash",
        "compiler_model": "deepseek/deepseek-v4-flash",
        "executor_model": "deepseek/deepseek-v4-flash",
        # OpenRouter provider routing + reasoning
        "optimizer_provider": {"order": ["alibaba", "deepseek"], "allow_fallbacks": True},
        "optimizer_reasoning": {"effort": "high"},
        "optimizer_reasoning_effort": None,
        "optimizer_thinking": None,
        "executor_provider": {"order": ["alibaba", "deepseek"], "allow_fallbacks": True},
        "executor_reasoning": {"effort": "none"},
        "executor_reasoning_effort": None,
        "executor_thinking": None,
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "local": {
        "base_url": "https://ai4news.rnd.huawei.com/model/v1",
        "topology_model": "deepseek-ai/DeepSeek-V4-Flash",
        "compiler_model": "deepseek-ai/DeepSeek-V4-Flash",
        "executor_model": "deepseek-ai/DeepSeek-V4-Flash",
        # local endpoint: no OpenRouter fields; use reasoning_effort + thinking
        "optimizer_provider": None,
        "optimizer_reasoning": None,
        "optimizer_reasoning_effort": "high",
        "optimizer_thinking": True,
        "executor_provider": None,
        "executor_reasoning": None,
        "executor_reasoning_effort": None,
        "executor_thinking": False,
        "verify_ssl": False,
        "api_key_env": "LOCAL_API_KEY",
    },
}


def _reasoning_label(b: dict[str, Any], role: str) -> str:
    r = b[f"{role}_reasoning"]
    if r is not None:
        return str(r)
    effort = b.get(f"{role}_reasoning_effort")
    thinking = b.get(f"{role}_thinking")
    if effort is not None or thinking is not None:
        parts = []
        if effort is not None:
            parts.append(f"effort={effort}")
        if thinking is not None:
            parts.append(f"thinking={thinking}")
        return "{" + ", ".join(parts) + "}"
    return "none"


# ── Argument helpers ───────────────────────────────────────────────────────────

def add_common_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--population-size",
        type=int,
        default=5,
        help="Number of evaluated members to retain in the population.",
    )
    parser.add_argument("--mutations-per-generation", type=int, default=1)
    parser.add_argument("--generation-limit", type=int, default=10)
    parser.add_argument("--compilations-per-scenario", type=int, default=2)
    parser.add_argument("--max-topology-nodes", type=int, default=5)
    parser.add_argument("--final-eval-examples", type=int, default=20)
    parser.add_argument(
        "--screening-examples",
        type=int,
        default=6,
        help=(
            "Initial baseline-derived race size (default 6: four baseline "
            "failures plus two successes, with backfill). Ambiguous candidates "
            "receive four confirmation examples before full evaluation. "
            "0 disables; auto-disabled when the eval set has fewer than twice "
            "the initial race size."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--token-budget",
        type=float,
        default=4000.0,
        help="Soft per-query token budget used in fitness penalty.",
    )
    parser.add_argument(
        "--token-penalty-lambda",
        type=float,
        default=0.25,
        help="Penalty weight for normalized token-budget violations.",
    )
    parser.add_argument("--enable-prompt-optimization", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-scenario-grounding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--api-concurrency",
        type=int,
        default=32,
        help="Max simultaneous LLM HTTP calls across the whole run (gen + exec stacks).",
    )


def add_common_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-backend",
        choices=list(BACKENDS),
        default="openrouter",
        help=(
            "LLM backend preset: 'openrouter' or 'local' (local endpoint). "
            "Sets model names, base URL, provider routing, and reasoning config. "
            "Individual flags below override specific values within the chosen preset."
        ),
    )
    parser.add_argument("--topology-model", default=None, help="Override topology model (default: backend preset).")
    parser.add_argument("--topology-temperature", type=float, default=0.8)
    parser.add_argument("--compiler-model", default=None, help="Override compiler model (default: backend preset).")
    parser.add_argument("--compiler-temperature", type=float, default=0.8)
    parser.add_argument("--search-seed", type=int, default=None)
    parser.add_argument("--optimizer-base-url", default=None, help="Override optimizer base URL (default: backend preset).")
    parser.add_argument("--executor-model", default=None, help="Override executor model (default: backend preset).")
    parser.add_argument("--executor-base-url", default=None, help="Override executor base URL (default: backend preset).")
    parser.add_argument("--executor-temperature", type=float, default=1.0)
    parser.add_argument("--executor-max-tokens", type=int, default=16384)


def resolve_llm_args(args: argparse.Namespace) -> None:
    """Fill None LLM args from the selected backend preset.

    Call right after parse_args() so that print_run_header and build_* always
    see concrete resolved values.
    """
    b = BACKENDS[args.llm_backend]
    if args.topology_model is None:
        args.topology_model = b["topology_model"]
    if args.compiler_model is None:
        args.compiler_model = b["compiler_model"]
    if args.executor_model is None:
        args.executor_model = b["executor_model"]
    if args.optimizer_base_url is None:
        args.optimizer_base_url = b["base_url"]
    if args.executor_base_url is None:
        args.executor_base_url = b["base_url"]


def get_api_key(args: argparse.Namespace) -> str:
    """Return the API key for the selected backend, falling back to OPENROUTER_API_KEY."""
    env_var = BACKENDS[args.llm_backend]["api_key_env"]
    return os.getenv(env_var, os.getenv("OPENROUTER_API_KEY", "local"))


# ── LLM config builders ────────────────────────────────────────────────────────

def build_optimizer_llms(args: argparse.Namespace, api_key: str) -> tuple[LLMConfig, LLMConfig]:
    b = BACKENDS[args.llm_backend]
    topology_llm = LLMConfig(
        model=args.topology_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.topology_temperature,
        provider=b["optimizer_provider"],
        reasoning=b["optimizer_reasoning"],
        reasoning_effort=b["optimizer_reasoning_effort"],
        thinking=b["optimizer_thinking"],
        verify_ssl=b.get("verify_ssl", True),
        seed=args.search_seed,
    )
    compiler_llm = LLMConfig(
        model=args.compiler_model,
        api_key=api_key,
        base_url=args.optimizer_base_url,
        temperature=args.compiler_temperature,
        provider=b["optimizer_provider"],
        reasoning=b["optimizer_reasoning"],
        reasoning_effort=b["optimizer_reasoning_effort"],
        thinking=b["optimizer_thinking"],
        verify_ssl=b.get("verify_ssl", True),
        seed=args.search_seed,
    )
    return topology_llm, compiler_llm


def build_executor_llm_config(args: argparse.Namespace, api_key: str) -> LLMConfig:
    b = BACKENDS[args.llm_backend]
    return LLMConfig(
        model=args.executor_model,
        api_key=api_key,
        base_url=args.executor_base_url,
        temperature=args.executor_temperature,
        max_tokens=args.executor_max_tokens,
        provider=b["executor_provider"],
        reasoning=b["executor_reasoning"],
        reasoning_effort=b["executor_reasoning_effort"],
        thinking=b["executor_thinking"],
        verify_ssl=b.get("verify_ssl", True),
    )


# ── Display helpers ────────────────────────────────────────────────────────────

def print_run_header(
    title: str,
    args: argparse.Namespace,
    *,
    scenario_label: str,
    scenario_values: Any,
    extra_lines: list[tuple[str, Any]] | None = None,
    optimizer_reasoning_label: str | None = None,
    executor_reasoning_label: str | None = None,
) -> None:
    b = BACKENDS[args.llm_backend]
    opt_r = optimizer_reasoning_label or _reasoning_label(b, "optimizer")
    exe_r = executor_reasoning_label or _reasoning_label(b, "executor")
    print("═" * 64)
    print(f"  {title}")
    print("═" * 64)
    print(f"  Backend         : {args.llm_backend}")
    print(f"  Topology model  : {args.topology_model} (temp={args.topology_temperature}, reasoning={opt_r})")
    print(f"  Compiler model  : {args.compiler_model} (temp={args.compiler_temperature}, reasoning={opt_r})")
    print(
        f"  Executor model  : {args.executor_model}"
        f" (temp={args.executor_temperature}, max_tokens={args.executor_max_tokens}, reasoning={exe_r})"
    )
    for label, value in extra_lines or []:
        print(f"  {label:<16}: {value}")
    print(f"  {scenario_label:<16}: {scenario_values}")
    print(
        f"  Population      : {args.population_size}"
        f"  |  Generations: {args.generation_limit}"
        f"  |  Children/gen: {args.mutations_per_generation}"
    )
    print(
        f"  Compilations/scenario={args.compilations_per_scenario}"
        f"  |  Eval examples={args.final_eval_examples}"
        f"  |  Screening examples={args.screening_examples}"
        f"  |  seed={args.seed}"
    )
    print(
        f"  Token budget   : {args.token_budget:g}"
        f"  |  penalty lambda={args.token_penalty_lambda:g}"
    )
    print(f"  Prompt optimization : {'on' if args.enable_prompt_optimization else 'off'}")
    print("═" * 64)


def print_run_summary(result: Any, output_dir: Path, score_width: int) -> None:
    print("\n" + "═" * 64)
    print("  Run complete")
    print("═" * 64)
    print(f"  Generations reached : {result.generation_reached}")
    print(f"  Best fitness        : {result.best_member.fitness or 0.0:.4f}")
    print(f"  Best raw accuracy   : {result.best_member.raw_accuracy or 0.0:.4f}")
    print(f"  Best avg tokens     : {result.best_member.avg_tokens:.1f}")
    print(f"  Best member id      : {result.best_member.id}")
    print(f"  Best topology       : {result.best_member.topology.topology}")
    print("\n  Per-scenario scores:")
    for sid, score in result.best_member.scores.items():
        main_rate = score.metrics.get("main_problem_resolve_rate")
        suffix = (
            f"  main_problem_resolve_rate={float(main_rate):.4f}"
            if main_rate is not None
            else ""
        )
        print(f"    {sid:<{score_width}} {score.accuracy:.4f}{suffix}")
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
        f"Backend       : {args.llm_backend}",
        f"Seed          : {args.seed}",
        f"Population    : {args.population_size}",
        f"Generations   : {args.generation_limit}",
        f"Children/gen  : {args.mutations_per_generation}",
        f"Compilations  : {args.compilations_per_scenario}",
        f"Eval examples : {args.final_eval_examples}",
        f"Token budget  : {args.token_budget:g}",
        f"Token penalty : {args.token_penalty_lambda:g}",
        f"{scenario_label:<14}: {scenario_values}",
        "",
        "─" * 60,
        "FINAL POPULATION (ranked by fitness)",
        "─" * 60,
    ]

    for rank, member in enumerate(sorted_pop, 1):
        lines.append(
            f"\n#{rank}  id={member.id}  fitness={member.fitness or 0.0:.4f}"
            f"  raw_accuracy={member.raw_accuracy or 0.0:.4f}"
            f"  avg_tokens={member.avg_tokens:.1f}"
            f"  token_penalty={member.token_penalty:.4f}"
            f"  gen={member.generation}"
        )
        lines.append(f"    topology: {member.topology.topology}")
        for sid, result in member.scores.items():
            main_rate = result.metrics.get("main_problem_resolve_rate")
            main_suffix = (
                f"  main_problem_resolve_rate={float(main_rate):.4f}"
                if main_rate is not None
                else ""
            )
            lines.append(
                f"    {sid:<{score_width}} accuracy={result.accuracy:.4f}"
                f"{main_suffix}  errors={result.n_errors}"
            )

    results_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nResults saved to: {results_file}")
