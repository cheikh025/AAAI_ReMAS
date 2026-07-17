"""Evaluates the best member (by training fitness) on held-out queries."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.core.llm import LLMConfig
from ReMAS.core.logging_utils import configure_logging
from ReMAS.experiments.common import (
    add_common_llm_args,
    build_executor_llm_config,
    get_api_key,
    resolve_llm_args,
)
configure_logging(level=logging.WARNING, package_level=logging.DEBUG)

# Maps scenario IDs (used in artifacts) back to the original FullStackBench category names.
_FULLSTACK_ID_TO_CATEGORY: dict[str, str] = {
    "advanced_programming":        "Advanced Programming",
    "scientific_computing":        "Scientific Computing",
    "data_analysis":               "Data Analysis",
    "desktop_and_web_development": "Desktop and Web Development",
}

# Maps scenario IDs back to the original MATH dataset type names (title-case).
_MATH_ID_TO_SUBJECT: dict[str, str] = {
    "number_theory":            "Number Theory",
    "precalculus":              "Precalculus",
    "counting_and_probability": "Counting & Probability",
}


# ─── Argument parsing ─────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the best evolved workflow on held-out queries")

    parser.add_argument(
        "--experiment",
        default="mmlu_pro",
        choices=["mmlu_pro", "math", "fullstack", "mind2web", "scicode"],
    )
    parser.add_argument("--num-eval-queries", type=int, default=100)
    parser.add_argument("--num-eval-rounds", type=int, default=1)
    parser.add_argument("--max-concurrent", type=int, default=50)
    parser.add_argument(
        "--api-concurrency",
        type=int,
        default=None,
        help="If set, gate all evaluation LLM calls through one shared semaphore of this size.",
    )
    parser.add_argument("--seed", type=int, default=99)

    add_common_llm_args(parser)

    # Fullstack-only sandbox settings
    parser.add_argument("--sandbox-endpoint", default=os.getenv("SANDBOX_FUSION_ENDPOINT", "http://localhost:8080"))
    parser.add_argument("--sandbox-compile-timeout", type=int, default=int(os.getenv("SANDBOX_COMPILE_TIMEOUT", "120")))
    parser.add_argument("--sandbox-run-timeout", type=int, default=int(os.getenv("SANDBOX_RUN_TIMEOUT", "120")))

    # SciCode-only direct evaluator settings
    parser.add_argument("--scicode-data-dir", default=os.path.expanduser("~/.ReMAS/data/scicode"))
    parser.add_argument("--scicode-h5py-file", default=None)
    parser.add_argument("--scicode-evaluation-timeout", type=int, default=1800)
    parser.add_argument("--scicode-split-seed", type=int, default=42)

    # Mind2Web uses one mandatory ranked/pruned pipeline. Top-K is restored from
    # the search artifact so held-out evaluation cannot silently change it.
    parser.add_argument("--mind2web-data-dir", default=None)

    args = parser.parse_args()
    resolve_llm_args(args)
    return args


# ─── Experiment registry ──────────────────────────────────────────────────────

# Maps scenario IDs (used in artifacts) back to the original Mind2Web top-level domains.
_MIND2WEB_ID_TO_DOMAIN: dict[str, str] = {
    "travel": "Travel",
    "shopping": "Shopping",
    "entertainment": "Entertainment",
    "service": "Service",
    "information": "Information",
}


def _make_benchmark(experiment: str, scenario_id: str, args: argparse.Namespace):
    if experiment == "mmlu_pro":
        from ReMAS.benchmark.category_mmlu_pro_benchmark import CategoryMMLUProBenchmark
        return CategoryMMLUProBenchmark(category=scenario_id)
    if experiment == "mind2web":
        from ReMAS.benchmark.mind2web_benchmark import DomainMind2WebBenchmark
        domain = _MIND2WEB_ID_TO_DOMAIN.get(scenario_id, scenario_id)
        return DomainMind2WebBenchmark(
            domain=domain,
            path=args.mind2web_data_dir,
            top_k=args.mind2web_top_k,
        )
    if experiment == "scicode":
        from ReMAS.benchmark.scicode_benchmark import SciCodeBenchmark
        return SciCodeBenchmark(
            field=scenario_id,
            path=args.scicode_data_dir,
            h5py_file=args.scicode_h5py_file,
            split_seed=args.scicode_split_seed,
            search_problems=3,
            evaluation_problems=10,
            evaluation_timeout=args.scicode_evaluation_timeout,
        )
    if experiment == "math":
        from ReMAS.benchmark.subject_math_benchmark import SubjectMATHBenchmark
        subject = _MATH_ID_TO_SUBJECT.get(scenario_id, scenario_id)
        return SubjectMATHBenchmark(subject=subject, level="Level 5")
    if experiment == "fullstack":
        from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
        category = _FULLSTACK_ID_TO_CATEGORY.get(scenario_id, scenario_id)
        return SubjectFullStackBench(
            category=category,
            sandbox_endpoint=args.sandbox_endpoint,
            compile_timeout=args.sandbox_compile_timeout,
            run_timeout=args.sandbox_run_timeout,
        )
    raise ValueError(f"Unknown experiment: {experiment!r}.")


def _make_training_benchmark(experiment: str, scenario_id: str, args: argparse.Namespace):
    if experiment == "fullstack":
        from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
        category = _FULLSTACK_ID_TO_CATEGORY.get(scenario_id, scenario_id)
        return SubjectFullStackBench(
            category=category,
            sandbox_endpoint=args.sandbox_endpoint,
            compile_timeout=args.sandbox_compile_timeout,
            run_timeout=args.sandbox_run_timeout,
            n_hard=10,
            n_medium=10,
            build_seed=42,
        )
    return _make_benchmark(experiment, scenario_id, args)


# ─── Artifact helpers ─────────────────────────────────────────────────────────

def load_artifact_root(experiment: str) -> Path:
    root = ROOT / "artifacts" / experiment
    if not root.exists():
        print(f"ERROR: Artifact directory not found: {root}")
        sys.exit(1)
    return root


def load_results_data(artifact_root: Path) -> dict:
    final_path = artifact_root / "final_results.json"
    if final_path.exists():
        print("Loading from: final_results.json")
        with open(final_path, encoding="utf-8") as f:
            return json.load(f)

    gen_files = sorted(
        (artifact_root / "generations").glob("g*.json"),
        key=lambda p: int(p.stem[1:]),
    )
    if not gen_files:
        print(f"ERROR: No final_results.json and no generation snapshots in {artifact_root}")
        sys.exit(1)

    latest = gen_files[-1]
    print(f"final_results.json not found — using latest generation: {latest.name}")
    with open(latest, encoding="utf-8") as f:
        return json.load(f)


def load_config(artifact_root: Path) -> dict:
    path = artifact_root / "config.json"
    if not path.exists():
        print(f"ERROR: config.json not found in {artifact_root}")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_mind2web_config(args: argparse.Namespace, config: dict) -> None:
    """Restore and validate the mandatory ranked/pruned Mind2Web configuration."""
    benchmark_config = config.get("benchmark_config") or {}
    if (
        benchmark_config.get("candidate_source") != "official_saved_deberta_ranks"
        or benchmark_config.get("context") != "official_pruned_cleaned_html"
    ):
        raise ValueError(
            "This Mind2Web artifact predates the mandatory ranked/pruned benchmark. "
            "Run scripts/experiment_mind2web.py again before held-out evaluation."
        )
    if args.mind2web_data_dir is None:
        args.mind2web_data_dir = benchmark_config.get(
            "data_dir", os.path.expanduser("~/.ReMAS/data/mind2web")
        )
    args.mind2web_top_k = int(benchmark_config.get("top_k", 20))


def find_best_member(results_data: dict) -> dict:
    members = [m for m in results_data.get("members", []) if m.get("fitness") is not None]
    if not members:
        print("ERROR: No evaluated members in the results data.")
        sys.exit(1)

    def avg_tokens(member: dict) -> float:
        value = member.get("avg_tokens")
        return float(value) if value is not None else float("inf")

    best = max(members, key=lambda m: (m["fitness"], -avg_tokens(m)))
    print(
        f"Best member : {best['id']}  "
        f"(training fitness={best['fitness']:.4f}  "
        f"avg_tokens={avg_tokens(best):.1f}  "
        f"gen={best['generation']})"
    )
    return best


# ─── Workflow loading ─────────────────────────────────────────────────────────

def load_workflow_code(artifact_root: Path, member_id: str, scenario_id: str) -> str:
    scenario_dir   = artifact_root / "members" / member_id / scenario_id
    candidate_name = "c0"

    selection_file = scenario_dir / "selection.json"
    if selection_file.exists():
        with open(selection_file, encoding="utf-8") as f:
            candidate_name = json.load(f).get("selected_candidate", "c0")

    workflow_path = scenario_dir / "candidates" / candidate_name / "workflow.py"
    if not workflow_path.exists():
        raise FileNotFoundError(f"Workflow code not found: {workflow_path}")

    return workflow_path.read_text(encoding="utf-8")


# ─── Training-ID reproduction ─────────────────────────────────────────────────

def reproduce_training_ids(config: dict, experiment: str, args: argparse.Namespace) -> dict[str, set]:
    seed         = config.get("seed", 42)
    scenario_ids: list[str] = config.get("scenarios", [])
    n_eval       = config.get("final_eval_examples", 20)

    rng = random.Random(seed)
    training_ids: dict[str, set] = {}

    for sid in scenario_ids:
        bench   = _make_training_benchmark(experiment, sid, args)
        search_mode = "dev" if experiment == "scicode" else "test"
        pool    = bench.get_data_by_mode(mode=search_mode)
        eval_ex = rng.sample(pool, min(n_eval, len(pool)))
        ids     = {bench.get_id(ex) for ex in eval_ex}
        training_ids[sid] = ids
        print(f"  Reproduced {len(ids)} training IDs for '{sid}'")

    return training_ids


def load_saved_training_ids(artifact_root: Path, scenario_ids: list[str]) -> dict[str, set] | None:
    """Read the exact search task IDs persisted by the optimizer.

    This is more robust than replaying random sampling against a dataset whose order
    or preprocessing may change between search and held-out evaluation.
    """
    path = artifact_root / "eval_data.jsonl"
    if not path.is_file():
        return None
    ids: dict[str, set] = {scenario_id: set() for scenario_id in scenario_ids}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            scenario_id = str(record.get("scenario_id", ""))
            if scenario_id in ids and record.get("id") is not None:
                ids[scenario_id].add(record["id"])
    return ids


# ─── Held-out sampling ────────────────────────────────────────────────────────

def sample_heldout(benchmark, training_ids: set, n: int, rng: random.Random,
                   stratified: bool = False) -> list[dict]:
    pool     = benchmark.get_data_by_mode(mode="test")
    held_out = [ex for ex in pool if benchmark.get_id(ex) not in training_ids]

    if stratified:
        hard   = [ex for ex in held_out if ex.get("labels", {}).get("difficulty") == "hard"]
        medium = [ex for ex in held_out if ex.get("labels", {}).get("difficulty") == "medium"]
        easy   = [ex for ex in held_out if ex.get("labels", {}).get("difficulty") == "easy"]
        target_hard = n // 2
        got_hard    = rng.sample(hard,   min(target_hard, len(hard)))
        remaining   = n - len(got_hard)
        got_medium  = rng.sample(medium, min(remaining,   len(medium)))
        remaining  -= len(got_medium)
        got_easy    = rng.sample(easy,   min(remaining,   len(easy)))
        return got_hard + got_medium + got_easy

    if len(held_out) < n:
        print(f"  [warn] Only {len(held_out)} held-out examples available (requested {n}).")
        n = len(held_out)

    return rng.sample(held_out, n)


# ─── Evaluation ───────────────────────────────────────────────────────────────

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = _mean(values)
    return (sum((v - avg) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def _format_count(value: float | int) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _scicode_main_summary(
    results: dict[str, dict],
) -> tuple[float, float, float]:
    passed = sum(
        float(info.get("metrics", {}).get("passed_main_problems", 0.0))
        for info in results.values()
    )
    total = sum(
        float(info.get("metrics", {}).get("total_main_problems", 0.0))
        for info in results.values()
    )
    return passed, total, passed / total if total else 0.0


def _drop_execution_trace(record: dict) -> dict:
    """Keep held-out eval JSON compact; refinement traces are saved elsewhere."""
    return {key: value for key, value in record.items() if key != "trace"}


async def evaluate_scenario(
    workflow_code: str,
    queries: list[dict],
    benchmark,
    scenario_id: str,
    executor_llm: LLMConfig,
    eval_rounds: int,
    api_sem: asyncio.Semaphore | None = None,
    token_unit: str = "query",
) -> dict:
    from ReMAS.evaluate.runner import WorkflowRunner

    if eval_rounds < 1:
        raise ValueError("eval_rounds must be at least 1.")

    runner = WorkflowRunner(
        executor_config=executor_llm,
        api_sem=api_sem,
    )
    rounds: list[dict] = []
    for r in range(1, eval_rounds + 1):
        runner._executor_config.seed = r - 1
        result, examples = await runner.evaluate_detailed(workflow_code, queries, benchmark, scenario_id)
        examples = [
            {"round": r, "query_index": idx, **_drop_execution_trace(record)}
            for idx, record in enumerate(examples)
        ]
        n_scored_units = (
            result.n_scored_units
            if result.n_scored_units is not None
            else result.n_examples
        )
        n_token_units = (
            result.n_token_units
            if result.n_token_units is not None
            else n_scored_units
        )
        n_success = result.accuracy * n_scored_units
        rounds.append(
            {
                "round":      r,
                "score":      result.accuracy,
                "n_queries":  result.n_examples,
                "n_scored_units": n_scored_units,
                "n_token_units": n_token_units,
                "n_success":  n_success,
                "n_errors":   result.n_errors,
                "avg_tokens": result.avg_tokens.total,
                "metrics":    result.metrics,
                "examples":   examples,
            }
        )

        prefix = f"  Round {r}/{eval_rounds}" if eval_rounds > 1 else "  Score"
        print(
            f"{prefix}: {result.accuracy:.4f}  "
            f"errors={result.n_errors}/{result.n_examples}  "
            f"scored_units={n_scored_units}  "
            f"token_units={n_token_units}  "
            f"avg_tokens/{token_unit}={result.avg_tokens.total:.1f}"
        )
        main_rate = result.metrics.get("main_problem_resolve_rate")
        if main_rate is not None:
            print(
                "    Main Problem Resolve Rate: "
                f"{float(main_rate):.4f}  "
                f"({_format_count(result.metrics.get('passed_main_problems', 0))}/"
                f"{_format_count(result.metrics.get('total_main_problems', 0))})"
            )

    scores         = [float(r["score"])      for r in rounds]
    token_avgs     = [float(r["avg_tokens"]) for r in rounds]
    success_counts = [float(r["n_success"])  for r in rounds]
    score_mean     = _mean(scores)
    score_std      = _std(scores)
    score_stderr   = score_std / (len(scores) ** 0.5) if scores else 0.0
    metric_keys = sorted(
        {
            key
            for round_info in rounds
            for key, value in round_info.get("metrics", {}).items()
            if isinstance(value, (int, float))
        }
    )
    metrics = {
        key: _mean([
            float(round_info.get("metrics", {}).get(key, 0.0))
            for round_info in rounds
        ])
        for key in metric_keys
    }

    if eval_rounds > 1:
        print(
            f"  Mean: {score_mean:.4f}  "
            f"std={score_std:.4f}  "
            f"stderr={score_stderr:.4f}  "
            f"avg_tokens/{token_unit}={_mean(token_avgs):.1f}"
        )

    return {
        "score":        score_mean,
        "score_std":    score_std,
        "score_stderr": score_stderr,
        "n_rounds":     eval_rounds,
        "n_queries":    len(queries),
        "n_scored_units": rounds[0]["n_scored_units"] if rounds else 0,
        "n_token_units": rounds[0]["n_token_units"] if rounds else 0,
        "n_success":    _mean(success_counts),
        "avg_tokens":   _mean(token_avgs),
        "token_unit":   token_unit,
        "metrics":      metrics,
        "rounds":       rounds,
    }


# ─── Results persistence ──────────────────────────────────────────────────────

def save_results(
    results: dict[str, dict],
    member_id: str,
    artifact_root: Path,
    experiment: str,
    config: dict,
    args: argparse.Namespace,
) -> Path:
    output_dir = artifact_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = args.executor_model.replace("/", "_").replace(":", "_")
    out_file   = output_dir / f"heldout_eval_{experiment}_{model_slug}_{timestamp}.txt"
    json_file  = out_file.with_suffix(".json")

    avg_score  = sum(v["score"]      for v in results.values()) / len(results)
    avg_tokens = sum(v["avg_tokens"] for v in results.values()) / len(results)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"HELD-OUT EVALUATION — {experiment.upper()}\n")
        f.write("=" * 70 + "\n")
        f.write(f"Executor model:     {args.executor_model}\n")
        f.write(f"Member:             {member_id}\n")
        f.write(f"Training fitness:   {config.get('best_fitness', 'n/a')}\n")
        f.write(f"Queries/scenario:   {args.num_eval_queries}\n")
        f.write(f"Eval rounds:        {args.num_eval_rounds}\n")
        f.write(f"Sampling seed:      {args.seed}\n")
        if experiment == "mind2web":
            benchmark_config = config.get("benchmark_config") or {}
            f.write("Candidates:         official saved DeBERTa ranks\n")
            f.write("Page context:       official pruned cleaned HTML\n")
            f.write(f"Candidate top-K:    {benchmark_config.get('top_k', 20)}\n")
            f.write("Primary metric:     task-macro Step Success Rate\n")
            f.write("Official comparable: no (public train split; ReMAS one-call action policy)\n")
        elif experiment == "scicode":
            f.write("Optimization fitness: Subproblem Pass Rate\n")
            f.write("Additional metric:   Main Problem Resolve Rate\n")
        f.write(f"Date:               {timestamp}\n")
        f.write("-" * 70 + "\n\n")
        for sid, info in results.items():
            n_rounds     = int(info.get("n_rounds", 1))
            score_std    = float(info.get("score_std", 0.0))
            score_stderr = float(info.get("score_stderr", 0.0))
            token_unit   = info.get("token_unit", "query")
            score_suffix = (
                f" +/- {score_std:.4f}  stderr={score_stderr:.4f}"
                if n_rounds > 1
                else ""
            )
            if experiment == "mind2web":
                unit_summary = (
                    f"tasks={info.get('n_scored_units', info['n_queries'])}"
                    f"  actions={info.get('n_token_units', 0)}"
                )
            else:
                unit_summary = (
                    f"({_format_count(info['n_success'])}/"
                    f"{info.get('n_scored_units', info['n_queries'])})"
                )
            f.write(
                f"  {sid:<35s}  score={info['score']:.4f}"
                f"{score_suffix}  {unit_summary}"
                f"  avg_tokens/{token_unit}={info['avg_tokens']:.1f}\n"
            )
            if experiment == "mind2web":
                metrics = info.get("metrics", {})
                f.write(
                    "    "
                    f"element={float(metrics.get('macro_element_acc', 0.0)):.4f}  "
                    f"op_f1={float(metrics.get('macro_op_f1', metrics.get('macro_action_f1', 0.0))):.4f}  "
                    f"step_sr={float(metrics.get('macro_step_success_rate', info['score'])):.4f}  "
                    f"task_sr={float(metrics.get('task_success_rate', 0.0)):.4f}  "
                    f"candidate_recall={float(metrics.get('macro_candidate_recall', 0.0)):.4f}  "
                    f"steps={_format_count(metrics.get('n_steps', 0))}\n"
                )
            elif experiment == "scicode":
                metrics = info.get("metrics", {})
                f.write(
                    "    Main Problem Resolve Rate="
                    f"{float(metrics.get('main_problem_resolve_rate', 0.0)):.4f}  "
                    f"({_format_count(metrics.get('passed_main_problems', 0))}/"
                    f"{_format_count(metrics.get('total_main_problems', 0))})\n"
                )
            if n_rounds > 1:
                for round_info in info.get("rounds", []):
                    if experiment == "mind2web":
                        round_units = (
                            f"tasks={round_info.get('n_scored_units', round_info['n_queries'])}"
                            f" actions={round_info.get('n_token_units', 0)}"
                        )
                    else:
                        round_units = (
                            f"({_format_count(round_info['n_success'])}/"
                            f"{round_info.get('n_scored_units', round_info['n_queries'])})"
                        )
                    f.write(
                        f"    round {round_info['round']:<2d}"
                        f" score={round_info['score']:.4f}"
                        f" {round_units}"
                        f" avg_tokens/{token_unit}={round_info['avg_tokens']:.1f}\n"
                    )
        if experiment == "scicode":
            overall_token_unit = "subproblem"
        elif experiment == "mind2web":
            overall_token_unit = "action"
        else:
            overall_token_unit = "query"
        f.write(
            f"\n  {'AVERAGE':<35s}  score={avg_score:.4f}"
            f"  avg_tokens/{overall_token_unit}={avg_tokens:.1f}\n"
        )
        if experiment == "scicode":
            main_passed, main_total, main_rate = _scicode_main_summary(results)
            f.write(
                "  Main Problem Resolve Rate"
                f"{'':<10s}  score={main_rate:.4f}  "
                f"({_format_count(main_passed)}/{_format_count(main_total)})\n"
            )
        f.write("=" * 70 + "\n")

    averages = {
        "score": avg_score,
        "avg_tokens": avg_tokens,
        "token_unit": overall_token_unit,
    }
    if experiment == "scicode":
        main_passed, main_total, main_rate = _scicode_main_summary(results)
        averages.update(
            {
                "main_problem_resolve_rate": main_rate,
                "passed_main_problems": main_passed,
                "total_main_problems": main_total,
            }
        )

    json_payload = {
        "experiment": experiment,
        "member_id": member_id,
        "training_fitness": config.get("best_fitness", "n/a"),
        "benchmark_config": config.get("benchmark_config", {}),
        "artifact_root": str(artifact_root),
        "timestamp": timestamp,
        "sampling_seed": args.seed,
        "num_eval_queries": args.num_eval_queries,
        "num_eval_rounds": args.num_eval_rounds,
        "executor": {
            "backend": args.llm_backend,
            "model": args.executor_model,
            "base_url": args.executor_base_url,
            "temperature": args.executor_temperature,
            "max_tokens": args.executor_max_tokens,
        },
        "results": results,
        "averages": averages,
    }
    json_file.write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")

    print(f"\nResults saved to: {out_file}")
    print(f"Detailed per-example results saved to: {json_file}")
    return out_file


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    args = parse_args()

    api_key = get_api_key(args)

    artifact_root  = load_artifact_root(args.experiment)
    results_data   = load_results_data(artifact_root)
    config         = load_config(artifact_root)
    if args.experiment == "mind2web":
        apply_mind2web_config(args, config)
    if args.experiment == "scicode":
        args.scicode_split_seed = int(config.get("seed", args.scicode_split_seed))
    best_member    = find_best_member(results_data)
    member_id      = best_member["id"]
    scenario_ids: list[str] = config.get("scenarios", [])

    executor_llm = build_executor_llm_config(args, api_key)

    print("=" * 70)
    print(f"HELD-OUT EVALUATION  —  {args.experiment.upper()}")
    print(f"Queries/scenario: {args.num_eval_queries}  |  rounds: {args.num_eval_rounds}  |  seed: {args.seed}")
    print("=" * 70)
    print(f"Scenarios: {scenario_ids}\n")
    if args.experiment == "mind2web":
        print(
            f"Mind2Web: official saved ranks, top-{args.mind2web_top_k}, "
            "official DOM pruning; public-train proxy scores are not directly "
            "comparable to official test results.\n"
        )

    training_ids = load_saved_training_ids(artifact_root, scenario_ids)
    if training_ids is not None:
        print("Loading exact training IDs from eval_data.jsonl ...")
        for sid in scenario_ids:
            print(f"  Loaded {len(training_ids.get(sid, set()))} training IDs for '{sid}'")
    else:
        print("Reproducing training IDs ...")
        training_ids = reproduce_training_ids(config, args.experiment, args)

    eval_rng = random.Random(args.seed)
    api_sem = asyncio.Semaphore(args.api_concurrency) if args.api_concurrency else None
    if args.experiment == "scicode":
        token_unit = "subproblem"
    elif args.experiment == "mind2web":
        token_unit = "action"
    else:
        token_unit = "query"
    results: dict[str, dict] = {}

    for i, sid in enumerate(scenario_ids, 1):
        print(f"\n[{i}/{len(scenario_ids)}] Evaluating '{sid}' …")

        benchmark = _make_benchmark(args.experiment, sid, args)
        queries   = sample_heldout(
            benchmark, training_ids.get(sid, set()),
            args.num_eval_queries, eval_rng,
            stratified=(args.experiment == "fullstack"),
        )
        print(f"  Held-out queries: {len(queries)}")

        if not queries:
            print("  [skip] No held-out queries available.")
            results[sid] = {
                "score": 0.0, "score_std": 0.0, "score_stderr": 0.0,
                "n_rounds": args.num_eval_rounds, "n_queries": 0,
                "n_scored_units": 0, "n_token_units": 0,
                "n_success": 0, "avg_tokens": 0.0, "metrics": {},
                "token_unit": token_unit, "rounds": [],
            }
            continue

        try:
            workflow_code = load_workflow_code(artifact_root, member_id, sid)
        except FileNotFoundError as exc:
            print(f"  [error] {exc}")
            results[sid] = {
                "score": 0.0, "score_std": 0.0, "score_stderr": 0.0,
                "n_rounds": args.num_eval_rounds, "n_queries": len(queries),
                "n_scored_units": len(queries), "n_token_units": 0,
                "n_success": 0, "avg_tokens": 0.0, "metrics": {},
                "token_unit": token_unit, "rounds": [],
            }
            continue

        results[sid] = await evaluate_scenario(
            workflow_code = workflow_code,
            queries       = queries,
            benchmark     = benchmark,
            scenario_id   = sid,
            executor_llm  = executor_llm,
            eval_rounds   = args.num_eval_rounds,
            api_sem       = api_sem,
            token_unit    = token_unit,
        )

    avg_score  = sum(v["score"]      for v in results.values()) / max(len(results), 1)
    avg_tokens = sum(v["avg_tokens"] for v in results.values()) / max(len(results), 1)

    print("\n" + "=" * 70)
    print(f"RESULTS  —  {args.experiment.upper()}")
    print("=" * 70)
    for sid, info in results.items():
        n_rounds = int(info.get("n_rounds", 1))
        if n_rounds > 1:
            print(
                f"  {sid:<35s}  {info['score']:.4f}"
                f" +/- {info.get('score_std', 0.0):.4f}"
                f"  stderr: {info.get('score_stderr', 0.0):.4f}"
                f"  avg_tokens/{token_unit}: {info['avg_tokens']:.1f}"
            )
        else:
            print(
                f"  {sid:<35s}  {info['score']:.4f}  "
                f"avg_tokens/{token_unit}: {info['avg_tokens']:.1f}"
            )
        if args.experiment == "mind2web":
            metrics = info.get("metrics", {})
            print(
                " " * 39
                + f"element={float(metrics.get('macro_element_acc', 0.0)):.4f}  "
                + f"op_f1={float(metrics.get('macro_op_f1', metrics.get('macro_action_f1', 0.0))):.4f}  "
                + f"task_sr={float(metrics.get('task_success_rate', 0.0)):.4f}  "
                + f"steps={_format_count(metrics.get('n_steps', 0))}"
            )
        elif args.experiment == "scicode":
            metrics = info.get("metrics", {})
            print(
                " " * 39
                + "Main Problem Resolve Rate="
                + f"{float(metrics.get('main_problem_resolve_rate', 0.0)):.4f}  "
                + f"({_format_count(metrics.get('passed_main_problems', 0))}/"
                + f"{_format_count(metrics.get('total_main_problems', 0))})"
            )
    print(
        f"\n  {'AVERAGE':<35s}  {avg_score:.4f}  "
        f"avg_tokens/{token_unit}: {avg_tokens:.1f}"
    )
    if args.experiment == "scicode":
        main_passed, main_total, main_rate = _scicode_main_summary(results)
        print(
            f"  {'Main Problem Resolve Rate':<35s}  {main_rate:.4f}  "
            f"({_format_count(main_passed)}/{_format_count(main_total)})"
        )
    print("=" * 70)

    config["best_fitness"] = best_member["fitness"]
    save_results(results, member_id, artifact_root, args.experiment, config, args)


if __name__ == "__main__":
    asyncio.run(main())
