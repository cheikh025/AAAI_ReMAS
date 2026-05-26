"""Evaluates the best member (by training fitness) on held-out queries."""

from __future__ import annotations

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
#meta-llama/llama-4-scout  groq google-vertex/us-east5
#deepseek/deepseek-v4-flash  novita  atlas-cloud/fp8
#google/gemma-4-31b-it venice/bf16 parasail/bf16
# ─── CONFIGURATION ────────────────────────────────────────────────────────────
EXPERIMENT       = "mmlu_pro"   # "mmlu_pro", "math", or "fullstack"
NUM_EVAL_QUERIES = 100           # held-out queries per scenario
NUM_EVAL_ROUNDS  = 3            # repeat same held-out queries to reduce LLM sampling variance
MAX_CONCURRENT   = 50             # concurrent LLM calls
SEED             = 99            # RNG seed for held-out sampling (≠ training seed 42)

# Must match what was used during the evolution run.
EXECUTOR_MODEL    = "deepseek/deepseek-v4-flash"
EXECUTOR_BASE_URL = os.getenv("EXECUTOR_BASE_URL", "https://openrouter.ai/api/v1")
EXECUTOR_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
EXECUTOR_TEMPERATURE: float = 1.0
EXECUTOR_PROVIDER: dict | None = {"order": ["deepseek"], "allow_fallbacks": True}
EXECUTOR_REASONING: dict | None = {"effort": "none"}
EXECUTOR_MAX_TOKENS: int | None = 8192

# Fullstack-only: SandboxFusion server for code execution.
SANDBOX_ENDPOINT        = os.getenv("SANDBOX_FUSION_ENDPOINT", "http://localhost:8080")
SANDBOX_COMPILE_TIMEOUT = int(os.getenv("SANDBOX_COMPILE_TIMEOUT", "120"))
SANDBOX_RUN_TIMEOUT     = int(os.getenv("SANDBOX_RUN_TIMEOUT",     "120"))
# ─────────────────────────────────────────────────────────────────────────────

# Maps scenario IDs (used in artifacts) back to the original FullStackBench category names.
_FULLSTACK_ID_TO_CATEGORY: dict[str, str] = {
    "advanced_programming":       "Advanced Programming",
    "scientific_computing":       "Scientific Computing",
    "data_analysis":              "Data Analysis",
    "desktop_and_web_development": "Desktop and Web Development",
}

# Maps scenario IDs back to the original MATH dataset type names (title-case).
_MATH_ID_TO_SUBJECT: dict[str, str] = {
    "number_theory":           "Number Theory",
    "precalculus":             "Precalculus",
    "counting_and_probability": "Counting & Probability",
}

ROOT = Path(__file__).resolve().parents[1]

from ReMAS.core.logging_utils import configure_logging
configure_logging(level=logging.WARNING, package_level=logging.DEBUG)


# ─── Experiment registry ──────────────────────────────────────────────────────

def _make_benchmark(experiment: str, scenario_id: str):
    """Full-pool benchmark — used for held-out sampling."""
    if experiment == "mmlu_pro":
        from ReMAS.benchmark.category_mmlu_pro_benchmark import CategoryMMLUProBenchmark
        return CategoryMMLUProBenchmark(category=scenario_id)
    if experiment == "math":
        from ReMAS.benchmark.subject_math_benchmark import SubjectMATHBenchmark
        subject = _MATH_ID_TO_SUBJECT.get(scenario_id, scenario_id)
        return SubjectMATHBenchmark(subject=subject, level="Level 5")
    if experiment == "fullstack":
        from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
        category = _FULLSTACK_ID_TO_CATEGORY.get(scenario_id, scenario_id)
        return SubjectFullStackBench(
            category=category,
            sandbox_endpoint=SANDBOX_ENDPOINT,
            compile_timeout=SANDBOX_COMPILE_TIMEOUT,
            run_timeout=SANDBOX_RUN_TIMEOUT,
        )
    raise ValueError(f"Unknown experiment: {experiment!r}. Choose 'mmlu_pro', 'math', or 'fullstack'.")


def _make_training_benchmark(experiment: str, scenario_id: str):
    """Pre-selected training pool — must match exactly what the experiment script used."""
    if experiment == "fullstack":
        from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
        category = _FULLSTACK_ID_TO_CATEGORY.get(scenario_id, scenario_id)
        return SubjectFullStackBench(
            category=category,
            sandbox_endpoint=SANDBOX_ENDPOINT,
            compile_timeout=SANDBOX_COMPILE_TIMEOUT,
            run_timeout=SANDBOX_RUN_TIMEOUT,
            n_hard=10,
            n_medium=10,
            build_seed=42,
        )
    return _make_benchmark(experiment, scenario_id)


# ─── Artifact helpers ─────────────────────────────────────────────────────────

def load_artifact_root(experiment: str) -> Path:
    root = ROOT / "artifacts" / experiment
    if not root.exists():
        print(f"ERROR: Artifact directory not found: {root}")
        sys.exit(1)
    return root


def load_results_data(artifact_root: Path) -> dict:
    """
    Return member data from final_results.json (finished run) or the latest
    generation snapshot (in-progress run).
    """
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
    """
    Load the workflow code for the best selected candidate.
    Falls back to c0 if selection.json is absent.
    """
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

def reproduce_training_ids(config: dict, experiment: str) -> dict[str, set]:
    """
    Replay the optimizer's rng.sample() calls to find which test-split
    example IDs were used during training (selection_data + eval_data).
    """
    seed         = config.get("seed", 42)
    scenario_ids: list[str] = config.get("scenarios", [])
    n_eval       = config.get("final_eval_examples", 20)

    rng = random.Random(seed)
    training_ids: dict[str, set] = {}

    for sid in scenario_ids:
        bench = _make_training_benchmark(experiment, sid)
        pool  = bench.get_data_by_mode(mode="test")

        # Replay exactly the one rng.sample() call from optimizer.run().
        # selection_data is a slice of eval_data, not a separate sample.
        eval_ex = rng.sample(pool, min(n_eval, len(pool)))

        ids = {bench.get_id(ex) for ex in eval_ex}
        training_ids[sid] = ids
        print(f"  Reproduced {len(ids)} training IDs for '{sid}'")

    return training_ids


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
        got_hard    = rng.sample(hard,   min(target_hard,   len(hard)))
        remaining   = n - len(got_hard)
        got_medium  = rng.sample(medium, min(remaining,     len(medium)))
        remaining  -= len(got_medium)
        got_easy    = rng.sample(easy,   min(remaining,     len(easy)))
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


async def evaluate_scenario(
    workflow_code: str,
    queries: list[dict],
    benchmark,
    scenario_id: str,
    executor_lm_kwargs: dict,
    max_concurrent: int,
    eval_rounds: int,
) -> dict:
    """
    Mirrors how the optimizer evaluates during training:
    - WorkflowRunner.evaluate(workflow_code, ...) loads the module internally
      using load_workflow_class(workflow_code)() — the exact same path used
      by CompilationSelector during the evolution run.
    - No load_state() call: since prompt optimization is typically disabled,
      the saved state is just that of a fresh module, so there is nothing to
      restore.
    """
    from ReMAS.evaluate.runner import WorkflowRunner

    if eval_rounds < 1:
        raise ValueError("eval_rounds must be at least 1.")

    runner = WorkflowRunner(lm_kwargs=executor_lm_kwargs, max_concurrent=max_concurrent)
    rounds: list[dict] = []
    for r in range(1, eval_rounds + 1):
        runner._lm_kwargs["seed"] = r - 1  # seed 0, 1, 2 across rounds
        result = await runner.evaluate(workflow_code, queries, benchmark, scenario_id)
        n_success = result.n_examples - result.n_errors
        rounds.append(
            {
                "round": r,
                "score": result.accuracy,
                "n_queries": result.n_examples,
                "n_success": n_success,
                "n_errors": result.n_errors,
                "avg_tokens": result.avg_tokens.total,
            }
        )

        prefix = f"  Round {r}/{eval_rounds}" if eval_rounds > 1 else "  Score"
        print(
            f"{prefix}: {result.accuracy:.4f}  "
            f"errors={result.n_errors}/{result.n_examples}  "
            f"avg_tokens/query={result.avg_tokens.total:.1f}"
        )

    scores = [float(r["score"]) for r in rounds]
    token_avgs = [float(r["avg_tokens"]) for r in rounds]
    success_counts = [float(r["n_success"]) for r in rounds]
    score_mean = _mean(scores)
    score_std = _std(scores)
    score_stderr = score_std / (len(scores) ** 0.5) if scores else 0.0

    if eval_rounds > 1:
        print(
            f"  Mean: {score_mean:.4f}  "
            f"std={score_std:.4f}  "
            f"stderr={score_stderr:.4f}  "
            f"avg_tokens/query={_mean(token_avgs):.1f}"
        )

    return {
        "score":        score_mean,
        "score_std":    score_std,
        "score_stderr": score_stderr,
        "n_rounds":     eval_rounds,
        "n_queries":    len(queries),
        "n_success":    _mean(success_counts),
        "avg_tokens":   _mean(token_avgs),
        "rounds":       rounds,
    }


# ─── Results persistence ──────────────────────────────────────────────────────

def save_results(
    results: dict[str, dict],
    member_id: str,
    artifact_root: Path,
    experiment: str,
    config: dict,
    executor_model: str = "",
) -> Path:
    output_dir = artifact_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = executor_model.replace("/", "_").replace(":", "_")
    out_file   = output_dir / f"heldout_eval_{experiment}_{model_slug}_{timestamp}.txt"

    avg_score  = sum(v["score"]      for v in results.values()) / len(results)
    avg_tokens = sum(v["avg_tokens"] for v in results.values()) / len(results)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"HELD-OUT EVALUATION — {experiment.upper()}\n")
        f.write("=" * 70 + "\n")
        f.write(f"Executor model:     {executor_model}\n")
        f.write(f"Member:             {member_id}\n")
        f.write(f"Training fitness:   {config.get('best_fitness', 'n/a')}\n")
        f.write(f"Queries/scenario:   {NUM_EVAL_QUERIES}\n")
        f.write(f"Eval rounds:        {NUM_EVAL_ROUNDS}\n")
        f.write(f"Sampling seed:      {SEED}\n")
        f.write(f"Date:               {timestamp}\n")
        f.write("-" * 70 + "\n\n")
        for sid, info in results.items():
            n_rounds = int(info.get("n_rounds", 1))
            score_std = float(info.get("score_std", 0.0))
            score_stderr = float(info.get("score_stderr", 0.0))
            score_suffix = (
                f" +/- {score_std:.4f}  stderr={score_stderr:.4f}"
                if n_rounds > 1
                else ""
            )
            f.write(
                f"  {sid:<35s}  score={info['score']:.4f}"
                f"{score_suffix}"
                f"  ({_format_count(info['n_success'])}/{info['n_queries']})"
                f"  avg_tokens/query={info['avg_tokens']:.1f}\n"
            )
            if n_rounds > 1:
                for round_info in info.get("rounds", []):
                    f.write(
                        f"    round {round_info['round']:<2d}"
                        f" score={round_info['score']:.4f}"
                        f" ({round_info['n_success']}/{round_info['n_queries']})"
                        f" avg_tokens/query={round_info['avg_tokens']:.1f}\n"
                    )
        f.write(
            f"\n  {'AVERAGE':<35s}  score={avg_score:.4f}"
            f"  avg_tokens/query={avg_tokens:.1f}\n"
        )
        f.write("=" * 70 + "\n")

    print(f"\nResults saved to: {out_file}")
    return out_file


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    if not EXECUTOR_API_KEY:
        print("ERROR: OPENROUTER_API_KEY is not set.")
        sys.exit(1)

    artifact_root  = load_artifact_root(EXPERIMENT)
    results_data   = load_results_data(artifact_root)
    config         = load_config(artifact_root)
    best_member    = find_best_member(results_data)
    member_id      = best_member["id"]
    scenario_ids: list[str] = config.get("scenarios", [])

    executor_lm_kwargs: dict = {
        "model":       EXECUTOR_MODEL,
        "api_key":     EXECUTOR_API_KEY,
        "base_url":    EXECUTOR_BASE_URL,
        "temperature": EXECUTOR_TEMPERATURE,
        "cache":       False,
    }
    _extra: dict = {}
    if EXECUTOR_PROVIDER is not None:
        _extra["provider"] = EXECUTOR_PROVIDER
    if EXECUTOR_REASONING is not None:
        _extra["reasoning"] = EXECUTOR_REASONING
    if _extra:
        executor_lm_kwargs["extra_body"] = _extra
    if EXECUTOR_MAX_TOKENS is not None:
        executor_lm_kwargs["max_tokens"] = EXECUTOR_MAX_TOKENS

    print("=" * 70)
    print(f"HELD-OUT EVALUATION  —  {EXPERIMENT.upper()}")
    print(f"Queries/scenario: {NUM_EVAL_QUERIES}  |  rounds: {NUM_EVAL_ROUNDS}  |  seed: {SEED}")
    print("=" * 70)
    print(f"Scenarios: {scenario_ids}\n")

    print("Reproducing training IDs ...")
    training_ids = reproduce_training_ids(config, EXPERIMENT)

    eval_rng = random.Random(SEED)
    results: dict[str, dict] = {}

    for i, sid in enumerate(scenario_ids, 1):
        print(f"\n[{i}/{len(scenario_ids)}] Evaluating '{sid}' …")

        benchmark = _make_benchmark(EXPERIMENT, sid)
        queries   = sample_heldout(benchmark, training_ids.get(sid, set()), NUM_EVAL_QUERIES, eval_rng,
                                   stratified=(EXPERIMENT == "fullstack"))
        print(f"  Held-out queries: {len(queries)}")

        if not queries:
            print("  [skip] No held-out queries available.")
            results[sid] = {
                "score": 0.0,
                "score_std": 0.0,
                "score_stderr": 0.0,
                "n_rounds": NUM_EVAL_ROUNDS,
                "n_queries": 0,
                "n_success": 0,
                "avg_tokens": 0.0,
                "rounds": [],
            }
            continue

        try:
            workflow_code = load_workflow_code(artifact_root, member_id, sid)
        except FileNotFoundError as exc:
            print(f"  [error] {exc}")
            results[sid] = {
                "score": 0.0,
                "score_std": 0.0,
                "score_stderr": 0.0,
                "n_rounds": NUM_EVAL_ROUNDS,
                "n_queries": len(queries),
                "n_success": 0,
                "avg_tokens": 0.0,
                "rounds": [],
            }
            continue

        results[sid] = await evaluate_scenario(
            workflow_code      = workflow_code,
            queries            = queries,
            benchmark          = benchmark,
            scenario_id        = sid,
            executor_lm_kwargs = executor_lm_kwargs,
            max_concurrent     = MAX_CONCURRENT,
            eval_rounds        = NUM_EVAL_ROUNDS,
        )

    avg_score  = sum(v["score"]      for v in results.values()) / max(len(results), 1)
    avg_tokens = sum(v["avg_tokens"] for v in results.values()) / max(len(results), 1)

    print("\n" + "=" * 70)
    print(f"RESULTS  —  {EXPERIMENT.upper()}")
    print("=" * 70)
    for sid, info in results.items():
        n_rounds = int(info.get("n_rounds", 1))
        if n_rounds > 1:
            print(
                f"  {sid:<35s}  {info['score']:.4f}"
                f" +/- {info.get('score_std', 0.0):.4f}"
                f"  stderr: {info.get('score_stderr', 0.0):.4f}"
                f"  avg_tokens/query: {info['avg_tokens']:.1f}"
            )
        else:
            print(f"  {sid:<35s}  {info['score']:.4f}  avg_tokens/query: {info['avg_tokens']:.1f}")
    print(f"\n  {'AVERAGE':<35s}  {avg_score:.4f}  avg_tokens/query: {avg_tokens:.1f}")
    print("=" * 70)

    config["best_fitness"] = best_member["fitness"]
    save_results(results, member_id, artifact_root, EXPERIMENT, config, EXECUTOR_MODEL)


if __name__ == "__main__":
    asyncio.run(main())
