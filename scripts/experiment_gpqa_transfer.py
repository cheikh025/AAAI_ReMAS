#!/usr/bin/env python3
"""Refine the fixed best MMLU-Pro ReMAS topology on canonical GPQA data."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.gpqa_benchmark import (
    DEFAULT_GPQA_SPLIT_PROFILE,
    GPQA_DOMAINS,
    GPQA_SPLIT_PROFILES,
    GPQABenchmark,
    get_gpqa_split_profile,
)
from ReMAS.core.logging_utils import configure_logging
from ReMAS.core.optimizer import RobustOptimizer
from ReMAS.core.topology import Topology
from ReMAS.experiments.common import (
    add_common_llm_args,
    build_executor_llm_config,
    build_optimizer_llms,
    get_api_key,
    print_run_header,
    print_run_summary,
    resolve_llm_args,
    save_population_report,
)
from ReMAS.experiments.gpqa_transfer import (
    TRANSFER_COMPILATIONS_PER_SCENARIO,
    TRANSFER_GENERATION_LIMIT,
    TRANSFER_SEED_TOPOLOGY,
    build_provenance,
    build_scenarios,
    require_fresh_output_dir,
    validate_transfer_data,
)

configure_logging()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "MMLU-Pro -> GPQA ReMAS transfer: keep the supplied topology fixed "
            "and run exactly two trace-guided target refinements."
        )
    )
    add_common_llm_args(parser)
    parser.add_argument(
        "--data-profile",
        choices=sorted(GPQA_SPLIT_PROFILES),
        default=DEFAULT_GPQA_SPLIT_PROFILE,
        help=(
            "Data split protocol ('v2' uses 20 search per domain and 139 held-out). "
            "Selecting a profile switches default search and held-out paths."
        ),
    )
    parser.add_argument("--search-data", type=Path, default=None)
    parser.add_argument("--heldout-data", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Fresh output directory (default: a timestamped artifacts/gpqa_transfer run).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--token-budget", type=float, default=4000.0)
    parser.add_argument("--token-penalty-lambda", type=float, default=0.25)
    parser.add_argument(
        "--enable-scenario-grounding",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--search-repeats",
        type=int,
        default=1,
        help=(
            "Repeat the whole search this many times into run_1..run_N and "
            "report per-candidate mean/std. Repeats differ only through LLM "
            "sampling: the compiler and executor are stochastic and unseeded, "
            "while --seed does not change which questions are used."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue an interrupted repeats run in --output-dir. Finished "
            "run_N directories are reused as-is; an interrupted one is set "
            "aside as run_N.partial-<stamp> and redone from scratch, because "
            "a single search has no mid-run checkpoint."
        ),
    )
    # Defaults to the pinned protocol. It exists only so the stage-2 iteration
    # ablation can sweep the refinement budget; leave it alone for a protocol
    # run, since changing it changes the provenance identity hash.
    parser.add_argument(
        "--compilations-per-scenario",
        type=int,
        default=TRANSFER_COMPILATIONS_PER_SCENARIO,
        help=(
            "Stage-2 ablation only: candidates compiled per scenario "
            f"(default {TRANSFER_COMPILATIONS_PER_SCENARIO} = c0 plus two refinements)."
        ),
    )
    args = parser.parse_args()
    resolve_llm_args(args)
    if args.compilations_per_scenario < 1:
        raise ValueError("--compilations-per-scenario must be at least 1")

    # These are experiment invariants, not tunable search hyperparameters.
    args.population_size = 1
    args.mutations_per_generation = 0
    args.generation_limit = TRANSFER_GENERATION_LIMIT
    args.max_topology_nodes = 2
    args.split = get_gpqa_split_profile(args.data_profile)
    # The whole search set is used every generation; nothing is subsampled.
    args.final_eval_examples = args.split.search_per_domain
    args.enable_prompt_optimization = True
    return args


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    """Sample standard deviation, matching the eval scripts."""
    if len(values) < 2:
        return 0.0
    avg = _mean(values)
    return (sum((v - avg) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def _collect_run(run_dir: Path, run_number: int) -> dict:
    """Per-candidate search scores for one completed run."""
    final = json.loads((run_dir / "final_results.json").read_text(encoding="utf-8-sig"))
    member_id = final.get("best_member_id")
    domains: dict[str, dict] = {}
    for domain in GPQA_DOMAINS:
        selection_path = run_dir / "members" / str(member_id) / domain / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
        rows = sorted(
            selection.get("candidates", []),
            key=lambda row: int(str(row["candidate"])[1:]),
        )
        domains[domain] = {
            "selected_candidate": selection.get("selected_candidate"),
            "candidates": [str(row["candidate"]) for row in rows],
            "accuracies": [float(row["accuracy"]) for row in rows],
        }
    return {
        "run": run_number,
        "dir": run_dir.name,
        "member_id": member_id,
        "domains": domains,
    }


def _summarise_repeats(runs: list[dict], args: argparse.Namespace) -> dict:
    """Mean/std of each candidate's search score across independent runs."""
    per_candidate: dict[str, list[dict]] = {}
    for domain in GPQA_DOMAINS:
        rows = []
        for index in range(args.compilations_per_scenario):
            values = [
                run["domains"][domain]["accuracies"][index]
                for run in runs
                if index < len(run["domains"][domain]["accuracies"])
            ]
            rows.append(
                {
                    "candidate": f"c{index}",
                    "mean": _mean(values),
                    "std": _std(values),
                    "values": values,
                }
            )
        per_candidate[domain] = rows
    return {
        "experiment": "mmlu_pro_to_gpqa_transfer_search_repeats",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_search_runs": len(runs),
        "compilations_per_scenario": args.compilations_per_scenario,
        "data_profile": args.split.name,
        "search_questions_per_domain": args.split.search_per_domain,
        "runs": runs,
        "per_candidate": per_candidate,
    }


async def _run_one_search(
    args: argparse.Namespace,
    run_dir: Path,
    search_path: Path,
    heldout_path: Path,
    provenance: dict,
    llms: tuple,
) -> None:
    """Execute one complete refinement-only search into its own directory."""
    topology_llm, compiler_llm, executor_llm = llms
    # Rebuilt per run so no benchmark state is shared between repeats.
    benchmarks = validate_transfer_data(
        search_path, heldout_path, mode="dev", profile=args.split
    )
    scenarios = build_scenarios(benchmarks)

    optimizer = RobustOptimizer(
        topology_llm=topology_llm,
        compiler_llm=compiler_llm,
        executor_llm=executor_llm,
        benchmark=GPQABenchmark(
            search_path=search_path,
            heldout_path=heldout_path,
            mode="dev",
        ),
        scenarios=scenarios,
        task_description=(
            "A family of expert-level four-option GPQA multiple-choice questions "
            "in Chemistry and Physics. Each answer is a single letter A-D."
        ),
        output_dir=run_dir,
        population_size=1,
        max_topology_nodes=2,
        compilations_per_scenario=args.compilations_per_scenario,
        generation_limit=TRANSFER_GENERATION_LIMIT,
        final_eval_examples=args.split.search_per_domain,
        seed=args.seed,
        mutations_per_generation=0,
        token_budget=args.token_budget,
        token_penalty_lambda=args.token_penalty_lambda,
        enable_prompt_optimization=True,
        enable_scenario_grounding=args.enable_scenario_grounding,
        api_concurrency=args.api_concurrency,
        seed_topology=Topology(
            topology=TRANSFER_SEED_TOPOLOGY,
            structural_rationale=(
                "Best MMLU-Pro topology transferred with the requested supported "
                "predict operator at the final node."
            ),
        ),
        fixed_compilation_budget=True,
        benchmark_config={
            "experiment": "mmlu_pro_to_gpqa_transfer",
            "search_manifest": str(search_path),
            "search_manifest_sha256": provenance["search_manifest_sha256"],
            "heldout_manifest": str(heldout_path),
            "heldout_manifest_sha256": provenance["heldout_manifest_sha256"],
            "protocol_manifest": provenance["protocol_manifest"],
            "protocol_manifest_sha256": provenance["protocol_manifest_sha256"],
            "provenance_sha256": provenance["provenance_sha256"],
            "data_profile": args.split.name,
            "domains": list(GPQA_DOMAINS),
            "source_topology_unscored_on_gpqa": True,
            "source_scores_or_workflows_imported": False,
            "target_refinement_updates": args.compilations_per_scenario - 1,
        },
    )
    result = await optimizer.run()
    if result.generation_reached != 0:
        raise AssertionError("Transfer run unexpectedly entered topology evolution.")
    if result.best_member.topology.topology != TRANSFER_SEED_TOPOLOGY:
        raise AssertionError("Transferred topology changed during refinement-only run.")

    print_run_summary(result, run_dir, score_width=12)
    save_population_report(
        optimizer,
        run_dir,
        args,
        title="ReMAS — MMLU-Pro topology transfer to GPQA",
        filename_prefix="gpqa_transfer",
        scenario_label="Domains",
        scenario_values=list(GPQA_DOMAINS),
        score_width=12,
    )


async def main() -> None:
    args = parse_args()
    if args.api_concurrency < 1:
        raise ValueError("--api-concurrency must be at least 1")
    if args.search_repeats < 1:
        raise ValueError("--search-repeats must be at least 1")
    if args.resume:
        if args.output_dir is None:
            raise ValueError(
                "--resume needs --output-dir pointing at the interrupted run."
            )
        if args.search_repeats == 1:
            raise ValueError(
                "--resume needs --search-repeats > 1: one search has no "
                "per-run checkpoint, so there would be nothing to keep."
            )
    search_path = (
        args.search_data.expanduser().resolve()
        if args.search_data is not None
        else args.split.search_path
    )
    heldout_path = (
        args.heldout_data.expanduser().resolve()
        if args.heldout_data is not None
        else args.split.heldout_path
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "artifacts" / "gpqa_transfer" / timestamp
    )
    if args.resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Nothing to resume: {output_dir} does not exist.")
    else:
        require_fresh_output_dir(output_dir)

    # Validate up front so a bad split fails before any API spend.
    validate_transfer_data(search_path, heldout_path, mode="dev", profile=args.split)
    provenance = build_provenance(
        search_path,
        heldout_path,
        compilations_per_scenario=args.compilations_per_scenario,
        profile=args.split,
    )
    provenance.update(
        {
            "llm_backend": args.llm_backend,
            "optimizer_base_url": args.optimizer_base_url,
            "executor_base_url": args.executor_base_url,
            "executor_model": args.executor_model,
            "executor_temperature": args.executor_temperature,
            "executor_max_tokens": args.executor_max_tokens,
        }
    )
    provenance_text = json.dumps(provenance, indent=2, ensure_ascii=False)

    prior_provenance = output_dir / "transfer_provenance.json"
    if args.resume and prior_provenance.is_file():
        # Resuming with different flags would silently mix two experiments in
        # one summary, so the identity hash has to agree before anything runs.
        prior = json.loads(prior_provenance.read_text(encoding="utf-8-sig"))
        if prior.get("provenance_sha256") != provenance["provenance_sha256"]:
            raise ValueError(
                "Refusing to resume: these flags describe a different "
                f"experiment ({provenance['provenance_sha256'][:12]}) than the "
                f"one already in {output_dir.name} "
                f"({str(prior.get('provenance_sha256'))[:12]}). Re-run with the "
                "original --data-profile and --compilations-per-scenario, "
                "or start a fresh --output-dir."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "transfer_provenance.json").write_text(
        provenance_text, encoding="utf-8"
    )

    api_key = get_api_key(args)
    topology_llm, compiler_llm = build_optimizer_llms(args, api_key)
    executor_llm = build_executor_llm_config(args, api_key)
    llms = (topology_llm, compiler_llm, executor_llm)

    print_run_header(
        "ReMAS — MMLU-Pro topology transfer to GPQA",
        args,
        scenario_label="Domains",
        scenario_values=list(GPQA_DOMAINS),
        extra_lines=[
            ("Seed topology", TRANSFER_SEED_TOPOLOGY),
            ("Target updates", args.compilations_per_scenario - 1),
            (
                "Data split",
                f"{args.split.name} ({args.split.search_per_domain}/domain search, "
                f"{sum(args.split.heldout_counts.values())} held-out)",
            ),
            ("Search runs", args.search_repeats),
            ("Search manifest", search_path),
            ("Heldout manifest", heldout_path),
        ],
    )

    single = args.search_repeats == 1
    runs: list[dict] = []
    for run_number in range(1, args.search_repeats + 1):
        # One repeat keeps the historical flat layout; several nest under run_N,
        # each a self-contained run directory that eval_gpqa_transfer.py accepts.
        run_dir = output_dir if single else output_dir / f"run_{run_number}"
        if not single:
            print(f"\n=== search run {run_number}/{args.search_repeats} ===")
            if args.resume and (run_dir / "final_results.json").is_file():
                print(f"  already finished, reusing {run_dir.name}")
                runs.append(_collect_run(run_dir, run_number))
                continue
            if run_dir.exists() and any(run_dir.iterdir()):
                if not args.resume:
                    raise FileExistsError(
                        f"{run_dir} already exists; pass --resume to continue it."
                    )
                # Interrupted mid-search. There is no checkpoint to pick up
                # from, so keep the partial output for inspection rather than
                # deleting it, and start this repeat over.
                parked = run_dir.with_name(
                    f"{run_dir.name}.partial-"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                run_dir.rename(parked)
                print(f"  set aside partial {run_dir.name} -> {parked.name}")
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "transfer_provenance.json").write_text(
                provenance_text, encoding="utf-8"
            )
        await _run_one_search(
            args,
            run_dir,
            search_path,
            heldout_path,
            provenance,
            llms,
        )
        runs.append(_collect_run(run_dir, run_number))

    if single:
        return

    summary = _summarise_repeats(runs, args)
    summary_path = output_dir / "search_repeats_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nSearch repeats complete ({args.search_repeats} runs)")
    for domain in GPQA_DOMAINS:
        print(f"  {domain}")
        for row in summary["per_candidate"][domain]:
            values = "  ".join(f"{v:.2f}" for v in row["values"])
            print(
                f"    {row['candidate']:<4} {row['mean']:.4f} ± {row['std']:.4f}"
                f"   [{values}]"
            )
        selected = [run["domains"][domain]["selected_candidate"] for run in runs]
        print(f"    selected per run: {', '.join(str(s) for s in selected)}")
    print(f"  Summary    {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
