#!/usr/bin/env python3
"""Evaluate selected GPQA workflows on the Diamond records unused by search."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.gpqa_benchmark import (
    DEFAULT_GPQA_SPLIT_PROFILE,
    GPQA_DOMAINS,
    get_gpqa_split_profile,
)
from ReMAS.core.logging_utils import configure_logging
from ReMAS.evaluate.runner import WorkflowRunner
from ReMAS.experiments.common import (
    add_common_llm_args,
    build_executor_llm_config,
    get_api_key,
    resolve_llm_args,
)
from ReMAS.experiments.gpqa_transfer import (
    TRANSFER_SEED_TOPOLOGY,
    build_provenance,
    validate_transfer_data,
)

configure_logging()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the selected ReMAS GPQA transfer workflows on GPQA Diamond."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--search-data",
        type=Path,
        default=None,
        help="Override only for relocating the exact same hashed search manifest.",
    )
    parser.add_argument(
        "--heldout-data",
        type=Path,
        default=None,
        help="Override only for relocating the exact same hashed held-out manifest.",
    )
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument(
        "--num-eval-rounds",
        type=int,
        default=1,
        help="Repeat the held-out evaluation k times and report mean/std.",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help=(
            "Stage-2 ablation: evaluate every compiled candidate c0..cN on the "
            "held-out split instead of only the selected one, so the held-out "
            "curve against refinement budget can be plotted."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    add_common_llm_args(parser)
    return parser.parse_args()


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    """Sample standard deviation, matching scripts/eval_best_workflow.py."""
    if len(values) < 2:
        return 0.0
    avg = _mean(values)
    return (sum((v - avg) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _flag_was_supplied(name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in sys.argv[1:])


def _selected_workflows(run_dir: Path, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    final = _read_json(run_dir / "final_results.json")
    member_id = final.get("best_member_id")
    if not member_id:
        raise ValueError("final_results.json has no best_member_id.")
    members = final.get("members") or []
    member = next((item for item in members if item.get("id") == member_id), None)
    if member is None:
        raise ValueError(f"Best member {member_id!r} is absent from final_results.json.")
    if member.get("topology") != TRANSFER_SEED_TOPOLOGY:
        raise ValueError("Best member does not contain the exact transferred topology.")
    if config.get("seed_topology") != TRANSFER_SEED_TOPOLOGY:
        raise ValueError("Run config does not contain the exact transferred topology.")
    if config.get("generation_limit") != 0:
        raise ValueError("Run is not refinement-only: generation_limit is not zero.")
    if config.get("compilations_per_scenario") != 3:
        raise ValueError("Run did not use c0 plus exactly two refinements.")
    if config.get("fixed_compilation_budget") is not True:
        raise ValueError("Run did not enforce its exact two-refinement budget.")

    selected: dict[str, dict[str, Any]] = {}
    for domain in GPQA_DOMAINS:
        scenario_dir = run_dir / "members" / str(member_id) / domain
        selection = _read_json(scenario_dir / "selection.json")
        expected_candidates = {"c0", "c1", "c2"}
        persisted_candidates = {
            str(item.get("candidate")) for item in selection.get("candidates", [])
        }
        if persisted_candidates != expected_candidates:
            raise ValueError(
                f"{domain} does not contain the complete c0/c1/c2 refinement chain."
            )
        if selection.get("selection_skipped") is not False:
            raise ValueError(f"{domain} refinement chain was unexpectedly skipped.")
        for expected in expected_candidates:
            expected_path = scenario_dir / "candidates" / expected / "workflow.py"
            if not expected_path.is_file():
                raise FileNotFoundError(expected_path)
        candidate = str(selection.get("selected_candidate", ""))
        if candidate not in {"c0", "c1", "c2"}:
            raise ValueError(f"Unexpected selected candidate for {domain}: {candidate!r}")
        workflow_path = scenario_dir / "candidates" / candidate / "workflow.py"
        if not workflow_path.is_file():
            raise FileNotFoundError(workflow_path)
        code = workflow_path.read_text(encoding="utf-8-sig")
        selected[domain] = {
            "member_id": member_id,
            "candidate": candidate,
            "workflow_path": str(workflow_path.resolve()),
            "workflow_code": code,
            "workflow_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        }
    return selected


def _all_candidate_workflows(
    run_dir: Path, config: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Every compiled candidate per domain, for the stage-2 iteration ablation.

    Unlike the protocol path this accepts any refinement budget, because the
    budget is exactly what the ablation varies. The remaining invariants -- the
    fixed topology, no topology evolution, an exhausted compilation budget --
    are still enforced, so this cannot silently ingest some other run.
    """
    final = _read_json(run_dir / "final_results.json")
    member_id = final.get("best_member_id")
    if not member_id:
        raise ValueError("final_results.json has no best_member_id.")
    if config.get("seed_topology") != TRANSFER_SEED_TOPOLOGY:
        raise ValueError("Run config does not contain the exact transferred topology.")
    if config.get("generation_limit") != 0:
        raise ValueError("Run is not refinement-only: generation_limit is not zero.")
    if config.get("fixed_compilation_budget") is not True:
        raise ValueError("Run did not enforce its exact refinement budget.")
    n_candidates = int(config.get("compilations_per_scenario", 0))
    if n_candidates < 1:
        raise ValueError("Run config has no usable compilations_per_scenario.")

    per_domain: dict[str, list[dict[str, Any]]] = {}
    for domain in GPQA_DOMAINS:
        scenario_dir = run_dir / "members" / str(member_id) / domain
        selection = _read_json(scenario_dir / "selection.json")
        search_by_candidate = {
            str(item.get("candidate")): item for item in selection.get("candidates", [])
        }
        entries: list[dict[str, Any]] = []
        for index in range(n_candidates):
            name = f"c{index}"
            workflow_path = scenario_dir / "candidates" / name / "workflow.py"
            if not workflow_path.is_file():
                raise FileNotFoundError(workflow_path)
            code = workflow_path.read_text(encoding="utf-8-sig")
            search_entry = search_by_candidate.get(name, {})
            entries.append(
                {
                    "member_id": member_id,
                    "candidate": name,
                    "index": index,
                    "workflow_path": str(workflow_path.resolve()),
                    "workflow_code": code,
                    "workflow_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                    # Recorded so the curve can pair each candidate's search
                    # score with its held-out score without re-reading the run.
                    "search_accuracy": search_entry.get("accuracy"),
                    "search_n_errors": search_entry.get("n_errors"),
                    "search_avg_tokens_total": search_entry.get("avg_tokens_total"),
                    "selected": str(selection.get("selected_candidate", "")) == name,
                }
            )
        per_domain[domain] = entries
    return per_domain


def _compact_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "record_id": record.get("example_id"),
        "label": record.get("label"),
        "prediction": record.get("prediction"),
        "extracted_prediction": record.get("extracted_prediction"),
        "score": record.get("score"),
        "evaluation": record.get("evaluation"),
        "error": record.get("error"),
    }


async def _evaluate_all_candidates(
    args: argparse.Namespace,
    run_dir: Path,
    benchmarks: dict[str, Any],
    runner: WorkflowRunner,
    all_candidates: dict[str, list[dict[str, Any]]],
    provenance: dict[str, str],
) -> None:
    """Score every candidate on held-out so the ablation curve can be built."""

    async def evaluate_one(domain: str, entry: dict[str, Any]) -> tuple[str, str, Any, dict[str, int]]:
        result, _records, tokens = await runner.evaluate_records(
            entry["workflow_code"],
            benchmarks[domain].get_test_data(),
            benchmarks[domain],
            domain,
        )
        return domain, entry["candidate"], result, tokens

    # candidate key -> list of one entry per round
    per_round: dict[tuple[str, str], list[dict[str, Any]]] = {
        (domain, entry["candidate"]): []
        for domain, entries in all_candidates.items()
        for entry in entries
    }
    pairs = [
        (domain, entry)
        for domain, entries in all_candidates.items()
        for entry in entries
    ]

    for round_number in range(1, args.num_eval_rounds + 1):
        evaluated = await asyncio.gather(
            *(evaluate_one(domain, entry) for domain, entry in pairs)
        )
        for domain, candidate, result, tokens in evaluated:
            units = int(result.n_scored_units or result.n_examples)
            per_round[(domain, candidate)].append(
                {
                    "round": round_number,
                    "accuracy": result.accuracy,
                    "n_questions": units,
                    "n_errors": result.n_errors,
                    "raw_tokens": tokens,
                    "avg_tokens_per_question": (
                        int(tokens.get("total", 0)) / units if units else 0.0
                    ),
                }
            )
        macro = mean(
            per_round[(domain, entry["candidate"])][-1]["accuracy"]
            for domain, entry in pairs
        )
        print(
            f"  Round {round_number}/{args.num_eval_rounds} complete "
            f"({len(pairs)} candidate evaluations, mean {macro:.4f})"
        )

    candidates_payload: dict[str, list[dict[str, Any]]] = {}
    for domain, entries in all_candidates.items():
        rows = []
        for entry in entries:
            rounds = per_round[(domain, entry["candidate"])]
            accuracies = [item["accuracy"] for item in rounds]
            token_rates = [item["avg_tokens_per_question"] for item in rounds]
            rows.append(
                {
                    "candidate": entry["candidate"],
                    "index": entry["index"],
                    "workflow_sha256": entry["workflow_sha256"],
                    "selected_by_run": entry["selected"],
                    "search_accuracy": entry["search_accuracy"],
                    "search_n_errors": entry["search_n_errors"],
                    "search_avg_tokens_total": entry["search_avg_tokens_total"],
                    "heldout_accuracy": _mean(accuracies),
                    "heldout_accuracy_std": _std(accuracies),
                    "heldout_n_questions": rounds[0]["n_questions"] if rounds else 0,
                    "avg_tokens_per_question": _mean(token_rates),
                    "avg_tokens_per_question_std": _std(token_rates),
                    "rounds": rounds,
                }
            )
        candidates_payload[domain] = rows

    payload = {
        "experiment": "mmlu_pro_to_gpqa_transfer_stage2_ablation",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "executor_model": args.executor_model,
        "llm_backend": args.llm_backend,
        "executor_base_url": args.executor_base_url,
        "executor_temperature": args.executor_temperature,
        "executor_max_tokens": args.executor_max_tokens,
        "source_topology": TRANSFER_SEED_TOPOLOGY,
        "search_manifest_sha256": provenance["search_manifest_sha256"],
        "heldout_manifest_sha256": provenance["heldout_manifest_sha256"],
        "protocol_manifest_sha256": provenance["protocol_manifest_sha256"],
        "provenance_sha256": provenance["provenance_sha256"],
        "compilations_per_scenario": len(next(iter(all_candidates.values()))),
        "n_eval_rounds": args.num_eval_rounds,
        "candidates": candidates_payload,
    }

    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else run_dir
        / "heldout_evaluation"
        / f"stage2_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("GPQA stage-2 ablation: all candidates evaluated on held-out")
    for domain in GPQA_DOMAINS:
        print(f"  {domain}")
        print("    cand   search   held-out         tokens/q")
        for row in candidates_payload[domain]:
            search = row["search_accuracy"]
            search_text = "  n/a " if search is None else f"{search:.4f}"
            mark = " *" if row["selected_by_run"] else "  "
            print(
                f"    {row['candidate']:<5}{mark} {search_text}   "
                f"{row['heldout_accuracy']:.4f} ± {row['heldout_accuracy_std']:.4f}   "
                f"{row['avg_tokens_per_question']:8.1f}"
            )
    print("    (* = candidate the run itself selected)")
    print(f"  Results    {output}")
    print("  Next       python scripts/plot_stage2_ablation.py " + str(output))


async def main() -> None:
    args = parse_args()
    if args.api_concurrency < 1:
        raise ValueError("--api-concurrency must be at least 1")
    run_dir = args.run_dir.expanduser().resolve()
    config = _read_json(run_dir / "config.json")
    saved_provenance = _read_json(run_dir / "transfer_provenance.json")
    benchmark_config = config.get("benchmark_config") or {}

    # Ablation runs use a different Diamond split; the run records which.
    split = get_gpqa_split_profile(
        benchmark_config.get("data_profile", DEFAULT_GPQA_SPLIT_PROFILE)
    )
    search_path = (
        args.search_data.expanduser().resolve()
        if args.search_data is not None
        else Path(benchmark_config["search_manifest"]).expanduser().resolve()
    )
    heldout_path = (
        args.heldout_data.expanduser().resolve()
        if args.heldout_data is not None
        else Path(benchmark_config["heldout_manifest"]).expanduser().resolve()
    )
    # A stage-2 ablation run has a different refinement budget, so it hashes
    # to a different identity. Rebuild against the run's own settings; the
    # manifest digests inside still catch data drift.
    current_provenance = build_provenance(
        search_path,
        heldout_path,
        compilations_per_scenario=int(config.get("compilations_per_scenario", 3)),
        profile=split,
    )
    for key in (
        "source_topology_sha256",
        "search_manifest_sha256",
        "heldout_manifest_sha256",
        "protocol_manifest_sha256",
        "provenance_sha256",
    ):
        if current_provenance[key] != saved_provenance.get(key):
            raise ValueError(f"Transfer provenance mismatch for {key}.")
    if saved_provenance.get("source_topology") != TRANSFER_SEED_TOPOLOGY:
        raise ValueError("Saved provenance does not contain the exact source topology.")
    if saved_provenance.get("source_topology_was_evaluated_on_target") is not False:
        raise ValueError("Saved provenance does not preserve the unscored source-topology rule.")
    for key in (
        "search_manifest_sha256",
        "heldout_manifest_sha256",
        "protocol_manifest_sha256",
        "provenance_sha256",
    ):
        if benchmark_config.get(key) != current_provenance[key]:
            raise ValueError(f"Run config provenance mismatch for {key}.")

    benchmarks = validate_transfer_data(
        search_path, heldout_path, mode="test", profile=split
    )
    if args.all_candidates:
        selected = None
        all_candidates = _all_candidate_workflows(run_dir, config)
    else:
        selected = _selected_workflows(run_dir, config)
        all_candidates = None

    backend_overridden = _flag_was_supplied("--llm-backend")
    if not backend_overridden and saved_provenance.get("llm_backend"):
        args.llm_backend = saved_provenance["llm_backend"]
    if (
        not backend_overridden
        and not _flag_was_supplied("--executor-model")
        and saved_provenance.get("executor_model")
    ):
        args.executor_model = saved_provenance["executor_model"]
    if (
        not backend_overridden
        and not _flag_was_supplied("--executor-base-url")
        and saved_provenance.get("executor_base_url")
    ):
        args.executor_base_url = saved_provenance["executor_base_url"]
    if (
        not _flag_was_supplied("--executor-temperature")
        and saved_provenance.get("executor_temperature") is not None
    ):
        args.executor_temperature = float(saved_provenance["executor_temperature"])
    if (
        not _flag_was_supplied("--executor-max-tokens")
        and saved_provenance.get("executor_max_tokens") is not None
    ):
        args.executor_max_tokens = int(saved_provenance["executor_max_tokens"])
    resolve_llm_args(args)
    executor_llm = build_executor_llm_config(args, get_api_key(args))
    runner = WorkflowRunner(
        executor_config=executor_llm,
        api_sem=asyncio.Semaphore(args.api_concurrency),
    )

    if all_candidates is not None:
        await _evaluate_all_candidates(
            args, run_dir, benchmarks, runner, all_candidates, current_provenance
        )
        return

    assert selected is not None

    async def evaluate_domain(domain: str) -> tuple[str, Any, list[dict], dict[str, int]]:
        dataset = benchmarks[domain].get_test_data()
        result, records, tokens = await runner.evaluate_records(
            selected[domain]["workflow_code"],
            dataset,
            benchmarks[domain],
            domain,
        )
        return domain, result, records, tokens

    # The selected workflows are fixed; repeated rounds resample only executor
    # stochasticity, mirroring --num-eval-rounds in scripts/eval_best_workflow.py.
    rounds: list[dict[str, Any]] = []
    for round_number in range(1, args.num_eval_rounds + 1):
        evaluated = await asyncio.gather(
            *(evaluate_domain(domain) for domain in GPQA_DOMAINS)
        )
        domain_payload: dict[str, Any] = {}
        total_units = 0
        combined_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total": 0}
        for domain, result, records, tokens in evaluated:
            scored_units = int(result.n_scored_units or result.n_examples)
            total_units += scored_units
            for key in combined_tokens:
                combined_tokens[key] += int(tokens.get(key, 0))
            domain_payload[domain] = {
                "member_id": selected[domain]["member_id"],
                "selected_candidate": selected[domain]["candidate"],
                "workflow_path": selected[domain]["workflow_path"],
                "workflow_sha256": selected[domain]["workflow_sha256"],
                "result": result.model_dump(),
                "raw_tokens": tokens,
                "records": [_compact_record(record) for record in records],
            }
        round_macro = mean(
            domain_payload[domain]["result"]["accuracy"] for domain in GPQA_DOMAINS
        )
        round_avg_tokens = (
            combined_tokens["total"] / total_units if total_units else 0.0
        )
        rounds.append(
            {
                "round": round_number,
                "macro_accuracy": round_macro,
                "n_questions": total_units,
                "raw_tokens": combined_tokens,
                "avg_tokens_per_question": round_avg_tokens,
                "domains": domain_payload,
            }
        )
        prefix = (
            f"  Round {round_number}/{args.num_eval_rounds}"
            if args.num_eval_rounds > 1
            else "  Macro"
        )
        print(
            f"{prefix}: {round_macro:.4f}  "
            + "  ".join(
                f"{domain}={domain_payload[domain]['result']['accuracy']:.4f}"
                for domain in GPQA_DOMAINS
            )
            + f"  avg_tokens/question={round_avg_tokens:.1f}"
        )

    macro_values = [item["macro_accuracy"] for item in rounds]
    token_values = [item["avg_tokens_per_question"] for item in rounds]
    macro_accuracy = _mean(macro_values)
    macro_std = _std(macro_values)
    macro_stderr = macro_std / (len(macro_values) ** 0.5) if macro_values else 0.0
    per_domain_stats = {
        domain: {
            "mean": _mean(
                [item["domains"][domain]["result"]["accuracy"] for item in rounds]
            ),
            "std": _std(
                [item["domains"][domain]["result"]["accuracy"] for item in rounds]
            ),
        }
        for domain in GPQA_DOMAINS
    }
    # The last round supplies the representative per-record payload.
    domain_payload = rounds[-1]["domains"]
    total_units = rounds[-1]["n_questions"]
    combined_tokens = rounds[-1]["raw_tokens"]
    payload = {
        "experiment": "mmlu_pro_to_gpqa_transfer_heldout",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "executor_model": args.executor_model,
        "llm_backend": args.llm_backend,
        "executor_base_url": args.executor_base_url,
        "executor_temperature": args.executor_temperature,
        "executor_max_tokens": args.executor_max_tokens,
        "source_topology": TRANSFER_SEED_TOPOLOGY,
        "search_manifest_sha256": current_provenance["search_manifest_sha256"],
        "heldout_manifest_sha256": current_provenance["heldout_manifest_sha256"],
        "protocol_manifest_sha256": current_provenance["protocol_manifest_sha256"],
        "provenance_sha256": current_provenance["provenance_sha256"],
        "macro_accuracy": macro_accuracy,
        "macro_accuracy_std": macro_std,
        "macro_accuracy_stderr": macro_stderr,
        "per_domain_accuracy": per_domain_stats,
        "n_eval_rounds": args.num_eval_rounds,
        "avg_tokens_per_question": _mean(token_values),
        "avg_tokens_per_question_std": _std(token_values),
        "rounds": [
            {key: value for key, value in item.items() if key != "domains"}
            for item in rounds
        ],
        "n_questions": total_units,
        "raw_tokens": combined_tokens,
        "domains": domain_payload,
    }

    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else run_dir
        / "heldout_evaluation"
        / f"gpqa_diamond_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("GPQA Diamond held-out evaluation complete")
    for domain in GPQA_DOMAINS:
        stats = per_domain_stats[domain]
        print(
            f"  {domain:<10} {stats['mean']:.4f} ± {stats['std']:.4f} "
            f"({domain_payload[domain]['result']['n_scored_units']} questions; "
            f"{domain_payload[domain]['selected_candidate']})"
        )
    print(
        f"  Macro      {macro_accuracy:.4f} ± {macro_std:.4f} "
        f"(stderr={macro_stderr:.4f}, rounds={args.num_eval_rounds})"
    )
    print(f"  Questions  {total_units}")
    print(
        "  Avg tokens/question "
        f"{_mean(token_values):.1f} ± {_std(token_values):.1f}"
    )
    print(
        "  Tokens     "
        f"prompt={combined_tokens['prompt_tokens']} "
        f"completion={combined_tokens['completion_tokens']} "
        f"total={combined_tokens['total']}"
    )
    print(f"  Results    {output}")


if __name__ == "__main__":
    asyncio.run(main())
