"""Shared invariants for the MMLU-Pro -> GPQA topology-transfer experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ReMAS.benchmark.gpqa_benchmark import (
    DEFAULT_GPQA_SPLIT_PROFILE,
    GPQA_DOMAINS,
    GPQA_HELDOUT_COUNTS,
    GPQABenchmark,
    GPQASplitProfile,
    get_gpqa_split_profile,
    sha256_file,
    validate_gpqa_transfer_manifest,
)

TRANSFER_SEED_TOPOLOGY = "seq(loop(node(N1,cot), n=2), node(N2,predict))"
SEARCH_QUESTIONS_PER_DOMAIN = 20
TRANSFER_COMPILATIONS_PER_SCENARIO = 3  # c0 + refinements c1 and c2
TRANSFER_GENERATION_LIMIT = 0

DOMAIN_DESCRIPTIONS = {
    "Chemistry": (
        "Expert-level four-option multiple-choice questions in chemistry. "
        "Reason using the supplied question and choices, and return one final "
        "answer letter from A through D."
    ),
    "Physics": (
        "Expert-level four-option multiple-choice questions in physics. "
        "Reason using the supplied question and choices, and return one final "
        "answer letter from A through D."
    ),
}


def combined_provenance_hash(payload: dict[str, Any]) -> str:
    # File locations are recorded for convenience but are not part of the
    # experiment identity.  This lets a completed run be copied to another
    # machine and evaluated against byte-identical relocated manifests.
    location_keys = {
        "search_manifest",
        "heldout_manifest",
        "protocol_manifest",
    }
    stable_payload = {
        key: value for key, value in payload.items() if key not in location_keys
    }
    encoded = json.dumps(
        stable_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_provenance(
    search_path: Path,
    heldout_path: Path,
    *,
    compilations_per_scenario: int = TRANSFER_COMPILATIONS_PER_SCENARIO,
    profile: str | GPQASplitProfile = DEFAULT_GPQA_SPLIT_PROFILE,
) -> dict[str, Any]:
    """Describe the transfer experiment's identity.

    The refinement budget feeds the identity hash, because a run with a
    different search budget is a different experiment even when the data split
    is byte-identical. ``profile`` selects the data split itself, and likewise
    feeds the hash.
    """
    split = get_gpqa_split_profile(profile)
    protocol_manifest = search_path.resolve().parent / "gpqa_manifest.json"
    identity = {
        "source_benchmark": "MMLU-Pro",
        "target_benchmark": "GPQA",
        "source_artifact_type": "topology_dsl_only",
        "source_topology": TRANSFER_SEED_TOPOLOGY,
        "source_topology_sha256": hashlib.sha256(
            TRANSFER_SEED_TOPOLOGY.encode("utf-8")
        ).hexdigest(),
        "source_topology_was_evaluated_on_target": False,
        "source_scores_or_workflows_imported": False,
        "search_manifest_sha256": sha256_file(search_path),
        "heldout_manifest_sha256": sha256_file(heldout_path),
        "protocol_manifest_sha256": sha256_file(protocol_manifest),
        "domains": list(GPQA_DOMAINS),
        "search_questions_per_domain": split.search_per_domain,
        "heldout_questions_per_domain": dict(split.heldout_counts),
        "topology_generations": TRANSFER_GENERATION_LIMIT,
        "compilations_per_scenario": compilations_per_scenario,
        "target_refinement_updates": compilations_per_scenario - 1,
        "fixed_compilation_budget": True,
    }
    return {
        **identity,
        "search_manifest": str(search_path.resolve()),
        "heldout_manifest": str(heldout_path.resolve()),
        "protocol_manifest": str(protocol_manifest),
        "provenance_sha256": combined_provenance_hash(identity),
    }


def validate_transfer_data(
    search_path: Path,
    heldout_path: Path,
    *,
    mode: str,
    profile: str | GPQASplitProfile = DEFAULT_GPQA_SPLIT_PROFILE,
) -> dict[str, GPQABenchmark]:
    """Validate frozen data, then expose only one split to runtime benchmarks."""
    if mode not in {"dev", "test"}:
        raise ValueError("GPQA transfer runtime mode must be 'dev' or 'test'.")
    split = get_gpqa_split_profile(profile)
    validate_gpqa_transfer_manifest(search_path, heldout_path, profile=split)
    benchmarks: dict[str, GPQABenchmark] = {}
    for domain in GPQA_DOMAINS:
        benchmark = GPQABenchmark(
            search_path=search_path,
            heldout_path=heldout_path,
            domain=domain,
            mode=mode,
        )
        if mode == "dev" and len(benchmark.get_dev_data()) != split.search_per_domain:
            raise ValueError(
                f"GPQA {domain} search manifest must contain exactly "
                f"{split.search_per_domain} records."
            )
        if mode == "test" and len(benchmark.get_test_data()) != split.heldout_counts[domain]:
            raise ValueError(
                f"GPQA {domain} held-out manifest must contain the remaining "
                f"{split.heldout_counts[domain]} Diamond records after search."
            )
        benchmarks[domain] = benchmark
    return benchmarks


def build_scenarios(
    benchmarks: dict[str, GPQABenchmark],
) -> list[dict[str, Any]]:
    return [
        {
            "id": domain,
            "description": DOMAIN_DESCRIPTIONS[domain],
            "input_fields": "question, formatted_choices",
            "output_fields": "answer",
            "search_mode": "dev",
            "benchmark": benchmarks[domain],
        }
        for domain in GPQA_DOMAINS
    ]


def require_fresh_output_dir(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(
            f"Transfer output must be a fresh empty directory; refusing to reuse {path}"
        )
