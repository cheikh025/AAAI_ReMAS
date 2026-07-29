#!/usr/bin/env python3
"""Build the frozen GPQA transfer-search and held-out datasets.

Protocol
--------
* Source pool: GPQA Diamond only.
* Search split: 20 Chemistry and 20 Physics questions (seed 42).
* Held-out split: every remaining Diamond Chemistry and Physics question.
* Biology is intentionally unused.
* Choice order: deterministic per Record ID and shared by every framework.

The generated JSONL files deliberately contain neither explanations nor any
other label-bearing source fields.  ``accepted_answers`` handles the handful
of official rows where an incorrect option has text identical to the correct
option; the displayed answer is then semantically indistinguishable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import zipfile
from pathlib import Path
from typing import Iterable


PROTOCOL_VERSION = "gpqa-mmlu-transfer-v2"
DOMAINS = ("Chemistry", "Physics")
UNUSED_DOMAINS = ("Biology",)
SEARCH_PER_DOMAIN = 20
SELECTION_SEED = 42
LETTERS = ("A", "B", "C", "D")

DIAMOND_MEMBER = "dataset/gpqa_diamond.csv"
DEFAULT_ARCHIVE_PASSWORD = "deserted-untie-orchid"

# Checksums of the official GPQA archive released on 2023-11-20.  These make
# independently built copies use the same source revision before comparing
# their generated manifest hashes.  Extracts of that release circulate with
# differing CSV line endings and quoting, so each accepted digest below is a
# revision verified to reproduce the pinned canonical JSONL bytes exactly; the
# generated digests remain the authority on what every framework consumes.
OFFICIAL_SHA256 = {
    "diamond": (
        "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
        "53c13d0bb87a211c46512cd5aa73fd3be9d4605db3c5ca9cfe10a05ea22d55f0",
    ),
}

REQUIRED_COLUMNS = (
    "Record ID",
    "High-level domain",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_jsonl_bytes(records: Iterable[dict]) -> bytes:
    lines = [
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in records
    ]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def _read_csv_bytes(data: bytes, source: str) -> list[dict[str, str]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source} is not UTF-8 CSV data") from exc
    # Official extracts circulate with both LF and CRLF endings, and GPQA
    # questions embed newlines inside quoted fields.  Normalizing here keeps the
    # canonical JSONL byte-identical no matter which revision was supplied.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError(f"{source} contains no GPQA records")
    missing = [column for column in REQUIRED_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")
    return rows


def _read_source(args: argparse.Namespace) -> bytes:
    if args.archive:
        archive_path = Path(args.archive).expanduser().resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f"GPQA archive not found: {archive_path}")
        password = args.archive_password.encode("utf-8")
        with zipfile.ZipFile(archive_path) as archive:
            try:
                return archive.read(DIAMOND_MEMBER, pwd=password)
            except KeyError as exc:
                raise ValueError(
                    f"{archive_path} must contain {DIAMOND_MEMBER!r}"
                ) from exc

    if not args.diamond_csv:
        raise ValueError("Provide --archive or --diamond-csv")
    return Path(args.diamond_csv).expanduser().read_bytes()


def _validate_source_hash(diamond_bytes: bytes) -> dict[str, str]:
    actual = {"diamond": _sha256_bytes(diamond_bytes)}
    mismatches = {
        name: {"accepted": list(OFFICIAL_SHA256[name]), "actual": digest}
        for name, digest in actual.items()
        if digest not in OFFICIAL_SHA256[name]
    }
    if mismatches:
        raise ValueError(
            "GPQA source checksum mismatch; this frozen cross-framework protocol "
            f"requires the pinned official archive bytes: {mismatches}"
        )
    return actual


def _require_value(row: dict[str, str], column: str) -> str:
    value = str(row.get(column, "")).strip()
    if not value:
        rid = row.get("Record ID", "<unknown>")
        raise ValueError(f"GPQA record {rid!r} has an empty {column!r}")
    return value


def _option_permutation(record_id: str) -> list[int]:
    seed_material = f"{PROTOCOL_VERSION}|choice-order|{record_id}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:16], "big")
    rng = random.Random(seed)
    permutation = list(range(4))
    rng.shuffle(permutation)
    return permutation


def _normalized_option(text: str) -> str:
    return " ".join(text.split()).casefold()


def _convert_record(row: dict[str, str], split: str) -> tuple[dict, list[int]]:
    record_id = _require_value(row, "Record ID")
    source_domain = _require_value(row, "High-level domain")
    if source_domain not in DOMAINS:
        raise ValueError(f"Unexpected transfer domain {source_domain!r} for {record_id}")

    source_options = [
        _require_value(row, "Correct Answer"),
        _require_value(row, "Incorrect Answer 1"),
        _require_value(row, "Incorrect Answer 2"),
        _require_value(row, "Incorrect Answer 3"),
    ]
    permutation = _option_permutation(record_id)
    choices = [source_options[index] for index in permutation]
    answer_index = permutation.index(0)
    correct_text = _normalized_option(source_options[0])
    accepted_answers = [
        LETTERS[index]
        for index, choice in enumerate(choices)
        if _normalized_option(choice) == correct_text
    ]
    domain = source_domain.lower()
    record = {
        "record_id": record_id,
        "domain": domain,
        "subject": domain,
        "question": _require_value(row, "Question"),
        "choices": choices,
        "formatted_choices": "\n".join(
            f"{letter}) {choice}" for letter, choice in zip(LETTERS, choices)
        ),
        "answer": LETTERS[answer_index],
        "accepted_answers": accepted_answers,
        "split": split,
    }
    return record, permutation


def build_transfer_records(
    diamond_rows: list[dict[str, str]],
    *,
    search_per_domain: int = SEARCH_PER_DOMAIN,
    selection_seed: int = SELECTION_SEED,
) -> tuple[list[dict], list[dict], dict]:
    """Return canonical search records, held-out records, and manifest metadata."""
    if search_per_domain < 1:
        raise ValueError("search_per_domain must be positive")

    diamond_by_id = {_require_value(row, "Record ID"): row for row in diamond_rows}
    if len(diamond_by_id) != len(diamond_rows):
        raise ValueError("GPQA Diamond contains duplicate Record IDs")
    source_domains = {
        _require_value(row, "High-level domain") for row in diamond_rows
    }
    unexpected_domains = source_domains - set(DOMAINS) - set(UNUSED_DOMAINS)
    if unexpected_domains:
        raise ValueError(f"Unexpected GPQA Diamond domains: {sorted(unexpected_domains)}")

    rng = random.Random(selection_seed)
    selected_rows: list[dict[str, str]] = []
    search_ids: dict[str, list[str]] = {}
    diamond_counts: dict[str, int] = {}
    domain_pools: dict[str, list[dict[str, str]]] = {}

    for domain in DOMAINS:
        pool = sorted(
            (
                row
                for row in diamond_by_id.values()
                if _require_value(row, "High-level domain") == domain
            ),
            key=lambda row: row["Record ID"],
        )
        domain_pools[domain] = pool
        diamond_counts[domain.lower()] = len(pool)
        if len(pool) < search_per_domain:
            raise ValueError(
                f"Only {len(pool)} Diamond {domain} records; "
                f"cannot select {search_per_domain}"
            )
        sampled = sorted(rng.sample(pool, search_per_domain), key=lambda row: row["Record ID"])
        selected_rows.extend(sampled)
        search_ids[domain.lower()] = [row["Record ID"] for row in sampled]

    selected_ids = {_require_value(row, "Record ID") for row in selected_rows}
    heldout_rows = [
        row
        for domain in DOMAINS
        for row in domain_pools[domain]
        if _require_value(row, "Record ID") not in selected_ids
    ]

    permutations: dict[str, list[int]] = {}
    search_records: list[dict] = []
    heldout_records: list[dict] = []
    for row in selected_rows:
        record, permutation = _convert_record(row, "search")
        search_records.append(record)
        permutations[record["record_id"]] = permutation
    for row in heldout_rows:
        record, permutation = _convert_record(row, "heldout")
        heldout_records.append(record)
        permutations[record["record_id"]] = permutation

    overlap = {record["record_id"] for record in search_records} & {
        record["record_id"] for record in heldout_records
    }
    if overlap:
        raise AssertionError(f"Search/held-out GPQA overlap: {sorted(overlap)}")

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "selection_seed": selection_seed,
        "search_per_domain": search_per_domain,
        "domains": [domain.lower() for domain in DOMAINS],
        "diamond_domain_counts": diamond_counts,
        "search_record_ids": search_ids,
        "heldout_record_ids": {
            domain.lower(): [
                record["record_id"]
                for record in heldout_records
                if record["domain"] == domain.lower()
            ]
            for domain in DOMAINS
        },
        "option_permutations": permutations,
    }
    return search_records, heldout_records, manifest


def write_transfer_data(
    output_dir: Path,
    search_records: list[dict],
    heldout_records: list[dict],
    manifest: dict,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    search_bytes = _canonical_jsonl_bytes(search_records)
    heldout_bytes = _canonical_jsonl_bytes(heldout_records)
    manifest = dict(manifest)
    manifest["generated"] = {
        "search_count": len(search_records),
        "heldout_count": len(heldout_records),
        "search_sha256": _sha256_bytes(search_bytes),
        "heldout_sha256": _sha256_bytes(heldout_bytes),
    }

    paths = {
        "search": output_dir / "gpqa_search.jsonl",
        "heldout": output_dir / "gpqa_test.jsonl",
        "manifest": output_dir / "gpqa_manifest.json",
    }
    paths["search"].write_bytes(search_bytes)
    paths["heldout"].write_bytes(heldout_bytes)
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        default=os.getenv("GPQA_DATASET_ZIP"),
        help="Official GPQA dataset.zip (or set GPQA_DATASET_ZIP)",
    )
    parser.add_argument("--diamond-csv", help="Extracted official gpqa_diamond.csv")
    parser.add_argument(
        "--archive-password",
        default=os.getenv("GPQA_ARCHIVE_PASSWORD", DEFAULT_ARCHIVE_PASSWORD),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/.ReMAS/data/gpqa_transfer").expanduser(),
    )
    parser.add_argument(
        "--search-per-domain",
        type=int,
        default=SEARCH_PER_DOMAIN,
        help=(
            "Search questions per domain. The cross-framework protocol pins "
            f"this at {SEARCH_PER_DOMAIN}; other values build an ablation split "
            "and MUST be written to a separate --output-dir, since held-out is "
            "whatever Diamond remains."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diamond_bytes = _read_source(args)
    source_hashes = _validate_source_hash(diamond_bytes)
    diamond_rows = _read_csv_bytes(diamond_bytes, "GPQA Diamond")
    search_records, heldout_records, manifest = build_transfer_records(
        diamond_rows,
        search_per_domain=args.search_per_domain,
    )
    manifest["source_sha256"] = source_hashes
    paths = write_transfer_data(
        args.output_dir.expanduser().resolve(),
        search_records,
        heldout_records,
        manifest,
    )

    print(f"Search records : {len(search_records)} ({args.search_per_domain} per domain)")
    print(f"Held-out records: {len(heldout_records)}")
    for name, path in paths.items():
        print(f"{name:8s}: {path}")
    # Printed so a non-default split can be pinned in a GPQASplitProfile.
    # write_transfer_data adds "generated" to its own copy, so read it back.
    written = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    generated = written["generated"]
    print(f"search_sha256 : {generated['search_sha256']}")
    print(f"heldout_sha256: {generated['heldout_sha256']}")
    for domain, ids in written["heldout_record_ids"].items():
        print(f"heldout {domain:<10}: {len(ids)}")


if __name__ == "__main__":
    main()
