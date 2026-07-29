"""GPQA transfer benchmark backed by canonical shared JSONL manifests.

The loader deliberately does not sample, shuffle, or re-label choices.  Dataset
construction is shared by the transfer experiment's three frameworks; ReMAS
only validates and consumes those frozen records.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .benchmark import Benchmark

logger = logging.getLogger(__name__)

GPQA_DOMAINS = ("Chemistry", "Physics")
GPQA_PROTOCOL_VERSION = "gpqa-mmlu-transfer-v2"
GPQA_DIAMOND_COUNTS = {"Chemistry": 93, "Physics": 86}
# Accepted digests for the official 2023-11-20 Diamond CSV.  Extracts of that
# release circulate with differing line endings and quoting; every digest here
# is verified to reproduce the canonical JSONL bytes pinned below.
CANONICAL_GPQA_DIAMOND_SOURCE_SHA256 = (
    "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
    "53c13d0bb87a211c46512cd5aa73fd3be9d4605db3c5ca9cfe10a05ea22d55f0",
)


@dataclass(frozen=True)
class GPQASplitProfile:
    """A byte-pinned search/held-out partition of GPQA Diamond.

    Diamond has 179 Chemistry+Physics questions in total. Each profile
    pins its own JSONL digests and data directory.
    """

    name: str
    search_per_domain: int
    heldout_counts: dict[str, int]
    search_sha256: str
    heldout_sha256: str
    data_dir: Path

    @property
    def search_counts(self) -> dict[str, int]:
        return {domain: self.search_per_domain for domain in GPQA_DOMAINS}

    @property
    def search_path(self) -> Path:
        return self.data_dir / "gpqa_search.jsonl"

    @property
    def heldout_path(self) -> Path:
        return self.data_dir / "gpqa_test.jsonl"


GPQA_SPLIT_PROFILES: dict[str, GPQASplitProfile] = {
    "v2": GPQASplitProfile(
        name="v2",
        search_per_domain=20,
        heldout_counts={"Chemistry": 73, "Physics": 66},
        search_sha256="3828818ef670e4037e85f02ceea9ac62030744fee8b654cb5a5d2023cf910288",
        heldout_sha256="984ae58c21d81ed5d71ef85b19d4654559f7a73f7942d4db38c15100d03912aa",
        data_dir=Path(os.path.expanduser("~/.ReMAS/data/gpqa_transfer")),
    ),
    # Stage-2 ablation split: 50 search questions per domain, leaving only 79
    # held-out. Larger search set, noisier held-out estimate.
    "ablation50": GPQASplitProfile(
        name="ablation50",
        search_per_domain=50,
        heldout_counts={"Chemistry": 43, "Physics": 36},
        search_sha256="1e52dc84fdd1d527a9f07d194791197f60b52f7d9c7dcf4670c4623a61ea8bdc",
        heldout_sha256="cee141944750cbfb797052fca5c238999831176313dd62a96c0b6d8d22f5f55d",
        data_dir=Path(os.path.expanduser("~/.ReMAS/data/gpqa_transfer_50")),
    ),
}
DEFAULT_GPQA_SPLIT_PROFILE = "v2"


def get_gpqa_split_profile(name: str | GPQASplitProfile) -> GPQASplitProfile:
    if isinstance(name, GPQASplitProfile):
        return name
    try:
        return GPQA_SPLIT_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"Unknown GPQA split profile {name!r}; "
            f"expected one of {sorted(GPQA_SPLIT_PROFILES)}"
        ) from None


_V2 = GPQA_SPLIT_PROFILES["v2"]
# Retained so existing imports keep resolving to the pinned protocol split.
GPQA_SEARCH_COUNTS = _V2.search_counts
GPQA_HELDOUT_COUNTS = _V2.heldout_counts
CANONICAL_GPQA_SEARCH_SHA256 = _V2.search_sha256
CANONICAL_GPQA_HELDOUT_SHA256 = _V2.heldout_sha256
DEFAULT_GPQA_TRANSFER_DIR = _V2.data_dir
DEFAULT_GPQA_SEARCH_PATH = _V2.search_path
DEFAULT_GPQA_HELDOUT_PATH = _V2.heldout_path

_REQUIRED_FIELDS = {
    "record_id",
    "domain",
    "subject",
    "split",
    "question",
    "choices",
    "formatted_choices",
    "answer",
    "accepted_answers",
}
_LETTERS = frozenset("ABCD")
_DOMAIN_BY_CASEFOLD = {domain.casefold(): domain for domain in GPQA_DOMAINS}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of the exact manifest bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_domain(value: Any) -> str:
    domain = str(value).strip()
    canonical = _DOMAIN_BY_CASEFOLD.get(domain.casefold())
    if canonical is None:
        raise ValueError(
            f"Unsupported GPQA transfer domain {value!r}; expected one of {GPQA_DOMAINS}."
        )
    return canonical


def _direct_letter(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    if text in _LETTERS:
        return text
    match = re.fullmatch(r"(?:ANSWER|OPTION|CHOICE)\s*:?\s*\(?([A-D])\)?[.!]?", text)
    return match.group(1) if match else None


def _accepted_letters(label: Any) -> set[str]:
    if isinstance(label, dict):
        raw: Iterable[Any] = [label.get("answer"), *(label.get("accepted_answers") or [])]
    elif isinstance(label, (list, tuple, set, frozenset)):
        raw = label
    else:
        raw = [label]
    return {letter for value in raw if (letter := _direct_letter(value)) is not None}


class GPQABenchmark(Benchmark):
    """Canonical disjoint GPQA Diamond search/held-out multiple-choice benchmark."""

    def __init__(
        self,
        search_path: str | Path | None = None,
        heldout_path: str | Path | None = None,
        domain: str | None = None,
        mode: str = "all",
        **kwargs: Any,
    ) -> None:
        self.search_path = Path(search_path or DEFAULT_GPQA_SEARCH_PATH).expanduser()
        self.heldout_path = Path(heldout_path or DEFAULT_GPQA_HELDOUT_PATH).expanduser()
        self.domain_filter = _canonical_domain(domain) if domain is not None else None
        super().__init__(
            name=type(self).__name__,
            path=str(self.search_path.parent),
            mode=mode,
            **kwargs,
        )
        if self.domain_filter:
            self.name = f"{self.name}_{self.domain_filter.casefold()}"

    @staticmethod
    def extract_answer(text: Any) -> str | None:
        return GPQABenchmark.extract_answer_letter(text)

    @staticmethod
    def extract_answer_letter(text: Any) -> str | None:
        """Extract an explicit A-D final answer without guessing from prose."""
        if text is None:
            return None
        value = str(text).strip()
        if not value:
            return None

        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            for key in ("answer", "final_answer", "response", "choice", "Answer"):
                if key in parsed:
                    extracted = GPQABenchmark.extract_answer_letter(parsed[key])
                    if extracted is not None:
                        return extracted

        direct = _direct_letter(value)
        if direct is not None:
            return direct

        patterns = (
            r"\bfinal\s+answer\s*(?:is|:)\s*\(?([A-D])\)?\b",
            r"\banswer\s*(?:is|:)\s*\(?([A-D])\)?\b",
            r"\b(?:option|choice)\s*:?\s*\(?([A-D])\)?\b",
            r"\\boxed\{\s*([A-D])\s*\}",
        )
        for pattern in patterns:
            matches = list(re.finditer(pattern, value, flags=re.IGNORECASE))
            if matches:
                return matches[-1].group(1).upper()

        # A bare letter on the final non-empty line is a common workflow output.
        for line in reversed(value.splitlines()):
            stripped = line.strip().strip("*`_ ")
            if not stripped:
                continue
            direct = _direct_letter(stripped.strip('()."\''))
            if direct is not None:
                return direct
            # "A) <option text>" — the shape the presented choice list invites,
            # and the most common way a model restates its pick.
            labelled = re.match(r"^[\"'`*]*\(?([A-Da-d])[)\.\:\]]\s+\S", stripped)
            return labelled.group(1).upper() if labelled else None
        return None

    @staticmethod
    def _read_jsonl(
        path: Path,
        split_name: str,
        expected_split: str,
    ) -> list[dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Canonical GPQA {split_name} manifest not found: {path}"
            )

        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path} at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{line_number} must contain a JSON object.")
                missing = sorted(_REQUIRED_FIELDS - set(record))
                extra = sorted(set(record) - _REQUIRED_FIELDS)
                if missing or extra:
                    raise ValueError(
                        f"{path}:{line_number} does not match the canonical record schema: "
                        f"missing={missing}, extra={extra}"
                    )

                if not isinstance(record["record_id"], str):
                    raise ValueError(f"{path}:{line_number} record_id must be a string.")
                record_id = record["record_id"].strip()
                if not record_id:
                    raise ValueError(f"{path}:{line_number} has an empty record_id.")
                if record_id in seen:
                    raise ValueError(f"Duplicate GPQA record_id {record_id!r} in {path}.")
                seen.add(record_id)

                for field in ("domain", "subject", "split", "question", "formatted_choices"):
                    if not isinstance(record[field], str):
                        raise ValueError(f"{path}:{line_number} {field} must be a string.")
                domain = _canonical_domain(record["domain"])
                subject = record["subject"].strip()
                split = record["split"].strip()
                question = record["question"].strip()
                choices = record["choices"]
                formatted_choices = record["formatted_choices"]
                if not question:
                    raise ValueError(f"{path}:{line_number} has an empty question.")
                if not subject:
                    raise ValueError(f"{path}:{line_number} has an empty subject.")
                if subject != domain.casefold():
                    raise ValueError(
                        f"{path}:{line_number} subject must equal the lowercase domain."
                    )
                if split != expected_split:
                    raise ValueError(
                        f"{path}:{line_number} split must be {expected_split!r}; "
                        f"found {split!r}."
                    )
                if not isinstance(choices, list) or len(choices) != 4:
                    raise ValueError(f"{path}:{line_number} must contain exactly four choices.")
                if not all(isinstance(choice, str) and choice.strip() for choice in choices):
                    raise ValueError(
                        f"{path}:{line_number} choices must be non-empty strings."
                    )
                if not formatted_choices:
                    raise ValueError(f"{path}:{line_number} has empty formatted_choices.")
                expected_formatted = "\n".join(
                    f"{letter}) {choice}"
                    for letter, choice in zip("ABCD", choices)
                )
                if formatted_choices != expected_formatted:
                    raise ValueError(
                        f"{path}:{line_number} formatted_choices does not exactly match choices."
                    )

                answer = record["answer"]
                accepted_raw = record["accepted_answers"]
                if not isinstance(answer, str) or answer not in _LETTERS:
                    raise ValueError(f"{path}:{line_number} answer must be one of A-D.")
                if (
                    not isinstance(accepted_raw, list)
                    or not accepted_raw
                    or any(
                        not isinstance(value, str) or value not in _LETTERS
                        for value in accepted_raw
                    )
                    or len(set(accepted_raw)) != len(accepted_raw)
                ):
                    raise ValueError(
                        f"{path}:{line_number} accepted_answers must be a non-empty "
                        "list of unique A-D letters."
                    )
                if answer not in accepted_raw:
                    raise ValueError(
                        f"{path}:{line_number} accepted_answers must include answer."
                    )

                # Preserve the shared manifest's choice order and formatting.
                records.append(
                    {
                        **record,
                        "record_id": record_id,
                        "domain": domain,
                        "subject": subject,
                        "split": split,
                        "question": question,
                        "choices": list(choices),
                        "formatted_choices": formatted_choices,
                        "answer": answer,
                        "accepted_answers": list(accepted_raw),
                    }
                )
        if not records:
            raise ValueError(f"Canonical GPQA {split_name} manifest is empty: {path}")
        return records

    def _load_data(self) -> None:
        search: list[dict[str, Any]] = []
        heldout: list[dict[str, Any]] = []
        if self.mode in ("dev", "all"):
            search = self._read_jsonl(self.search_path, "search", "search")
        if self.mode in ("test", "all"):
            heldout = self._read_jsonl(self.heldout_path, "held-out", "heldout")

        overlap = {row["record_id"] for row in search} & {
            row["record_id"] for row in heldout
        }
        if overlap:
            preview = sorted(overlap)[:5]
            raise ValueError(
                "GPQA search/held-out leakage: manifests share record IDs "
                f"{preview}{' ...' if len(overlap) > 5 else ''}."
            )

        if self.domain_filter is not None:
            search = [row for row in search if row["domain"] == self.domain_filter]
            heldout = [row for row in heldout if row["domain"] == self.domain_filter]
        self._dev_data = search if self.mode in ("dev", "all") else None
        self._test_data = heldout if self.mode in ("test", "all") else None
        logger.info(
            "GPQA %s loaded: search=%d heldout=%d",
            self.domain_filter or "Chemistry+Physics",
            len(search),
            len(heldout),
        )

    def _get_id(self, example: Any) -> str:
        return str(example["record_id"])

    def _get_label(self, example: Any) -> dict[str, Any]:
        return {
            "answer": example["answer"],
            "accepted_answers": list(example.get("accepted_answers") or []),
        }

    def get_input_keys(self) -> list[str]:
        return ["question", "formatted_choices"]

    def get_output_keys(self) -> list[str]:
        return ["answer"]

    def evaluate(self, prediction: Any, label: Any) -> dict[str, Any]:
        predicted = self.extract_answer_letter(prediction)
        accepted = _accepted_letters(label)
        correct = predicted is not None and predicted in accepted
        return {
            "accuracy": 1.0 if correct else 0.0,
            "predicted_answer": predicted,
            "accepted_answers": sorted(accepted),
        }

    def format_example_for_grounding(self, example: dict) -> str:
        return (
            f"  question: {example['question']}\n"
            f"  formatted_choices: {example['formatted_choices']}\n"
            f"  GROUND TRUTH FINAL ANSWER: {example['answer']}"
        )


class ChemistryGPQABenchmark(GPQABenchmark):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, domain="Chemistry", **kwargs)


class PhysicsGPQABenchmark(GPQABenchmark):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, domain="Physics", **kwargs)


def validate_gpqa_transfer_manifest(
    search_path: str | Path,
    heldout_path: str | Path,
    *,
    profile: str | GPQASplitProfile = DEFAULT_GPQA_SPLIT_PROFILE,
) -> dict[str, Any]:
    """Validate the protocol manifest and exact JSONL bytes for one split."""
    split = get_gpqa_split_profile(profile)
    search = Path(search_path).expanduser().resolve()
    heldout = Path(heldout_path).expanduser().resolve()
    if search.parent != heldout.parent:
        raise ValueError(
            "Canonical GPQA search and held-out files must share one directory."
        )
    manifest_path = search.parent / "gpqa_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical GPQA protocol manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must contain a JSON object.")

    required_root = {
        "protocol_version",
        "selection_seed",
        "search_per_domain",
        "domains",
        "diamond_domain_counts",
        "search_record_ids",
        "heldout_record_ids",
        "option_permutations",
        "source_sha256",
        "generated",
    }
    if set(manifest) != required_root:
        raise ValueError(
            "gpqa_manifest.json root keys do not match the canonical protocol: "
            f"missing={sorted(required_root - set(manifest))}, "
            f"extra={sorted(set(manifest) - required_root)}"
        )
    if manifest["protocol_version"] != GPQA_PROTOCOL_VERSION:
        raise ValueError("Unsupported GPQA transfer protocol_version.")
    if manifest["selection_seed"] != 42:
        raise ValueError("Canonical GPQA selection_seed must be 42.")
    if manifest["search_per_domain"] != split.search_per_domain:
        raise ValueError(
            f"GPQA search_per_domain must be {split.search_per_domain} "
            f"for split profile {split.name!r}."
        )
    if manifest["domains"] != ["chemistry", "physics"]:
        raise ValueError("Canonical GPQA domains must be ['chemistry', 'physics'].")

    expected_diamond_counts = {
        domain.casefold(): count for domain, count in GPQA_DIAMOND_COUNTS.items()
    }
    if manifest["diamond_domain_counts"] != expected_diamond_counts:
        raise ValueError("GPQA Diamond domain counts do not match protocol.")

    source_hashes = manifest["source_sha256"]
    if not isinstance(source_hashes, dict) or set(source_hashes) != {"diamond"}:
        raise ValueError("source_sha256 must contain exactly 'diamond'.")
    if not all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in source_hashes.values()
    ):
        raise ValueError("source_sha256 values must be lowercase SHA-256 digests.")
    if source_hashes["diamond"] not in CANONICAL_GPQA_DIAMOND_SOURCE_SHA256:
        raise ValueError("GPQA source CSV hashes do not match the official archive bytes.")

    search_records = GPQABenchmark._read_jsonl(search, "search", "search")
    heldout_records = GPQABenchmark._read_jsonl(heldout, "held-out", "heldout")
    search_ids = [record["record_id"] for record in search_records]
    heldout_ids = [record["record_id"] for record in heldout_records]
    if set(search_ids) & set(heldout_ids):
        raise ValueError("GPQA search and held-out JSONLs contain overlapping record IDs.")

    expected_search_ids = {
        domain.casefold(): [
            record["record_id"] for record in search_records if record["domain"] == domain
        ]
        for domain in GPQA_DOMAINS
    }
    expected_heldout_ids = {
        domain.casefold(): [
            record["record_id"] for record in heldout_records if record["domain"] == domain
        ]
        for domain in GPQA_DOMAINS
    }
    if manifest["search_record_ids"] != expected_search_ids:
        raise ValueError("Manifest search_record_ids do not match JSONL IDs/order/domains.")
    if manifest["heldout_record_ids"] != expected_heldout_ids:
        raise ValueError("Manifest heldout_record_ids do not match JSONL IDs/order/domains.")
    for domain in GPQA_DOMAINS:
        if len(expected_search_ids[domain.casefold()]) != split.search_counts[domain]:
            raise ValueError(f"Canonical GPQA {domain} search count is incorrect.")
        if len(expected_heldout_ids[domain.casefold()]) != split.heldout_counts[domain]:
            raise ValueError(f"Canonical GPQA {domain} held-out count is incorrect.")
        if (
            len(expected_search_ids[domain.casefold()])
            + len(expected_heldout_ids[domain.casefold()])
            != GPQA_DIAMOND_COUNTS[domain]
        ):
            raise ValueError(
                f"Canonical GPQA {domain} splits do not partition Diamond."
            )

    permutations = manifest["option_permutations"]
    all_ids = search_ids + heldout_ids
    if not isinstance(permutations, dict) or set(permutations) != set(all_ids):
        raise ValueError("option_permutations keys must exactly match all JSONL record IDs.")
    for record_id, permutation in permutations.items():
        if (
            not isinstance(permutation, list)
            or len(permutation) != 4
            or sorted(permutation) != [0, 1, 2, 3]
        ):
            raise ValueError(f"Invalid option permutation for GPQA record {record_id!r}.")

    actual_search_hash = sha256_file(search)
    actual_heldout_hash = sha256_file(heldout)
    generated = manifest["generated"]
    expected_generated_keys = {
        "search_count",
        "heldout_count",
        "search_sha256",
        "heldout_sha256",
    }
    if not isinstance(generated, dict) or set(generated) != expected_generated_keys:
        raise ValueError("Manifest generated section has non-canonical keys.")
    if generated["search_count"] != len(search_records):
        raise ValueError("Manifest generated.search_count does not match JSONL.")
    if generated["heldout_count"] != len(heldout_records):
        raise ValueError("Manifest generated.heldout_count does not match JSONL.")
    if generated["search_sha256"] != actual_search_hash:
        raise ValueError("Manifest generated.search_sha256 does not match JSONL bytes.")
    if generated["heldout_sha256"] != actual_heldout_hash:
        raise ValueError("Manifest generated.heldout_sha256 does not match JSONL bytes.")
    if actual_search_hash != split.search_sha256:
        raise ValueError(
            f"Search JSONL does not match the pinned bytes for split {split.name!r}."
        )
    if actual_heldout_hash != split.heldout_sha256:
        raise ValueError(
            f"Held-out JSONL does not match the pinned bytes for split {split.name!r}."
        )
    return manifest
