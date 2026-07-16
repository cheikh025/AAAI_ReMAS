#!/usr/bin/env python3
"""Download the complete official Mind2Web training data and ranking cache."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.mind2web_benchmark import (
    MIND2WEB_DATASET_ID,
    MIND2WEB_DATASET_REVISION,
    MIND2WEB_TRAIN_TASKS,
)


SCORE_FILE = "scores_all_data.pkl"
SCORE_SIZE = 245_190_981
SCORE_SHA256 = "884c97cd9ae0544485d21ea39e0d46422aee0291969a7324e56df3a84466dbd7"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the complete official Mind2Web train split and saved "
            "candidate-ranking cache required by the ReMAS experiment."
        )
    )
    parser.add_argument(
        "--mind2web-data-dir",
        default="~/.ReMAS/data/mind2web",
        help="Destination directory (default: ~/.ReMAS/data/mind2web).",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_file_is_valid(path: Path) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == SCORE_SIZE
        and sha256(path) == SCORE_SHA256
    )


def main() -> None:
    args = parse_args()
    data_dir = Path(args.mind2web_data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "The datasets and huggingface_hub packages are required."
        ) from exc

    print("Preparing the complete official Mind2Web training data.")
    print("Source size: about 5.93 GB of train shards plus the 245 MB ranking file.")
    print("Hugging Face cache preparation requires additional temporary/disk space.")
    print("The official test archive and model weights will not be downloaded.")
    print()

    score_path = data_dir / SCORE_FILE
    if score_file_is_valid(score_path):
        print(f"Ranking cache already verified: {score_path}")
    else:
        print(f"Downloading official ranking cache: {SCORE_FILE}")
        downloaded = Path(
            hf_hub_download(
                repo_id=MIND2WEB_DATASET_ID,
                repo_type="dataset",
                filename=SCORE_FILE,
                revision=MIND2WEB_DATASET_REVISION,
                local_dir=data_dir,
                force_download=score_path.exists(),
            )
        )
        if not score_file_is_valid(downloaded):
            raise RuntimeError(f"Downloaded ranking file failed verification: {downloaded}")
        print(f"Ranking cache verified: {downloaded}")

    cache_dir = data_dir / "cache"
    print()
    print(f"Downloading and preparing the full official train split in: {cache_dir}")
    train = load_dataset(
        MIND2WEB_DATASET_ID,
        split="train",
        cache_dir=str(cache_dir),
        revision=MIND2WEB_DATASET_REVISION,
    )
    if len(train) != MIND2WEB_TRAIN_TASKS:
        raise RuntimeError(
            f"Expected {MIND2WEB_TRAIN_TASKS} train tasks, but loaded {len(train)}."
        )

    print()
    print(f"Full Mind2Web training data is ready: {len(train)} tasks.")
    print("Next command:")
    print("  python scripts\\experiment_mind2web.py")


if __name__ == "__main__":
    main()
