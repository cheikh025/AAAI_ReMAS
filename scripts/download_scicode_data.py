#!/usr/bin/env python3
"""Download and validate SciCode's official numeric test-target file only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import h5py


# The official SciCode README links this public Google Drive folder:
# https://drive.google.com/drive/folders/1W5GZW6_bdiDAiipuFMqdUhvUaHIj6-pR
# It contains one file, test_data.h5, at the ID below.
SCICODE_TEST_DATA_FILE_ID = "17G_k65N_6yFFZ2O-jQH00Lh6iaw3z-AW"
SCICODE_TEST_DATA_FILENAME = "test_data.h5"
SKIPPED_STEPS = {"13.6", "62.1", "76.3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download only the official SciCode test_data.h5 file."
    )
    parser.add_argument(
        "--output",
        default=f"~/.ReMAS/data/scicode/{SCICODE_TEST_DATA_FILENAME}",
        help="Destination file (default: ~/.ReMAS/data/scicode/test_data.h5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download and replace the destination even if a valid file exists.",
    )
    return parser.parse_args()


def expected_test_paths(data_dir: Path) -> list[str]:
    """Use local problem JSONLs for a thorough H5 completeness check when present."""

    paths: list[str] = []
    for filename in ("problems_dev.jsonl", "problems_test.jsonl"):
        jsonl_path = data_dir / filename
        if not jsonl_path.is_file():
            continue
        with jsonl_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                problem: dict[str, Any] = json.loads(line)
                for step in problem.get("sub_steps", []):
                    step_id = str(step.get("step_number"))
                    if step_id in SKIPPED_STEPS:
                        continue
                    for test_index, _ in enumerate(step.get("test_cases") or [], 1):
                        paths.append(f"{step_id}/test{test_index}")
    return paths


def validate_h5(path: Path, data_dir: Path) -> tuple[int, int]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Downloaded file is missing or empty: {path}")
    if not h5py.is_hdf5(path):
        raise ValueError(f"Downloaded file is not valid HDF5 data: {path}")

    expected = expected_test_paths(data_dir)
    with h5py.File(path, "r") as handle:
        root_groups = len(handle.keys())
        if root_groups == 0:
            raise ValueError(f"Downloaded HDF5 file contains no SciCode groups: {path}")
        missing = [group_path for group_path in expected if group_path not in handle]

    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise ValueError(
            f"Downloaded HDF5 file is missing {len(missing)} expected test groups: "
            f"{preview}{suffix}"
        )
    return root_groups, len(expected)


def main() -> None:
    args = parse_args()
    target = Path(args.output).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file() and not args.force:
        groups, checked_paths = validate_h5(target, target.parent)
        print(f"SciCode numeric targets are already valid: {target}")
        print(f"HDF5 root groups: {groups}; verified test paths: {checked_paths}")
        return

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "This downloader requires gdown. Install it with:\n"
            "  python -m pip install gdown"
        ) from exc

    temporary = target.with_name(target.name + ".download")
    print("Downloading the official SciCode numeric test targets only.")
    print(f"Destination: {target}")
    print("No problem dataset, model, or SciCode repository will be downloaded.")
    print()

    downloaded = gdown.download(
        id=SCICODE_TEST_DATA_FILE_ID,
        output=str(temporary),
        quiet=False,
        resume=True,
    )
    if downloaded is None:
        raise RuntimeError("Google Drive download failed.")

    groups, checked_paths = validate_h5(temporary, target.parent)
    os.replace(temporary, target)
    size_mib = target.stat().st_size / (1024 * 1024)

    print()
    print(f"SciCode numeric targets are ready: {target}")
    print(f"Size: {size_mib:.1f} MiB")
    print(f"HDF5 root groups: {groups}; verified test paths: {checked_paths}")
    print("Next command:")
    print("  python scripts\\smoke_scicode_workflow.py --mode gold")


if __name__ == "__main__":
    main()
