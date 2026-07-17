#!/usr/bin/env python3
"""Print one locally saved SciCode task without running an LLM or evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SKIPPED_STEPS = {"13.6", "62.1", "76.3"}
LOCAL_FILES = (
    ("problems_dev.jsonl", "official validation"),
    ("problems_test.jsonl", "official test"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect one SciCode main problem from the local JSONL files."
    )
    parser.add_argument(
        "--problem-id",
        default="31",
        help="SciCode main-problem ID to display (default: 31).",
    )
    parser.add_argument(
        "--step",
        default=None,
        help="Show one subproblem by position or exact ID, for example 1 or 31.1.",
    )
    parser.add_argument(
        "--show-tests",
        action="store_true",
        help="Print the official test-case code for each displayed subproblem.",
    )
    parser.add_argument(
        "--show-gold",
        action="store_true",
        help="Print scientist-written ground-truth code. Hidden by default.",
    )
    parser.add_argument(
        "--data-dir",
        default="~/.ReMAS/data/scicode",
        help="Directory containing problems_dev.jsonl and problems_test.jsonl.",
    )
    return parser.parse_args()


def load_problem(data_dir: Path, problem_id: str) -> tuple[dict[str, Any], str, Path]:
    available: list[Path] = []
    for filename, split_name in LOCAL_FILES:
        path = data_dir / filename
        if not path.is_file():
            continue
        available.append(path)
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                problem = json.loads(line)
                if str(problem.get("problem_id")) == problem_id:
                    return problem, split_name, path

    if not available:
        expected = "\n".join(f"  - {data_dir / name}" for name, _ in LOCAL_FILES)
        raise FileNotFoundError(f"No local SciCode JSONL files were found. Expected:\n{expected}")
    raise ValueError(f"Problem {problem_id!r} was not found in: {', '.join(map(str, available))}")


def select_steps(problem: dict[str, Any], requested: str | None) -> list[dict[str, Any]]:
    steps = list(problem.get("sub_steps") or [])
    if requested is None:
        return steps

    if requested.isdigit():
        position = int(requested)
        if 1 <= position <= len(steps):
            return [steps[position - 1]]

    for step in steps:
        if str(step.get("step_number")) == requested:
            return [step]

    valid = ", ".join(str(step.get("step_number")) for step in steps)
    raise ValueError(f"Unknown step {requested!r}. Valid steps: {valid}")


def section(title: str, content: Any) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(content if content not in (None, "") else "(none)")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    problem, split_name, source_path = load_problem(data_dir, str(args.problem_id))
    all_steps = list(problem.get("sub_steps") or [])
    displayed_steps = select_steps(problem, args.step)
    scored_steps = [
        step for step in all_steps if str(step.get("step_number")) not in SKIPPED_STEPS
    ]

    print("=" * 88)
    print("SCICODE TASK INSPECTOR")
    print("=" * 88)
    print(f"Problem ID       : {problem.get('problem_id')}")
    print(f"Problem name     : {problem.get('problem_name')}")
    print(f"Source split     : {split_name}")
    print(f"Source file      : {source_path}")
    print(f"Subproblems      : {len(all_steps)} total, {len(scored_steps)} scored")

    section("MAIN PROBLEM DESCRIPTION", problem.get("problem_description_main"))
    section("MAIN PROBLEM INPUT / OUTPUT", problem.get("problem_io"))
    section("ALLOWED DEPENDENCIES", problem.get("required_dependencies"))

    for step in displayed_steps:
        step_id = str(step.get("step_number"))
        skipped = step_id in SKIPPED_STEPS
        print("\n" + "=" * 88)
        print(f"SUBPROBLEM {step_id}  ({'OFFICIAL SKIP' if skipped else 'SCORED'})")
        print("=" * 88)
        section("WHAT THE MODEL MUST IMPLEMENT", step.get("step_description_prompt"))
        section("SCIENTIST-PROVIDED BACKGROUND", step.get("step_background"))
        section("REQUIRED FUNCTION HEADER", step.get("function_header"))
        section("EXPECTED RETURN", step.get("return_line"))

        tests = list(step.get("test_cases") or [])
        if args.show_tests:
            for index, test in enumerate(tests, 1):
                section(f"TEST CASE {index}/{len(tests)}", test)
        else:
            print(f"\nOfficial test cases: {len(tests)} hidden (use --show-tests to print them)")

        if args.show_gold:
            section("SCIENTIST GROUND-TRUTH CODE", step.get("ground_truth_code"))
        else:
            print("Gold code          : hidden (use --show-gold to print it)")


if __name__ == "__main__":
    main()
