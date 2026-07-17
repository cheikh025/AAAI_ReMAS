#!/usr/bin/env python3
"""Run one SciCode main problem through the real ReMAS evaluation path."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.scicode_benchmark import SCICODE_FIELDS, SciCodeBenchmark
from ReMAS.core.llm import LLMConfig
from ReMAS.evaluate.runner import WorkflowRunner


SKIPPED_STEPS = {"13.6", "62.1", "76.3"}
LOCAL_FILES = ("problems_dev.jsonl", "problems_test.jsonl")


class OneTaskSciCodeBenchmark(SciCodeBenchmark):
    """Use the production SciCode evaluator with one already-local problem."""

    def __init__(
        self,
        problem: dict[str, Any],
        *,
        field: str,
        path: str,
        h5py_file: str,
        evaluation_timeout: int,
    ) -> None:
        self._smoke_problem = problem
        super().__init__(
            field=field,
            path=path,
            h5py_file=h5py_file,
            evaluation_timeout=evaluation_timeout,
            search_problems=1,
            evaluation_problems=1,
        )

    def _load_data(self) -> None:
        # Deliberately avoid Hugging Face/network access in this smoke test.
        self._dev_data = [self._smoke_problem]
        self._test_data = []
        self._train_data = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test one local SciCode task through the same sequential "
            "trajectory and evaluator used by the full experiment."
        )
    )
    parser.add_argument("--problem-id", default="31")
    parser.add_argument(
        "--mode",
        choices=("gold", "llm"),
        default="gold",
        help=(
            "gold validates orchestration/evaluation with scientist code and no "
            "API calls; llm runs a real one-agent workflow (default: gold)."
        ),
    )
    parser.add_argument("--data-dir", default="~/.ReMAS/data/scicode")
    parser.add_argument(
        "--h5py-file",
        default=None,
        help="Official test_data.h5 path (default: DATA_DIR/test_data.h5).",
    )
    parser.add_argument("--evaluation-timeout", type=int, default=1800)
    parser.add_argument("--model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--show-code",
        action="store_true",
        help="Print each generated/extracted implementation.",
    )
    return parser.parse_args()


def load_local_problem(data_dir: Path, problem_id: str) -> tuple[dict[str, Any], Path]:
    found_files: list[Path] = []
    for filename in LOCAL_FILES:
        path = data_dir / filename
        if not path.is_file():
            continue
        found_files.append(path)
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                problem = json.loads(line)
                if str(problem.get("problem_id")) == problem_id:
                    return problem, path

    if not found_files:
        expected = "\n".join(f"  - {data_dir / name}" for name in LOCAL_FILES)
        raise FileNotFoundError(f"No local SciCode JSONL files found. Expected:\n{expected}")
    raise ValueError(f"Problem {problem_id!r} was not found in the local JSONL files.")


def field_for_problem(problem_id: str) -> str:
    for field, problem_ids in SCICODE_FIELDS.items():
        if problem_id in problem_ids:
            return field
    raise ValueError(
        f"Problem {problem_id} is outside the three fields used by the ReMAS "
        "SciCode experiment."
    )


def ensure_no_hidden_setup(
    problem: dict[str, Any],
    data_dir: Path,
    h5py_file: Path,
) -> None:
    if not h5py_file.is_file():
        raise FileNotFoundError(
            "Official SciCode numeric targets are missing. Place test_data.h5 at:\n"
            f"  {h5py_file}\n"
            "No LLM call was made."
        )

    tests = "\n".join(
        str(test)
        for step in problem.get("sub_steps", [])
        for test in (step.get("test_cases") or [])
    )
    needs_scicode = (
        "from scicode" in tests
        or "import scicode" in tests
        or "scicode." in tests
    )
    if needs_scicode and importlib.util.find_spec("scicode") is None:
        raise ModuleNotFoundError(
            "This task's official tests import scicode.compare, but the official "
            "scicode package is not installed in this Python environment. "
            "No LLM call was made."
        )

    missing_references = []
    for step in problem.get("sub_steps", []):
        step_id = str(step.get("step_number"))
        if step_id in SKIPPED_STEPS:
            reference = data_dir / "reference_steps" / f"{step_id}.txt"
            if not reference.is_file():
                missing_references.append(reference)
    if missing_references:
        paths = "\n".join(f"  - {path}" for path in missing_references)
        raise FileNotFoundError(
            "This task needs cached official skipped-step code. The smoke test "
            f"will not download it automatically. Missing:\n{paths}"
        )


def gold_workflow_code(problem: dict[str, Any]) -> str:
    codes = [
        str(step.get("ground_truth_code") or "")
        for step in problem.get("sub_steps", [])
        if str(step.get("step_number")) not in SKIPPED_STEPS
    ]
    return f'''class Workflow:
    def __init__(self, lm):
        self._codes = {codes!r}
        self._position = 0

    async def forward(self, problem):
        code = self._codes[self._position]
        self._position += 1
        return {{"code": code}}
'''


def llm_workflow_code() -> str:
    return '''from ReMAS.execution.agent import LLMAgent


class Workflow:
    def __init__(self, lm):
        self.solver = LLMAgent(
            instruction=(
                "Solve the supplied SciCode subproblem. Follow its required "
                "function header and dependencies exactly. Return complete, "
                "executable Python code for the current subproblem only."
            ),
            inputs={"problem": "Official sequential SciCode subproblem prompt."},
            outputs={"code": "Executable Python implementation for this step."},
            lm=lm,
        )

    async def forward(self, problem):
        return await self.solver(problem=problem)
'''


def executor_config(args: argparse.Namespace) -> LLMConfig:
    if args.mode == "llm":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. No LLM call was made."
            )
    else:
        api_key = "unused-gold-mode"

    return LLMConfig(
        model=args.model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        provider={"order": ["deepseek"], "allow_fallbacks": False},
        reasoning={"effort": "none"},
    )


def print_step_results(record: dict[str, Any], show_code: bool) -> None:
    evaluation = record.get("evaluation") or {}
    predictions_by_step: dict[str, dict[str, Any]] = {}
    raw_prediction = record.get("prediction")
    if raw_prediction:
        try:
            predictions_by_step = {
                str(item.get("step_id")): item for item in json.loads(raw_prediction)
            }
        except (json.JSONDecodeError, TypeError):
            pass

    print("\nSUBPROBLEMS")
    for step in evaluation.get("steps", []):
        step_id = str(step.get("step_id"))
        status = str(step.get("status", "unknown"))
        if status == "skipped":
            print(f"  {step_id:<8} SKIPPED")
            continue
        outcome = "PASS" if step.get("passed") else "FAIL"
        print(f"  {step_id:<8} {outcome:<4}  status={status}")
        stderr = str(step.get("stderr") or "").strip()
        if stderr:
            print("    stderr:")
            for line in stderr[-1500:].splitlines():
                print(f"      {line}")
        if show_code:
            code = str(predictions_by_step.get(step_id, {}).get("extracted_code") or "")
            print("    extracted code:")
            for line in code.splitlines() or ["(empty)"]:
                print(f"      {line}")


async def run() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    h5py_file = Path(args.h5py_file).expanduser().resolve() if args.h5py_file else data_dir / "test_data.h5"
    problem_id = str(args.problem_id)
    problem, source_path = load_local_problem(data_dir, problem_id)
    field = field_for_problem(problem_id)
    ensure_no_hidden_setup(problem, data_dir, h5py_file)

    benchmark = OneTaskSciCodeBenchmark(
        problem,
        field=field,
        path=str(data_dir),
        h5py_file=str(h5py_file),
        evaluation_timeout=args.evaluation_timeout,
    )
    benchmark.ensure_evaluator_ready()
    config = executor_config(args)
    workflow_code = (
        gold_workflow_code(problem) if args.mode == "gold" else llm_workflow_code()
    )

    print("=" * 88)
    print("SCICODE ONE-TASK WORKFLOW SMOKE TEST")
    print("=" * 88)
    print(f"Mode             : {args.mode}")
    print(f"Problem          : {problem_id} — {problem.get('problem_name')}")
    print(f"Field            : {field}")
    print(f"Source           : {source_path}")
    print(f"H5 targets       : {h5py_file}")
    print(f"Scored steps     : {benchmark.score_weight_for_example(problem)}")
    if args.mode == "llm":
        print(f"Model            : {config.model}")
        print(f"Temperature      : {config.temperature}")
        print("Provider         : deepseek only; fallbacks disabled")
        print("Reasoning        : disabled")
    else:
        print("LLM calls        : none (scientist ground-truth workflow)")
    print("Actions          : sequential within this task")

    runner = WorkflowRunner(config, api_sem=asyncio.Semaphore(1))
    result, records, tokens = await runner.evaluate_records(
        workflow_code,
        [problem],
        benchmark,
        scenario_id=field,
    )
    record = records[0]
    print_step_results(record, args.show_code)

    metrics = result.metrics
    print("\nOVERALL")
    print(
        "  Subproblem Pass Rate       : "
        f"{result.accuracy:.3f} "
        f"({metrics.get('passed_subproblems', 0):g}/"
        f"{metrics.get('total_subproblems', result.n_scored_units):g})"
    )
    print(
        "  Main Problem Resolve Rate  : "
        f"{float(metrics.get('main_problem_resolve_rate', 0.0)):.3f} "
        f"({metrics.get('passed_main_problems', 0)}/"
        f"{metrics.get('total_main_problems', 0)})"
    )
    print(f"  Evaluation errors          : {result.n_errors}")
    print(f"  Prompt tokens              : {tokens['prompt_tokens']}")
    print(f"  Completion tokens          : {tokens['completion_tokens']}")
    print(f"  Total tokens               : {tokens['total']}")

    if record.get("error"):
        print(f"\nSMOKE STATUS: ERROR — {record['error']}")
        return 1
    if args.mode == "gold" and result.accuracy < 1.0:
        print("\nSMOKE STATUS: FAILED — official gold code did not receive full credit.")
        return 1

    print("\nSMOKE STATUS: PIPELINE COMPLETED")
    if args.mode == "llm" and result.accuracy < 1.0:
        print("The workflow ran correctly; one or more model solutions failed their tests.")
    return 0


def main() -> int:
    try:
        return asyncio.run(run())
    except (FileNotFoundError, ModuleNotFoundError, ValueError, RuntimeError) as exc:
        print("=" * 88)
        print("SCICODE SMOKE TEST COULD NOT START")
        print("=" * 88)
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
