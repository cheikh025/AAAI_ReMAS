"""SciCode trajectory benchmark with subproblem-level scoring.

One benchmark example is a complete SciCode main problem.  Its non-skipped
subproblems are generated and evaluated in order; previously generated code is
included in each later prompt, matching the official public evaluation setting.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import requests

from .benchmark import Benchmark
from .scicode_evaluator import SciCodeEvaluator

logger = logging.getLogger(__name__)

SCICODE_FIELDS: dict[str, tuple[str, ...]] = {
    "mathematics": (
        "1", "3", "4", "5", "9", "18", "24", "29", "31", "40", "54",
        "63", "74", "78",
    ),
    "physics": (
        # Problem 61 (Xray_conversion_I) is omitted from the website's rendered
        # list; Table 1's Condensed Matter count and the paired problem 73 place
        # it in Physics, restoring the official total of 80 main problems.
        "2", "6", "7", "8", "11", "13", "14", "15", "17", "19", "20",
        "22", "23", "28", "32", "33", "37", "38", "43", "45", "48",
        "49", "50", "52", "57", "58", "59", "61", "62", "65", "67",
        "69", "70", "71", "72", "73", "75",
    ),
    "material_science": (
        "21", "27", "34", "35", "36", "39", "42", "47", "51", "64",
        "77", "79", "80",
    ),
}

SCICODE_FIELD_LABELS = {
    "mathematics": "Mathematics",
    "physics": "Physics",
    "material_science": "Material Science",
}

SCICODE_MAIN_PROBLEM_COUNTS = {
    "mathematics": 14,
    "physics": 37,
    "material_science": 13,
}

SCICODE_SUBPROBLEM_COUNTS = {
    "mathematics": 33,
    "physics": 167,
    "material_science": 58,
}

_SKIPPED_STEPS = frozenset({"13.6", "62.1", "76.3"})
_DATASET_REVISION = "4510f6a6aa27c43fad7b43da2c59602a86e88480"
_REFERENCE_COMMIT = "e3158ea011d4235245a547460d3688d7ccbf9900"
_REFERENCE_URL = (
    "https://raw.githubusercontent.com/scicode-bench/SciCode/"
    + _REFERENCE_COMMIT
    + "/eval/data/{step_id}.txt"
)

# Official SciCode with-background template (eval/data/multistep_template.txt).
_WITH_BACKGROUND_TEMPLATE = """PROBLEM DESCRIPTION:
You will be provided with problem steps along with background knowledge necessary for solving the problem. Your task will be to develop a Python solution focused on the next step of the problem-solving process.

PROBLEM STEPS AND FUNCTION CODE:
Here, you'll find the Python code for the initial steps of the problem-solving process. This code is integral to building the solution.

{problem_steps_str}

NEXT STEP - PROBLEM STEP AND FUNCTION HEADER:
This part will describe the next step in the problem-solving process. A function header will be provided, and your task is to develop the Python code for this next step based on the provided description and function header.

{next_step_str}

DEPENDENCIES:
Use only the following dependencies in your solution. Do not include these dependencies at the beginning of your code.

{dependencies}

RESPONSE GUIDELINES:
Now, based on the instructions and information provided above, write the complete and executable Python program for the next step in a single block.
Your response should focus exclusively on implementing the solution for the next step, adhering closely to the specified function header and the context provided by the initial steps.
Your response should NOT include the dependencies and functions of all previous steps. If your next step function calls functions from previous steps, please make sure it uses the headers provided without modification.
DO NOT generate EXAMPLE USAGE OR TEST CODE in your response. Please make sure your response python code in format of ```python```."""


def extract_python_script(response: str) -> str:
    """Apply the code extraction used by the official SciCode runner."""

    if "```" in response:
        if "```python" in response:
            python_script = response.split("```python", 1)[1].split("```", 1)[0]
        else:
            python_script = response.split("```", 1)[1].split("```", 1)[0]
    else:
        python_script = response
    return re.sub(
        r"^\s*(import .*|from .*\s+import\s+.*)",
        "",
        python_script,
        flags=re.MULTILINE,
    ).strip()


def _split_rank(seed: int, field: str, problem_id: str) -> str:
    value = f"{seed}:{field}:{problem_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


class SciCodeBenchmark(Benchmark):
    """A field-filtered SciCode benchmark over complete problem trajectories."""

    def __init__(
        self,
        field: str,
        path: str | None = None,
        mode: str = "all",
        split_seed: int = 42,
        search_problems: int = 3,
        evaluation_problems: int = 10,
        h5py_file: str | None = None,
        evaluation_timeout: int = 1800,
        **kwargs,
    ) -> None:
        if field not in SCICODE_FIELDS:
            raise ValueError(
                f"Unsupported SciCode field {field!r}; choose from {sorted(SCICODE_FIELDS)}."
            )
        if search_problems < 1:
            raise ValueError("search_problems must be at least 1.")
        if evaluation_problems < 1:
            raise ValueError("evaluation_problems must be at least 1.")

        self.field = field
        self.split_seed = split_seed
        self.search_problems = search_problems
        self.evaluation_problems = evaluation_problems
        path = os.path.expanduser(path or "~/.ReMAS/data/scicode")
        self.h5py_file = os.path.expanduser(
            h5py_file or os.path.join(path, "test_data.h5")
        )
        self._evaluator = SciCodeEvaluator(
            h5py_file=self.h5py_file,
            timeout=evaluation_timeout,
        )
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)
        self.name = f"{self.name}_{field}"

    # ------------------------------------------------------------------ loading

    def _load_data(self) -> None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "SciCode requires the 'datasets' package. Install ReMAS dependencies first."
            ) from exc

        cache_dir = os.path.join(self.path, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for official_split in ("validation", "test"):
            dataset = load_dataset(
                "SciCode1/SciCode",
                split=official_split,
                cache_dir=cache_dir,
                revision=_DATASET_REVISION,
            )
            for raw in dataset:
                row = dict(raw)
                row["official_split"] = official_split
                rows.append(row)

        expected_ids = set(SCICODE_FIELDS[self.field])
        by_id = {
            str(row["problem_id"]): row
            for row in rows
            if str(row["problem_id"]) in expected_ids
        }
        missing = sorted(expected_ids - set(by_id), key=int)
        if missing:
            raise RuntimeError(
                f"SciCode dataset is missing expected {self.field} problem IDs: {missing}"
            )

        ranked = sorted(
            by_id.values(),
            key=lambda row: _split_rank(
                self.split_seed,
                self.field,
                str(row["problem_id"]),
            ),
        )
        search_end = min(self.search_problems, len(ranked))
        evaluation_end = min(
            search_end + self.evaluation_problems,
            len(ranked),
        )

        # ReMAS uses dev for topology search and test for held-out evaluation.
        self._dev_data = ranked[:search_end]
        self._test_data = ranked[search_end:evaluation_end]
        self._train_data = ranked[evaluation_end:]
        logger.info(
            "SciCode %s split: search=%s heldout=%s unused=%s",
            self.field,
            self.get_ids(self._dev_data),
            self.get_ids(self._test_data),
            self.get_ids(self._train_data),
        )
        self._prefetch_reference_steps()

    def _prefetch_reference_steps(self) -> None:
        """Populate the on-disk cache for every skipped-step reference file used
        by the loaded problems.

        Skipped steps (e.g. physics 62.1, the first step of ``dmrg``, and 13.6)
        are load-bearing: later scored steps depend on their reference code. By
        fetching them once here we (a) fail fast at load time if a file is
        unreachable and (b) keep the async trajectory hot path free of blocking
        network calls — ``_reference_code`` then only reads from disk.
        """
        all_rows = (
            (self._dev_data or [])
            + (self._test_data or [])
            + (self._train_data or [])
        )
        step_ids = sorted(
            {
                str(step.get("step_number"))
                for row in all_rows
                for step in row.get("sub_steps", [])
                if str(step.get("step_number")) in _SKIPPED_STEPS
            }
        )
        for step_id in step_ids:
            try:
                self._reference_code(step_id)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to prefetch the required SciCode reference code for "
                    f"skipped step {step_id}: {exc}. Later scored steps depend on "
                    f"it, so evaluation cannot proceed without it."
                ) from exc

    def split_manifest(self) -> dict[str, list[str]]:
        return {
            "search": self.get_ids(self._dev_data or []),
            "evaluation": self.get_ids(self._test_data or []),
            "unused": self.get_ids(self._train_data or []),
        }

    def ensure_evaluator_ready(self) -> None:
        self._evaluator.ensure_ready()

    # ----------------------------------------------------------- benchmark API

    def _get_id(self, example: Any) -> str:
        return str(example["problem_id"])

    def _get_label(self, example: Any) -> dict[str, Any]:
        return {
            "problem_id": str(example["problem_id"]),
            "scored_subproblems": self.score_weight_for_example(example),
        }

    def get_input_keys(self) -> list[str]:
        return ["problem"]

    def get_output_keys(self) -> list[str]:
        return ["code"]

    def evaluate(self, prediction: Any, label: Any) -> dict:
        raise RuntimeError(
            "SciCode is evaluated as a sequential trajectory by WorkflowRunner, "
            "not as a single prediction-label pair."
        )

    def format_example_for_grounding(self, example: dict) -> str:
        step_descriptions = [
            f"  - {step['step_number']}: {step['step_description_prompt']}"
            for step in example.get("sub_steps", [])
            if str(step.get("step_number")) not in _SKIPPED_STEPS
        ]
        return "\n".join(
            [
                f"  Main problem: {example.get('problem_name', '')}",
                f"  Description: {example.get('problem_description_main', '')}",
                "  Ordered scored subproblems:",
                *step_descriptions,
                "  Required output for each step: executable Python code only.",
            ]
        )

    def score_weight_for_example(self, example: dict) -> int:
        return sum(
            str(step.get("step_number")) not in _SKIPPED_STEPS
            for step in example.get("sub_steps", [])
        )

    def aggregate_evaluation_records(
        self,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Report both official SciCode metrics without changing fitness.

        ``WorkflowRunner`` continues to compute its scalar accuracy from the
        subproblem-weighted record scores.  This aggregation only adds reporting
        metrics, so topology search is still optimized by Subproblem Pass Rate.
        """
        total_main_problems = len(records)
        passed_main_problems = sum(
            bool((record.get("evaluation") or {}).get("main_problem_passed"))
            for record in records
        )
        total_subproblems = sum(
            max(0, int(record.get("score_weight", 0))) for record in records
        )
        passed_subproblems = sum(
            float(record.get("score", 0.0))
            * max(0, int(record.get("score_weight", 0)))
            for record in records
        )
        return {
            "subproblem_pass_rate": (
                passed_subproblems / total_subproblems
                if total_subproblems
                else 0.0
            ),
            "passed_subproblems": passed_subproblems,
            "total_subproblems": total_subproblems,
            "main_problem_resolve_rate": (
                passed_main_problems / total_main_problems
                if total_main_problems
                else 0.0
            ),
            "passed_main_problems": passed_main_problems,
            "total_main_problems": total_main_problems,
        }

    # ------------------------------------------------------- official prompting

    @staticmethod
    def _step_text(step: dict[str, Any]) -> str:
        description = str(step.get("step_description_prompt") or "")
        background = str(step.get("step_background") or "")
        return description + "\n" + background

    def build_step_prompt(
        self,
        problem: dict[str, Any],
        step_index: int,
        previous_code: list[str],
    ) -> tuple[str, str]:
        steps = problem["sub_steps"]
        if step_index < 0 or step_index >= len(steps):
            raise IndexError(f"Invalid SciCode step index: {step_index}")
        if len(previous_code) != step_index:
            raise ValueError(
                f"Step {step_index + 1} needs {step_index} previous code blocks; "
                f"received {len(previous_code)}."
            )

        previous_sections: list[str] = []
        for index in range(step_index):
            previous_sections.extend(
                [self._step_text(steps[index]), previous_code[index], "------"]
            )
        problem_steps = "\n\n".join(previous_sections[:-1])

        current = steps[step_index]
        function_spec = (
            f"{current.get('function_header', '')}\n\n"
            f"{current.get('return_line', '')}"
        )
        next_step = "\n\n".join([self._step_text(current), function_spec])
        dependencies = str(problem.get("required_dependencies") or "")
        prompt = _WITH_BACKGROUND_TEMPLATE.format(
            problem_steps_str=problem_steps,
            next_step_str=next_step,
            dependencies=dependencies,
        )
        previous_code_str = "\n".join(previous_code)
        prefix = f"{dependencies}\n{previous_code_str}\n"
        return prompt, prefix

    def _reference_code(self, step_id: str) -> str:
        if step_id not in _SKIPPED_STEPS:
            raise ValueError(f"{step_id} is not an official skipped SciCode step.")
        reference_dir = Path(self.path) / "reference_steps"
        reference_dir.mkdir(parents=True, exist_ok=True)
        target = reference_dir / f"{step_id}.txt"
        if not target.is_file():
            response = requests.get(
                _REFERENCE_URL.format(step_id=step_id),
                timeout=60,
            )
            response.raise_for_status()
            target.write_text(response.text, encoding="utf-8")
        # Use the full official file. Extracting one definition truncates the
        # class-based reference steps 13.6 and 62.1 (SciCode issues #49/#59).
        return target.read_text(encoding="utf-8")

    # ---------------------------------------------------- custom runner hooks

    async def validate_workflow_example(
        self,
        workflow: Any,
        example: dict[str, Any],
        output_key: str,
    ) -> None:
        previous_code: list[str] = []
        for index, step in enumerate(example["sub_steps"]):
            step_id = str(step["step_number"])
            if step_id in _SKIPPED_STEPS:
                previous_code.append(self._reference_code(step_id))
                continue
            prompt, _ = self.build_step_prompt(example, index, previous_code)
            output = await workflow.forward(problem=prompt)
            if not isinstance(output, dict) or output_key not in output:
                raise KeyError(
                    f"SciCode workflow output must contain the field {output_key!r}."
                )
            return
        raise ValueError(f"SciCode problem {self.get_id(example)} has no scored steps.")

    async def run_workflow_example(
        self,
        workflow: Any,
        example: dict[str, Any],
        output_key: str,
    ) -> dict[str, Any]:
        self._evaluator.ensure_ready()
        previous_code: list[str] = []
        step_results: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []

        for index, step in enumerate(example["sub_steps"]):
            step_id = str(step["step_number"])
            if step_id in _SKIPPED_STEPS:
                reference_code = self._reference_code(step_id)
                previous_code.append(reference_code)
                step_results.append({"step_id": step_id, "status": "skipped"})
                continue

            prompt, prefix = self.build_step_prompt(example, index, previous_code)
            try:
                output = await workflow.forward(problem=prompt)
                if not isinstance(output, dict) or output_key not in output:
                    raise KeyError(
                        f"Workflow output is missing expected field {output_key!r}."
                    )
                response = str(output[output_key])
                current_code = extract_python_script(response)
                predictions.append(
                    {
                        "step_id": step_id,
                        "response": response,
                        "extracted_code": current_code,
                    }
                )
            except Exception as exc:
                current_code = ""
                evaluation = {
                    "passed": False,
                    "status": "generation_or_evaluator_error",
                    "returncode": None,
                    "stdout": "",
                    "stderr": str(exc),
                }
                predictions.append(
                    {
                        "step_id": step_id,
                        "response": None,
                        "extracted_code": "",
                        "error": str(exc),
                    }
                )
            else:
                full_code = f"{prefix}\n{current_code}"
                try:
                    evaluation = await asyncio.to_thread(
                        self._evaluator.evaluate_step,
                        step,
                        full_code,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"SciCode evaluator failed for subproblem {step_id}: {exc}"
                    ) from exc

            previous_code.append(current_code)
            step_results.append({"step_id": step_id, **evaluation})

        scored = [result for result in step_results if result["status"] != "skipped"]
        passed = sum(bool(result.get("passed")) for result in scored)
        total = len(scored)
        pass_rate = passed / total if total else 0.0
        evaluation = {
            "accuracy": pass_rate,
            "subproblem_pass_rate": pass_rate,
            "passed_subproblems": passed,
            "total_subproblems": total,
            "main_problem_passed": bool(total and passed == total),
            "steps": step_results,
        }
        return {
            "inputs": {
                "problem": (
                    f"{example.get('problem_name', '')}: "
                    f"{example.get('problem_description_main', '')}"
                )
            },
            "label": self.get_label(example),
            "prediction": json.dumps(predictions, ensure_ascii=False),
            "evaluation": evaluation,
            "score": pass_rate,
            "score_weight": total,
        }


class MathematicsSciCodeBenchmark(SciCodeBenchmark):
    def __init__(self, **kwargs) -> None:
        super().__init__(field="mathematics", **kwargs)


class PhysicsSciCodeBenchmark(SciCodeBenchmark):
    def __init__(self, **kwargs) -> None:
        super().__init__(field="physics", **kwargs)


class MaterialScienceSciCodeBenchmark(SciCodeBenchmark):
    def __init__(self, **kwargs) -> None:
        super().__init__(field="material_science", **kwargs)
