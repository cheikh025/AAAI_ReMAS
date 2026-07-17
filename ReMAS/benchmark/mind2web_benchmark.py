"""Causal, ranked-candidate Mind2Web proxy over the public training split.

Every action uses the authors' saved candidate-generator ranks and the official
Mind2Web DOM pruning/tree-representation logic.  Gold elements are never injected:
if the official ranker misses every acceptable target inside top-K, the action scores
zero without a workflow call.

One sampled example is one complete web task, but workflow execution is action-level.
For each action the workflow receives only the task, the gold actions preceding that
action (teacher forcing), the current pruned page context, and the candidate list.
Later action histories are never present in an earlier call.

The primary score is task-macro Step Success Rate. Each task first averages its step
successes, then ReMAS averages those task scores with equal weight. Element accuracy,
official-style action token F1, strict whole-task success, and candidate recall are
retained as diagnostics.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pickle
import random
import re
from typing import Any, Callable, ClassVar, List, Optional

from .benchmark import Benchmark
from .mind2web_dom import format_pruned_html

logger = logging.getLogger(__name__)

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_DEFAULT_TOP_K = 20
MIND2WEB_DATASET_ID = "osunlp/Mind2Web"
MIND2WEB_DATASET_REVISION = "17ece8eb89862368edc0cc806acee6fca5163474"
MIND2WEB_TRAIN_TASKS = 1009


def _action_text(operation: Any, value: Any) -> str:
    op = " ".join(str(operation or "").split()).upper()
    val = " ".join(str(value or "").split())
    return " ".join(part for part in (op, val) if part)


def _official_token_f1(prediction: str, reference: str) -> float:
    """Match Mind2Web's set-of-whitespace-tokens action F1."""
    pred = set(prediction.strip().split())
    gold = set(reference.strip().split())
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    overlap = len(pred & gold)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def _node_id(candidate: dict) -> str:
    value = candidate.get("backend_node_id", "")
    return "" if value is None else str(value)


class Mind2Web(Benchmark):
    """Official-ranked/pruned Mind2Web train-split proxy with causal execution."""

    # Domain benchmark construction used to rebuild all 6.74 GB-backed examples for
    # every domain. Prepared examples are safe to share because filters do not mutate.
    _prepared_cache: ClassVar[dict[tuple[str, int, str], list[dict]]] = {}

    def __init__(
        self,
        path: str = None,
        mode: str = "test",
        top_k: int = _DEFAULT_TOP_K,
        score_file: str = None,
        **kwargs,
    ):
        path = os.path.expanduser(path or "~/.ReMAS/data/mind2web")
        if not 1 <= top_k <= len(_LETTERS):
            raise ValueError(f"top_k must be between 1 and {len(_LETTERS)}.")
        self.top_k = top_k
        self.score_file = os.path.expanduser(
            score_file or os.path.join(path, "scores_all_data.pkl")
        )
        self._candidate_ranks: dict | None = None
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    # ------------------------------------------------------------------ loading

    def benchmark_config(self) -> dict[str, Any]:
        return {
            "data_dir": self.path,
            "candidate_source": "official_saved_deberta_ranks",
            "score_file": self.score_file,
            "dataset_id": MIND2WEB_DATASET_ID,
            "dataset_revision": MIND2WEB_DATASET_REVISION,
            "top_k": self.top_k,
            "context": "official_pruned_cleaned_html",
            "prune_max_depth": 5,
            "prune_max_children": 50,
            "prune_max_sibling": 3,
            "primary_metric": "macro_step_success_rate",
            "search_split": "train_exposed_as_test",
        }

    def _load_data(self):
        cache_key = (
            os.path.abspath(self.path),
            self.top_k,
            os.path.abspath(self.score_file),
        )
        cached = self._prepared_cache.get(cache_key)
        if cached is not None:
            self._test_data = cached
            self._train_data = None
            self._dev_data = None
            logger.info("Reusing %d prepared Mind2Web tasks", len(cached))
            return

        if not os.path.isfile(self.score_file):
            raise FileNotFoundError(
                "Official Mind2Web candidate scores were not found at "
                f"{self.score_file}. Place the official scores_all_data.pkl file "
                "in the Mind2Web data directory."
            )
        logger.info("Loading official Mind2Web candidate scores from %s", self.score_file)
        with open(self.score_file, "rb") as stream:
            candidate_results = pickle.load(stream)
        self._candidate_ranks = candidate_results["ranks"]
        del candidate_results

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' package is required. Install it with: pip install datasets"
            ) from exc

        cache_dir = os.path.join(self.path, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        logger.info("Loading the complete official Mind2Web public train split ...")
        ds = load_dataset(
            MIND2WEB_DATASET_ID,
            split="train",
            cache_dir=cache_dir,
            revision=MIND2WEB_DATASET_REVISION,
        )

        try:
            data = [self._build_example(row) for row in ds]
            data = [example for example in data if example is not None]
        finally:
            self._candidate_ranks = None
        self._prepared_cache[cache_key] = data
        self._test_data = data
        self._train_data = None
        self._dev_data = None
        logger.info("Mind2Web prepared: %d causal task episodes", len(data))

    def _build_example(self, row: dict) -> Optional[dict]:
        annotation_id = str(row.get("annotation_id", ""))
        action_reprs: list[str] = list(row.get("action_reprs") or [])

        steps: list[dict] = []
        gold: list[dict] = []
        for index, action in enumerate(row.get("actions") or []):
            step_obj, gold_obj = self._build_step(
                action,
                index,
                action_reprs,
                annotation_id,
            )
            steps.append(step_obj)
            gold.append(gold_obj)

        if not steps:
            return None

        return {
            "id": annotation_id,
            "task": row.get("confirmed_task", ""),
            "domain": row.get("domain", ""),
            "subdomain": row.get("subdomain", ""),
            "website": row.get("website", ""),
            "num_steps": len(steps),
            "action_reprs": action_reprs,
            # Internal task data consumed by run_workflow_example(). It is never
            # forwarded wholesale to generated workflow code.
            "steps": steps,
            "gold_actions": gold,
        }

    def _build_step(
        self,
        action: dict,
        index: int,
        action_reprs: list[str],
        annotation_id: str,
    ) -> tuple[dict, dict]:
        positives = list(action.get("pos_candidates") or [])
        positive_ids = {_node_id(candidate) for candidate in positives}
        candidate_by_id: dict[str, dict] = {}
        for candidate in positives + list(action.get("neg_candidates") or []):
            node_id = _node_id(candidate)
            if not node_id:
                raise ValueError(
                    f"Mind2Web action {action.get('action_uid', index)!r} has a candidate "
                    "without backend_node_id."
                )
            candidate_by_id.setdefault(node_id, candidate)

        action_uid = str(action.get("action_uid", ""))
        sample_id = f"{annotation_id}_{action_uid}"
        if self._candidate_ranks is None:
            raise RuntimeError("Mind2Web candidate ranks are not loaded.")
        ranking = self._candidate_ranks[sample_id]
        ranked_options = [
            candidate
            for node_id, candidate in candidate_by_id.items()
            if ranking[node_id] < self.top_k
        ]
        ranked_options.sort(
            key=lambda candidate: (
                ranking[_node_id(candidate)],
                _node_id(candidate),
            )
        )

        candidate_ids = [_node_id(candidate) for candidate in ranked_options]
        page_context, candidate_reprs = format_pruned_html(
            str(action.get("cleaned_html") or ""),
            candidate_ids,
        )
        rng = random.Random(f"mind2web-ranked-v1:{sample_id}")
        rng.shuffle(ranked_options)

        lines: list[str] = []
        letter_to_node_id: dict[str, str] = {}
        acceptable_letters: list[str] = []
        for option_index, candidate in enumerate(ranked_options):
            letter = _LETTERS[option_index]
            node_id = _node_id(candidate)
            letter_to_node_id[letter] = node_id
            lines.append(f"{letter}) {candidate_reprs[node_id]}")
            if node_id in positive_ids:
                acceptable_letters.append(letter)

        operation = action.get("operation") or {}
        op = str(operation.get("op", "CLICK")).upper()
        value = operation.get("value", "") or ""
        step_obj = {
            "step": index,
            "action_uid": action_uid,
            "previous_actions": action_reprs[:index],
            "page_context": page_context,
            "candidates": "\n".join(lines),
            "letter_to_node_id": letter_to_node_id,
        }
        gold_obj = {
            "step": index,
            "candidate_letters": list(letter_to_node_id),
            "acceptable_letters": acceptable_letters,
            "acceptable_node_ids": sorted(positive_ids),
            "op": op,
            "value": value,
        }
        return step_obj, gold_obj

    # ---------------------------------------------------------- benchmark contract

    def _get_id(self, example: Any) -> Any:
        return example["id"]

    def _get_label(self, example: Any) -> Any:
        return example["gold_actions"]

    def get_input_keys(self) -> List[str]:
        return ["task", "previous_actions", "page_context", "candidates"]

    def get_output_keys(self) -> List[str]:
        return ["action"]

    def token_weight_for_example(self, example: dict) -> int:
        return max(1, int(example.get("num_steps", len(example.get("steps") or []))))

    # ---------------------------------------------------------- prediction parsing

    @staticmethod
    def _loads_loose(text: str) -> Any:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
        try:
            return json.loads(text)
        except Exception:
            pass
        try:
            from json_repair import repair_json
            return repair_json(text, return_objects=True, skip_json_loads=True)
        except Exception:
            pass
        try:
            import ast
            return ast.literal_eval(text)
        except Exception:
            return None

    @staticmethod
    def _field(item: dict, *keys: str) -> str:
        lowered = {str(key).lower(): value for key, value in item.items()}
        for key in keys:
            value = lowered.get(key.lower())
            if value is not None:
                return str(value)
        return ""

    @staticmethod
    def _extract_letter(raw: str, valid_letters: set[str] | None = None) -> str:
        text = str(raw or "").strip().upper()
        matches: list[str] = []

        exact = re.fullmatch(r"([A-Z])(?:[\).:]?)", text)
        if exact:
            matches.append(exact.group(1))
        explicit = re.search(
            r"\b(?:ANSWER|ELEMENT|CHOICE|OPTION|LETTER)\s*(?:IS\s*)?[:=]?\s*([A-Z])\b",
            text,
        )
        if explicit:
            matches.append(explicit.group(1))
        standalone = re.findall(r"\b([A-Z])\b", text)
        if len(set(standalone)) == 1:
            matches.append(standalone[0])

        for letter in matches:
            if valid_letters is None or letter in valid_letters:
                return letter
        return ""

    @classmethod
    def _parse_action(
        cls,
        raw: Any,
        valid_letters: set[str] | None = None,
    ) -> dict[str, str]:
        item: Any = raw
        if isinstance(item, dict) and isinstance(item.get("action"), dict):
            item = item["action"]
        if not isinstance(item, dict):
            text = str(item or "").strip()
            if text.startswith(("{", "[", "```")):
                loaded = cls._loads_loose(text)
                if isinstance(loaded, list) and loaded:
                    loaded = loaded[0]
                if isinstance(loaded, dict):
                    item = loaded.get("action", loaded)
            if not isinstance(item, dict):
                operation = re.search(r"\b(?:ACTION|OPERATION|OP)\s*:\s*(CLICK|TYPE|SELECT)\b", text, re.I)
                value = re.search(r"\bVALUE\s*:\s*(.*)$", text, re.I | re.M)
                return {
                    "element": cls._extract_letter(text, valid_letters),
                    "operation": operation.group(1).upper() if operation else "",
                    "value": value.group(1).strip() if value else "",
                }

        if not isinstance(item, dict):
            return {"element": "", "operation": "", "value": ""}
        element_raw = cls._field(item, "element", "letter", "choice", "answer", "option")
        operation = cls._field(item, "operation", "op", "action").strip().upper()
        value = cls._field(item, "value", "text", "input").strip()
        return {
            "element": cls._extract_letter(element_raw, valid_letters),
            "operation": operation,
            "value": value,
        }

    @classmethod
    def _parse_prediction(cls, prediction: Any) -> list[dict]:
        raw = prediction
        if isinstance(raw, dict):
            raw = raw.get("actions", raw.get("action", raw))
        if not isinstance(raw, list):
            raw = cls._loads_loose(str(raw))
        if isinstance(raw, dict):
            raw = raw.get("actions", [raw])
        return [item for item in (raw or []) if isinstance(item, dict)]

    # ---------------------------------------------------------------- evaluation

    @classmethod
    def _evaluate_action(cls, prediction: Any, gold: dict) -> dict[str, Any]:
        acceptable = set(gold.get("acceptable_letters") or [])
        valid_letters = set(gold.get("candidate_letters") or []) or acceptable
        parsed = cls._parse_action(prediction, valid_letters or None)

        # The official evaluator assigns zero to every metric when candidate
        # generation/cleaning leaves no acceptable target in the candidate pool.
        if not acceptable:
            return {
                "element_correct": False,
                "action_f1": 0.0,
                "step_success": False,
                "candidate_recall": 0.0,
                "parsed": parsed,
            }

        element_correct = parsed["element"] in acceptable
        pred_action = _action_text(parsed["operation"], parsed["value"])
        gold_action = _action_text(gold.get("op", ""), gold.get("value", ""))
        action_f1 = _official_token_f1(pred_action, gold_action)
        step_success = element_correct and action_f1 == 1.0
        return {
            "element_correct": element_correct,
            "action_f1": action_f1,
            "step_success": step_success,
            "candidate_recall": 1.0,
            "parsed": parsed,
        }

    @staticmethod
    def _aggregate_task(step_results: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(step_results)
        if total == 0:
            return {
                "accuracy": 0.0,
                "element_acc": 0.0,
                "action_f1": 0.0,
                "op_f1": 0.0,
                "step_success_rate": 0.0,
                "task_success": 0.0,
                "candidate_recall": 0.0,
                "generation_errors": 0,
                "n_steps": 0,
            }
        element_acc = sum(bool(result["element_correct"]) for result in step_results) / total
        action_f1 = sum(float(result["action_f1"]) for result in step_results) / total
        step_sr = sum(bool(result["step_success"]) for result in step_results) / total
        candidate_recall = sum(float(result["candidate_recall"]) for result in step_results) / total
        generation_errors = sum(bool(result.get("error")) for result in step_results)
        return {
            "accuracy": step_sr,
            "element_acc": element_acc,
            "action_f1": action_f1,
            "op_f1": action_f1,
            "step_success_rate": step_sr,
            "task_success": 1.0 if all(result["step_success"] for result in step_results) else 0.0,
            "candidate_recall": candidate_recall,
            "generation_errors": generation_errors,
            "n_steps": total,
        }

    def evaluate(self, prediction: Any, label: Any) -> dict:
        gold: list[dict] = list(label or [])
        parsed_items = self._parse_prediction(prediction)
        by_step: dict[int, dict] = {}
        for position, item in enumerate(parsed_items):
            try:
                step_index = int(item.get("step", item.get("Step", position)))
            except (TypeError, ValueError):
                step_index = position
            by_step.setdefault(step_index, item)

        step_results = [
            self._evaluate_action(by_step.get(int(item["step"]), {}), item)
            for item in gold
        ]
        evaluation = self._aggregate_task(step_results)
        evaluation["steps"] = step_results
        return evaluation

    # --------------------------------------------------------- custom runner hooks

    @staticmethod
    def _step_inputs(task: str, step: dict) -> dict[str, str]:
        previous = step.get("previous_actions") or []
        return {
            "task": task,
            "previous_actions": "\n".join(str(action) for action in previous) or "None",
            "page_context": str(step.get("page_context", "")),
            "candidates": str(step.get("candidates", "")),
        }

    async def validate_workflow_example(
        self,
        workflow: Any,
        example: dict[str, Any],
        output_key: str,
    ) -> None:
        steps = example.get("steps") or []
        if not steps:
            raise ValueError(f"Mind2Web task {self.get_id(example)!r} has no actions.")
        output = await workflow.forward(**self._step_inputs(example.get("task", ""), steps[0]))
        if not isinstance(output, dict) or output_key not in output:
            raise KeyError(f"Mind2Web workflow output must contain the field {output_key!r}.")

    async def run_workflow_example(
        self,
        workflow: Any,
        example: dict[str, Any],
        output_key: str,
        workflow_factory: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        task = str(example.get("task", ""))
        steps: list[dict] = list(example.get("steps") or [])
        gold_actions: list[dict] = list(example.get("gold_actions") or [])

        async def _run_step(
            step: dict[str, Any],
            gold: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            step_index = int(step["step"])
            acceptable = set(gold.get("acceptable_letters") or [])
            if not acceptable:
                result = self._evaluate_action({}, gold)
                result.update({"step": step_index, "status": "candidate_miss"})
                return result, {"step": step_index, "prediction": None}

            inputs = self._step_inputs(task, step)
            step_workflow = workflow_factory() if workflow_factory is not None else workflow
            try:
                output = await step_workflow.forward(**inputs)
                if not isinstance(output, dict) or output_key not in output:
                    raise KeyError(f"Workflow output is missing expected field {output_key!r}.")
                raw_prediction = output[output_key]
                result = self._evaluate_action(raw_prediction, gold)
                prediction = {
                    "step": step_index,
                    "prediction": str(raw_prediction),
                    "parsed": result["parsed"],
                }
                result.update({"step": step_index, "status": "scored"})
            except Exception as exc:
                result = self._evaluate_action({}, gold)
                result.update({"step": step_index, "status": "generation_error", "error": str(exc)})
                prediction = {
                    "step": step_index,
                    "prediction": None,
                    "error": str(exc),
                }
            return result, prediction

        action_outputs = await asyncio.gather(
            *[_run_step(step, gold) for step, gold in zip(steps, gold_actions)]
        )
        step_results = [result for result, _ in action_outputs]
        predictions = [prediction for _, prediction in action_outputs]

        evaluation = self._aggregate_task(step_results)
        evaluation["steps"] = step_results
        return {
            "inputs": {"task": task, "num_steps": len(steps)},
            "label": gold_actions,
            "prediction": json.dumps(predictions, ensure_ascii=False),
            "evaluation": evaluation,
            "score": evaluation["step_success_rate"],
            # Equal task weighting reproduces task-macro Step SR.
            "score_weight": 1,
            # Token normalization remains action-level and is separate from score
            # weighting in WorkflowRunner.
            "token_weight": max(1, len(steps)),
        }

    def aggregate_evaluation_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {
                "macro_element_acc": 0.0,
                "macro_action_f1": 0.0,
                "macro_op_f1": 0.0,
                "macro_step_success_rate": 0.0,
                "task_success_rate": 0.0,
                "macro_candidate_recall": 0.0,
                "n_tasks": 0,
                "n_steps": 0,
                "generation_errors": 0,
            }

        evaluations = [record.get("evaluation") or {} for record in records]
        count = len(records)

        def task_mean(key: str) -> float:
            return sum(float(evaluation.get(key, 0.0)) for evaluation in evaluations) / count

        return {
            "macro_element_acc": task_mean("element_acc"),
            "macro_action_f1": task_mean("action_f1"),
            # Alias the paper/repository terminology while retaining the existing
            # action_f1 name used by this integration.
            "macro_op_f1": task_mean("action_f1"),
            "macro_step_success_rate": task_mean("step_success_rate"),
            "task_success_rate": task_mean("task_success"),
            "macro_candidate_recall": task_mean("candidate_recall"),
            "n_tasks": count,
            "n_steps": sum(
                int(evaluation.get("n_steps", 0)) for evaluation in evaluations
            ),
            "generation_errors": sum(
                int(evaluation.get("generation_errors", 0)) for evaluation in evaluations
            ),
        }

    # ---------------------------------------------------------------- grounding

    def format_example_for_grounding(self, example: dict) -> str:
        lines = [
            f"  task: {example.get('task', '')}",
            f"  domain/subdomain: {example.get('domain', '')} / {example.get('subdomain', '')}",
            f"  num_steps: {example.get('num_steps', 0)}",
            "  GROUND TRUTH ACTION SEQUENCE:",
        ]
        for representation in example.get("action_reprs", []):
            lines.append(f"    - {representation}")
        return "\n".join(lines)


class DomainMind2WebBenchmark(Mind2Web):
    """Mind2Web public-train proxy filtered to one searchable top-level domain."""

    def __init__(self, domain: Optional[str] = None, path: str = None, mode: str = "test", **kwargs):
        self.domain_filter = domain
        super().__init__(path=path, mode=mode, **kwargs)
        if domain:
            self.name = f"{self.name}_{domain}"

    def _load_data(self):
        super()._load_data()
        if not self.domain_filter:
            return
        filtered = [
            example for example in (self._test_data or [])
            if example.get("domain") == self.domain_filter
        ]
        self._test_data = filtered
        logger.info(
            "Filtered Mind2Web to domain=%r: %d tasks",
            self.domain_filter,
            len(filtered),
        )
