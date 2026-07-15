"""Offline Mind2Web benchmark (text-only, task-level teacher-forced episodes).

Source: osunlp/Mind2Web (HuggingFace), train split only (1,009 tasks) — the publicly
downloadable text split. The official cross-task/website/domain test sets are gated.

Formulation (offline MindAct-style, but task-level):
  * One example = one whole web task (an episode).
  * Each task carries an ordered list of action steps. For every step the model is
    given the task, the gold previous actions (teacher forcing), and a lettered
    multiple-choice list of candidate elements (the gold element plus sampled
    distractors). The model must pick the element letter and predict the operation
    (CLICK / TYPE / SELECT) and its value.
  * Raw/cleaned HTML is intentionally discarded — the candidate list IS the offline
    formulation and keeps each step within the token budget.

Metrics (all emitted by evaluate(); see the metric ladder):
  * element_acc       — fraction of steps with the correct target element
  * op_f1             — token-level F1 of operation+value, averaged over steps
  * step_success_rate — fraction of steps where element AND operation+value match
  * task_success      — 1.0 only if EVERY step succeeds, else 0.0 (strict Task SR)

`accuracy` is aliased to `task_success` so ReMAS's score_from_result() drives
evolutionary fitness off the strict whole-task success rate. The remaining metrics
are reported for inspection.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from typing import Any, List, Optional

from .benchmark import Benchmark

logger = logging.getLogger(__name__)

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Attribute allowlist for rendering a candidate element. An allowlist (rather than a
# denylist) guarantees annotation markers such as `data_pw_testid_buckeye_candidate`
# — which only appear on the GOLD element — never leak into the model's options.
_ALLOWED_ATTRS = (
    "id", "class", "name", "type", "role", "value", "placeholder",
    "title", "alt", "aria-label", "aria_label", "label", "href", "text",
)

_ATTR_MAX_CHARS = 80          # per-attribute truncation
_DEFAULT_N_CANDIDATES = 20    # gold + distractors per step (MindAct uses ~50)


def _parse_attrs(attr_str: Any) -> dict:
    if isinstance(attr_str, dict):
        return attr_str
    if not attr_str:
        return {}
    try:
        return json.loads(attr_str)
    except (json.JSONDecodeError, TypeError):
        return {}


def _trim(value: Any) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= _ATTR_MAX_CHARS else text[:_ATTR_MAX_CHARS] + "…"


def _candidate_desc(candidate: dict) -> str:
    """Compact, leakage-safe textual descriptor of one candidate element."""
    tag = candidate.get("tag", "element")
    attrs = _parse_attrs(candidate.get("attributes"))
    parts = [f"<{tag}"]
    for key in _ALLOWED_ATTRS:
        if key in attrs and str(attrs[key]).strip():
            parts.append(f'{key}="{_trim(attrs[key])}"')
    return " ".join(parts) + ">"


def _normalize_value(value: Any) -> str:
    return " ".join(str(value or "").split()).strip().lower()


def _op_tokens(op: str, value: str) -> list[str]:
    return [op.lower()] + _normalize_value(value).split()


def _token_f1(pred: list[str], gold: list[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = 0
    gold_pool = list(gold)
    for tok in pred:
        if tok in gold_pool:
            gold_pool.remove(tok)
            common += 1
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(gold)
    return 2 * precision * recall / (precision + recall)


class Mind2Web(Benchmark):
    """Offline, text-only Mind2Web benchmark over whole-task episodes."""

    def __init__(
        self,
        path: str = None,
        mode: str = "test",
        n_candidates: int = _DEFAULT_N_CANDIDATES,
        candidate_seed: int = 0,
        **kwargs,
    ):
        self.n_candidates = n_candidates
        self.candidate_seed = candidate_seed
        path = os.path.expanduser(path or "~/.ReMAS/data/mind2web")
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    # ── Loading ────────────────────────────────────────────────────────────────

    def _load_data(self):
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("The 'datasets' package is required. Install it with: pip install datasets")

        cache_dir = os.path.join(self.path, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        logger.info("Loading Mind2Web dataset from HuggingFace (osunlp/Mind2Web, train split) ...")
        ds = load_dataset("osunlp/Mind2Web", split="train", cache_dir=cache_dir)

        data: list[dict] = []
        for row in ds:
            example = self._build_example(row)
            if example is not None:
                data.append(example)

        # Only the train split is publicly downloadable; expose it as the test pool
        # so the optimizer (which samples mode="test") and held-out eval can use it.
        self._test_data = data
        self._train_data = None
        self._dev_data = None
        logger.info(f"Mind2Web loaded: {len(data)} tasks (HTML discarded; offline candidate-list form)")

    def _build_example(self, row: dict) -> Optional[dict]:
        """Flatten one task into a compact, HTML-free example. Returns None if no
        step has a usable gold candidate."""
        rng = random.Random(f"{self.candidate_seed}:{row.get('annotation_id', '')}")
        action_reprs: list[str] = list(row.get("action_reprs") or [])

        steps: list[dict] = []
        gold: list[dict] = []
        for idx, action in enumerate(row.get("actions") or []):
            built = self._build_step(action, idx, action_reprs, rng)
            if built is None:
                continue  # step has no gold candidate in the cleaned DOM — unscorable
            step_obj, gold_obj = built
            steps.append(step_obj)
            gold.append(gold_obj)

        if not steps:
            return None

        # Renumber steps contiguously after dropping unscorable ones.
        for new_idx, (step_obj, gold_obj) in enumerate(zip(steps, gold)):
            step_obj["step"] = new_idx
            gold_obj["step"] = new_idx

        return {
            "id": row.get("annotation_id", ""),
            "task": row.get("confirmed_task", ""),
            "domain": row.get("domain", ""),
            "subdomain": row.get("subdomain", ""),
            "website": row.get("website", ""),
            "num_steps": len(steps),
            "action_reprs": action_reprs,
            # `steps` is the workflow input: a JSON string the generated code embeds
            # or json.loads()-es. It contains NO gold information.
            "steps": json.dumps(steps, ensure_ascii=False),
            # Gold kept for scoring only; never passed to forward().
            "gold_actions": gold,
        }

    def _build_step(
        self,
        action: dict,
        idx: int,
        action_reprs: list[str],
        rng: random.Random,
    ) -> Optional[tuple[dict, dict]]:
        pos = action.get("pos_candidates") or []
        if not pos:
            return None
        gold_cand = pos[0]
        negs = list(action.get("neg_candidates") or [])

        k = max(0, self.n_candidates - 1)
        chosen_negs = rng.sample(negs, min(k, len(negs)))
        options = [gold_cand] + chosen_negs
        rng.shuffle(options)

        gold_node = str(gold_cand.get("backend_node_id"))
        gold_letter = None
        lines = []
        for i, cand in enumerate(options):
            letter = _LETTERS[i]
            lines.append(f"{letter}) {_candidate_desc(cand)}")
            if str(cand.get("backend_node_id")) == gold_node:
                gold_letter = letter
        if gold_letter is None:  # defensive: gold not placed
            return None

        operation = action.get("operation") or {}
        op = str(operation.get("op", "CLICK")).upper()
        value = operation.get("value", "") or ""

        step_obj = {
            "step": idx,
            "previous_actions": action_reprs[:idx],
            "candidates": "\n".join(lines),
        }
        gold_obj = {"step": idx, "letter": gold_letter, "op": op, "value": value}
        return step_obj, gold_obj

    # ── Benchmark contract ─────────────────────────────────────────────────────

    def _get_id(self, example: Any) -> Any:
        return example["id"]

    def _get_label(self, example: Any) -> Any:
        return example["gold_actions"]

    def get_input_keys(self) -> List[str]:
        return ["task", "steps"]

    def get_output_keys(self) -> List[str]:
        return ["actions"]

    # ── Prediction parsing ─────────────────────────────────────────────────────

    @staticmethod
    def _parse_prediction(text: Any) -> list[dict]:
        """Best-effort parse of the workflow's `actions` output into a list of
        per-step action dicts. Tolerant of JSON, json-with-noise, and python-reprs."""
        if isinstance(text, list):
            raw = text
        else:
            raw = Mind2Web._loads_loose(str(text))
        if not isinstance(raw, list):
            return []
        actions = []
        for item in raw:
            if isinstance(item, dict):
                actions.append(item)
        return actions

    @staticmethod
    def _loads_loose(text: str) -> Any:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
        for loader in (json.loads,):
            try:
                return loader(text)
            except Exception:
                pass
        try:
            from json_repair import repair_json
            return repair_json(text, return_objects=True, skip_json_loads=True)
        except Exception:
            pass
        # Fall back to extracting the first [...] block.
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                try:
                    import ast
                    return ast.literal_eval(m.group(0))
                except Exception:
                    return None
        return None

    @staticmethod
    def _field(item: dict, *keys: str) -> str:
        for key in keys:
            for variant in (key, key.lower(), key.upper(), key.capitalize()):
                if variant in item and item[variant] is not None:
                    return str(item[variant])
        return ""

    @staticmethod
    def _extract_letter(raw: str) -> str:
        raw = raw.strip()
        m = re.search(r"[A-Z]", raw.upper())
        return m.group(0) if m else ""

    # ── Evaluation ─────────────────────────────────────────────────────────────

    def evaluate(self, prediction: Any, label: Any) -> dict:
        gold: list[dict] = label or []
        n = len(gold)
        if n == 0:
            return {"accuracy": 0.0, "task_success": 0.0, "step_success_rate": 0.0,
                    "element_acc": 0.0, "op_f1": 0.0, "n_steps": 0}

        pred = self._parse_prediction(prediction)
        # Align predicted actions to gold steps by the explicit "step" index when
        # present, else positionally.
        pred_by_step: dict[int, dict] = {}
        for i, item in enumerate(pred):
            step_idx = item.get("step", item.get("Step"))
            try:
                step_idx = int(step_idx)
            except (TypeError, ValueError):
                step_idx = i
            pred_by_step.setdefault(step_idx, item)

        ele_hits = 0
        step_hits = 0
        f1_sum = 0.0
        for g in gold:
            p = pred_by_step.get(g["step"], {})
            pred_letter = self._extract_letter(self._field(p, "element", "letter", "choice", "answer", "option"))
            pred_op = self._field(p, "operation", "op", "action").upper()
            pred_value = self._field(p, "value", "text", "input")

            element_ok = bool(pred_letter) and pred_letter == g["letter"]
            op_ok = pred_op == g["op"]
            value_ok = (g["op"] == "CLICK") or (_normalize_value(pred_value) == _normalize_value(g["value"]))

            if element_ok:
                ele_hits += 1
            if element_ok and op_ok and value_ok:
                step_hits += 1
            f1_sum += _token_f1(_op_tokens(pred_op, pred_value), _op_tokens(g["op"], g["value"]))

        element_acc = ele_hits / n
        step_success_rate = step_hits / n
        op_f1 = f1_sum / n
        task_success = 1.0 if step_hits == n else 0.0

        return {
            "accuracy": task_success,          # drives ReMAS fitness (strict Task SR)
            "task_success": task_success,
            "step_success_rate": step_success_rate,
            "element_acc": element_acc,
            "op_f1": op_f1,
            "n_steps": n,
        }

    # ── Grounding ──────────────────────────────────────────────────────────────

    def format_example_for_grounding(self, example: dict) -> str:
        lines = [
            f"  task: {example.get('task', '')}",
            f"  domain/subdomain: {example.get('domain', '')} / {example.get('subdomain', '')}",
            f"  num_steps: {example.get('num_steps', 0)}",
            "  GROUND TRUTH ACTION SEQUENCE:",
        ]
        for repr_str in example.get("action_reprs", []):
            lines.append(f"    - {repr_str}")
        return "\n".join(lines)


class DomainMind2WebBenchmark(Mind2Web):
    """Mind2Web filtered to a single top-level domain (e.g. 'Travel', 'Shopping')."""

    def __init__(self, domain: Optional[str] = None, path: str = None, mode: str = "test", **kwargs):
        self.domain_filter = domain
        super().__init__(path=path, mode=mode, **kwargs)
        if domain:
            self.name = f"{self.name}_{domain}"

    def _filter_data(self, data: Optional[List[dict]]) -> Optional[List[dict]]:
        if not data:
            return None
        filtered = [ex for ex in data if ex.get("domain") == self.domain_filter]
        return filtered if filtered else None

    def _load_data(self):
        super()._load_data()
        if self.domain_filter:
            self._test_data = self._filter_data(self._test_data)
            test_n = len(self._test_data) if self._test_data else 0
            logger.info(f"Filtered Mind2Web to domain='{self.domain_filter}': {test_n} tasks")
