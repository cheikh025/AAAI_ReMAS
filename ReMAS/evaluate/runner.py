from __future__ import annotations

import asyncio
import inspect
import logging
import random
import traceback
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.evaluate.utils import load_workflow_class, score_from_result
from ReMAS.execution.agent import LLMAgent, TraceCollector

logger = logging.getLogger(__name__)


class WorkflowValidationError(RuntimeError):
    def __init__(self, stage: str, message: str, traceback_text: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.traceback_text = traceback_text


# ─── Result types ─────────────────────────────────────────────────────────────

class AvgTokens(BaseModel):
    prompt: float
    completion: float
    total: float


class EvalResult(BaseModel):
    scenario_id: str
    accuracy: float
    n_examples: int
    n_scored_units: int | None = None
    n_token_units: int | None = None
    n_errors: int
    avg_tokens: AvgTokens
    metrics: dict[str, Any] = Field(default_factory=dict)


# ─── Trace types ──────────────────────────────────────────────────────────────

@dataclass
class FailureTrace:
    inputs: dict
    prediction: str | None
    label: Any
    evaluation: dict[str, Any]
    extracted_prediction: str | None
    extracted_label: str | None
    error: str | None
    trace: list[dict[str, Any]]


# ─── Per-example execution ────────────────────────────────────────────────────

def _forward_params(workflow_class: type) -> list[str]:
    sig = inspect.signature(workflow_class.forward)
    return [p for p in sig.parameters if p != "self"]


def _extract_output(out: Any, output_key: str) -> str:
    if isinstance(out, dict):
        if output_key in out:
            return str(out[output_key])
        return str(out)
    return str(out)


def _extract_benchmark_answer(benchmark: Benchmark, text: Any) -> str | None:
    if text is None:
        return None
    for method_name in ("extract_answer", "extract_answer_letter"):
        method = getattr(benchmark, method_name, None)
        if not callable(method):
            continue
        try:
            extracted = method(str(text))
        except Exception:
            continue
        if extracted is not None:
            return str(extracted)
    return None


def _bind_trace(workflow: Any, collector: TraceCollector) -> None:
    for name, value in vars(workflow).items():
        if isinstance(value, LLMAgent):
            value.bind_trace(collector, name)


def _score_weight_for_example(benchmark: Benchmark, example: dict) -> int:
    method = getattr(benchmark, "score_weight_for_example", None)
    if not callable(method):
        return 1
    try:
        return max(0, int(method(example)))
    except Exception:
        return 1


def _token_weight_for_example(benchmark: Benchmark, example: dict) -> int:
    method = getattr(benchmark, "token_weight_for_example", None)
    if not callable(method):
        return _score_weight_for_example(benchmark, example)
    try:
        return max(0, int(method(example)))
    except Exception:
        return _score_weight_for_example(benchmark, example)


async def _run_one(
    workflow_class: type,
    client: LLMClient,
    example: dict,
    benchmark: Benchmark,
    output_key: str,
) -> dict[str, Any]:
    """Run one example. Never raises — failures are captured in the record."""
    example_id: Any = None
    try:
        example_id = benchmark.get_id(example)
    except Exception:
        example_id = example.get("id") if isinstance(example, dict) else None

    label: Any = None
    kwargs: dict[str, Any] = {}
    collector = TraceCollector()
    try:
        label = benchmark.get_label(example)
        params = _forward_params(workflow_class)
        kwargs = {p: example[p] for p in params if p in example}
        workflow = workflow_class(lm=client)
        _bind_trace(workflow, collector)
        custom_runner = getattr(benchmark, "run_workflow_example", None)
        if callable(custom_runner):
            custom_kwargs: dict[str, Any] = {}
            if "workflow_factory" in inspect.signature(custom_runner).parameters:
                initial_workflow_available = True

                def workflow_factory() -> Any:
                    nonlocal initial_workflow_available
                    if initial_workflow_available:
                        initial_workflow_available = False
                        return workflow
                    instance = workflow_class(lm=client)
                    _bind_trace(instance, collector)
                    return instance

                custom_kwargs["workflow_factory"] = workflow_factory
            custom = await custom_runner(workflow, example, output_key, **custom_kwargs)
            kwargs = custom.get("inputs", kwargs)
            label = custom.get("label", label)
            pred_text = str(custom.get("prediction", ""))
            evaluation = custom["evaluation"]
            score = float(custom.get("score", score_from_result(evaluation)))
            score_weight = max(0, int(custom.get("score_weight", 1)))
            token_weight = max(0, int(custom.get("token_weight", score_weight)))
        else:
            out = await workflow.forward(**kwargs)
            pred_text = _extract_output(out, output_key)
            evaluation = benchmark.evaluate(pred_text, label)
            score = score_from_result(evaluation)
            score_weight = 1
            token_weight = 1
        return {
            "example_id": example_id,
            "inputs": kwargs,
            "label": label,
            "output_key": output_key,
            "prediction": pred_text,
            "extracted_prediction": _extract_benchmark_answer(benchmark, pred_text),
            "extracted_label": _extract_benchmark_answer(benchmark, label),
            "score": score,
            "score_weight": score_weight,
            "token_weight": token_weight,
            "evaluation": evaluation,
            "error": None,
            "trace": collector.to_list(),
        }
    except Exception as exc:
        logger.debug("Example evaluation failed", exc_info=True)
        return {
            "example_id": example_id,
            "inputs": kwargs,
            "label": label,
            "output_key": output_key,
            "prediction": None,
            "extracted_prediction": None,
            "extracted_label": _extract_benchmark_answer(benchmark, label),
            "score": 0.0,
            "score_weight": _score_weight_for_example(benchmark, example),
            "token_weight": _token_weight_for_example(benchmark, example),
            "evaluation": {},
            "error": str(exc),
            "trace": collector.to_list(),
        }


async def _run_one_strict(
    workflow_class: type,
    client: LLMClient,
    example: dict,
    benchmark: Benchmark,
) -> float:
    """Strict single-example run used to validate generated workflow code."""
    params = _forward_params(workflow_class)
    kwargs = {p: example[p] for p in params if p in example}
    custom_validator = getattr(benchmark, "validate_workflow_example", None)
    if callable(custom_validator):
        workflow = workflow_class(lm=client)
        output_keys = benchmark.get_output_keys() or []
        output_key = output_keys[0] if output_keys else ""
        await custom_validator(workflow, example, output_key)
        return 0.0

    missing = [p for p in params if p not in kwargs]
    if missing:
        raise KeyError(f"Workflow forward() expects missing input field(s): {missing}")

    workflow = workflow_class(lm=client)
    out = await workflow.forward(**kwargs)

    output_keys = benchmark.get_output_keys() or []
    if output_keys:
        output_key = output_keys[0]
        if not isinstance(out, dict) or output_key not in out:
            raise KeyError(f"Workflow output is missing expected field '{output_key}'")
    elif not isinstance(out, (dict, str)):
        raise TypeError(f"Workflow forward() must return a dict; got {type(out).__name__}")

    label = benchmark.get_label(example)
    pred_text = _extract_output(out, output_keys[0] if output_keys else "")
    return score_from_result(benchmark.evaluate(pred_text, label))


def _trace_from_record(record: dict[str, Any]) -> FailureTrace | None:
    if record["error"] is not None or float(record.get("score", 0.0)) < 1.0:
        return FailureTrace(
            inputs=record["inputs"],
            prediction=record["prediction"],
            label=record["label"],
            evaluation=record.get("evaluation", {}),
            extracted_prediction=record.get("extracted_prediction"),
            extracted_label=record.get("extracted_label"),
            error=record.get("error"),
            trace=record.get("trace", []),
        )
    return None


def sample_failure_traces(
    records: list[dict[str, Any]],
    scenario_id: str,
    max_traces: int = 3,
) -> list[FailureTrace]:
    """Sample up to max_traces failure traces from per-example records."""
    failures = [t for t in (_trace_from_record(r) for r in records) if t is not None]
    return random.Random(scenario_id).sample(failures, min(max_traces, len(failures)))


# ─── Runner ───────────────────────────────────────────────────────────────────

class WorkflowRunner:
    """
    Evaluates a compiled workflow against a dataset. Benchmark-agnostic — all
    domain logic is delegated to the Benchmark instance.

    Workflows are plain classes whose async forward() returns a dict of output
    fields. Each evaluation builds one LLMClient from the executor LLMConfig,
    shared across the run. The api_sem gates actual LLM calls, including calls
    made concurrently inside one benchmark example.
    """

    def __init__(
        self,
        executor_config: LLMConfig,
        api_sem: asyncio.Semaphore | None = None,
    ) -> None:
        self._executor_config = executor_config
        self._api_sem = api_sem

    def _new_client(self) -> LLMClient:
        return LLMClient(self._executor_config, api_sem=self._api_sem)

    @staticmethod
    def result_from_records(
        records: list[dict[str, Any]],
        tokens: dict[str, int],
        scenario_id: str,
        n: int,
        benchmark: Benchmark,
    ) -> EvalResult:
        n_errors = sum(1 for r in records if r["error"] is not None)
        score_weights = [max(0, int(r.get("score_weight", 1))) for r in records]
        scored_units = sum(score_weights)
        weighted_score = sum(
            float(record.get("score", 0.0)) * weight
            for record, weight in zip(records, score_weights)
        )
        accuracy = weighted_score / scored_units if scored_units > 0 else 0.0
        token_units = sum(max(0, int(record.get("token_weight", 1))) for record in records)
        divisor = token_units or 1
        metrics: dict[str, Any] = {}
        aggregate = getattr(benchmark, "aggregate_evaluation_records", None)
        if callable(aggregate):
            try:
                metrics = dict(aggregate(records) or {})
            except Exception:
                logger.exception("Benchmark metric aggregation failed for scenario '%s'", scenario_id)
        return EvalResult(
            scenario_id=scenario_id,
            accuracy=accuracy,
            n_examples=n,
            n_scored_units=scored_units,
            n_token_units=token_units,
            n_errors=n_errors,
            avg_tokens=AvgTokens(
                prompt=tokens["prompt_tokens"] / divisor,
                completion=tokens["completion_tokens"] / divisor,
                total=tokens["total"] / divisor,
            ),
            metrics=metrics,
        )

    @staticmethod
    def _zero_result(
        scenario_id: str,
        n: int,
        n_scored_units: int | None = None,
        n_token_units: int | None = None,
    ) -> EvalResult:
        return EvalResult(
            scenario_id=scenario_id,
            accuracy=0.0,
            n_examples=n,
            n_scored_units=n_scored_units if n_scored_units is not None else n,
            n_token_units=n_token_units if n_token_units is not None else n,
            n_errors=n,
            avg_tokens=AvgTokens(prompt=0.0, completion=0.0, total=0.0),
            metrics={},
        )

    async def _gather_records(
        self,
        workflow_class: type,
        dataset: list[dict],
        benchmark: Benchmark,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        client = self._new_client()
        output_key = (benchmark.get_output_keys() or ["answer"])[0]

        records = list(
            await asyncio.gather(
                *[_run_one(workflow_class, client, ex, benchmark, output_key) for ex in dataset]
            )
        )
        return records, client.total_tokens()

    async def evaluate(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> EvalResult:
        n = len(dataset)
        n_scored_units = sum(
            _score_weight_for_example(benchmark, example) for example in dataset
        )
        n_token_units = sum(
            _token_weight_for_example(benchmark, example) for example in dataset
        )
        try:
            workflow_class = load_workflow_class(workflow_code)
        except Exception:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            return self._zero_result(scenario_id, n, n_scored_units, n_token_units)

        records, tokens = await self._gather_records(workflow_class, dataset, benchmark)
        return self.result_from_records(records, tokens, scenario_id, n, benchmark)

    async def evaluate_with_traces(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
        max_traces: int = 3,
    ) -> tuple[EvalResult, list[FailureTrace]]:
        n = len(dataset)
        n_scored_units = sum(
            _score_weight_for_example(benchmark, example) for example in dataset
        )
        n_token_units = sum(
            _token_weight_for_example(benchmark, example) for example in dataset
        )
        try:
            workflow_class = load_workflow_class(workflow_code)
        except Exception:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            return self._zero_result(scenario_id, n, n_scored_units, n_token_units), []

        records, tokens = await self._gather_records(workflow_class, dataset, benchmark)
        result = self.result_from_records(records, tokens, scenario_id, n, benchmark)
        return result, sample_failure_traces(records, scenario_id, max_traces)

    async def evaluate_detailed(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> tuple[EvalResult, list[dict[str, Any]]]:
        result, records, _tokens = await self.evaluate_records(
            workflow_code, dataset, benchmark, scenario_id
        )
        return result, records

    async def evaluate_records(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> tuple[EvalResult, list[dict[str, Any]], dict[str, int]]:
        """Evaluate and also return per-example records and raw token totals.

        The token dict lets callers merge results from staged evaluations of
        disjoint dataset subsets via result_from_records().
        """
        n = len(dataset)
        n_scored_units = sum(
            _score_weight_for_example(benchmark, example) for example in dataset
        )
        n_token_units = sum(
            _token_weight_for_example(benchmark, example) for example in dataset
        )
        output_key = (benchmark.get_output_keys() or ["answer"])[0]
        try:
            workflow_class = load_workflow_class(workflow_code)
        except Exception as exc:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            records: list[dict[str, Any]] = []
            for ex in dataset:
                try:
                    example_id = benchmark.get_id(ex)
                except Exception:
                    example_id = ex.get("id") if isinstance(ex, dict) else None
                try:
                    label = benchmark.get_label(ex)
                except Exception:
                    label = None
                records.append({
                    "example_id": example_id,
                    "inputs": {},
                    "label": label,
                    "output_key": output_key,
                    "prediction": None,
                    "extracted_prediction": None,
                    "extracted_label": _extract_benchmark_answer(benchmark, label),
                    "score": 0.0,
                    "score_weight": _score_weight_for_example(benchmark, ex),
                    "token_weight": _token_weight_for_example(benchmark, ex),
                    "evaluation": {},
                    "error": str(exc),
                    "trace": [],
                })
            return (
                self._zero_result(scenario_id, n, n_scored_units, n_token_units),
                records,
                {"prompt_tokens": 0, "completion_tokens": 0, "total": 0},
            )

        records, tokens = await self._gather_records(workflow_class, dataset, benchmark)
        result = self.result_from_records(records, tokens, scenario_id, n, benchmark)
        return result, records, tokens

    async def validate_workflow_code(
        self,
        workflow_code: str,
        example: dict | None,
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> None:
        try:
            workflow_class = load_workflow_class(workflow_code)
        except Exception as exc:
            raise WorkflowValidationError("load", str(exc), traceback.format_exc()) from exc

        if example is None:
            return

        client = self._new_client()
        try:
            await _run_one_strict(workflow_class, client, example, benchmark)
        except Exception as exc:
            raise WorkflowValidationError("dry_run", str(exc), traceback.format_exc()) from exc
