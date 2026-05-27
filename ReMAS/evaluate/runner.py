from __future__ import annotations

import asyncio
import inspect
import logging
import random
import traceback
from dataclasses import dataclass
from typing import Any

import dspy
from pydantic import BaseModel

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.evaluate.utils import load_workflow_class, score_from_result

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
    n_errors: int
    avg_tokens: AvgTokens
    loser_selection_tokens: float = 0.0

    @staticmethod
    def merge(a: "EvalResult", b: "EvalResult") -> "EvalResult":
        n = a.n_examples + b.n_examples
        if n == 0:
            return a
        correct = a.accuracy * a.n_examples + b.accuracy * b.n_examples
        total_tok = a.avg_tokens.total * a.n_examples + b.avg_tokens.total * b.n_examples
        prompt_tok = a.avg_tokens.prompt * a.n_examples + b.avg_tokens.prompt * b.n_examples
        completion_tok = a.avg_tokens.completion * a.n_examples + b.avg_tokens.completion * b.n_examples
        return EvalResult(
            scenario_id=a.scenario_id,
            accuracy=correct / n,
            n_examples=n,
            n_errors=a.n_errors + b.n_errors,
            avg_tokens=AvgTokens(
                prompt=prompt_tok / n,
                completion=completion_tok / n,
                total=total_tok / n,
            ),
            loser_selection_tokens=a.loser_selection_tokens + b.loser_selection_tokens,
        )


# ─── Trace types ──────────────────────────────────────────────────────────────

@dataclass
class FailureTrace:
    inputs: dict
    prediction: str
    label: str


# ─── Per-example execution ────────────────────────────────────────────────────

def _run_one(module: Any, example: dict, benchmark: Benchmark) -> float | None:
    """Sync — called via asyncio.to_thread."""
    try:
        sig = inspect.signature(type(module).forward)
        params = [p for p in sig.parameters if p != "self"]
        kwargs = {p: example[p] for p in params if p in example}
        pred = module(**kwargs)

        output_key = (benchmark.get_output_keys() or ["answer"])[0]
        pred_text = str(getattr(pred, output_key, pred))

        label = benchmark.get_label(example)
        result = benchmark.evaluate(pred_text, label)
        return score_from_result(result)
    except Exception:
        logger.debug("Example evaluation failed", exc_info=True)
        return None


def _run_one_with_trace(
    module: Any, example: dict, benchmark: Benchmark
) -> tuple[float | None, FailureTrace | None]:
    """Like _run_one but returns a FailureTrace when the answer is wrong (score == 0)."""
    try:
        sig = inspect.signature(type(module).forward)
        params = [p for p in sig.parameters if p != "self"]
        kwargs = {p: example[p] for p in params if p in example}
        pred = module(**kwargs)

        output_key = (benchmark.get_output_keys() or ["answer"])[0]
        pred_text = str(getattr(pred, output_key, pred))
        label = benchmark.get_label(example)
        score = score_from_result(benchmark.evaluate(pred_text, label))

        trace = FailureTrace(inputs=kwargs, prediction=pred_text, label=label) if score == 0 else None
        return score, trace
    except Exception:
        logger.debug("Example evaluation failed", exc_info=True)
        return None, None


def _run_one_detailed(module: Any, example: dict, benchmark: Benchmark) -> dict[str, Any]:
    """Run one example and return the prediction, label, score, and error status."""
    example_id: Any = None
    label: Any = None
    kwargs: dict[str, Any] = {}
    output_key = (benchmark.get_output_keys() or ["answer"])[0]
    try:
        example_id = benchmark.get_id(example)
    except Exception:
        example_id = example.get("id") if isinstance(example, dict) else None

    try:
        label = benchmark.get_label(example)
        sig = inspect.signature(type(module).forward)
        params = [p for p in sig.parameters if p != "self"]
        kwargs = {p: example[p] for p in params if p in example}
        pred = module(**kwargs)

        pred_text = str(getattr(pred, output_key, pred))
        evaluation = benchmark.evaluate(pred_text, label)
        score = score_from_result(evaluation)
        return {
            "example_id": example_id,
            "inputs": kwargs,
            "label": label,
            "output_key": output_key,
            "prediction": pred_text,
            "score": score,
            "evaluation": evaluation,
            "error": None,
        }
    except Exception as exc:
        logger.debug("Example evaluation failed", exc_info=True)
        return {
            "example_id": example_id,
            "inputs": kwargs,
            "label": label,
            "output_key": output_key,
            "prediction": None,
            "score": 0.0,
            "evaluation": {},
            "error": str(exc),
        }


# ─── Runner ───────────────────────────────────────────────────────────────────

def _run_one_strict(module: Any, example: dict, benchmark: Benchmark) -> float:
    """Strict single-example run used to validate generated workflow code."""
    sig = inspect.signature(type(module).forward)
    params = [p for p in sig.parameters if p != "self"]
    kwargs = {p: example[p] for p in params if p in example}
    missing = [p for p in params if p not in kwargs]
    if missing:
        raise KeyError(f"Workflow forward() expects missing input field(s): {missing}")

    pred = module(**kwargs)
    output_keys = benchmark.get_output_keys() or []
    if output_keys:
        output_key = output_keys[0]
        if not hasattr(pred, output_key):
            raise AttributeError(f"Workflow prediction is missing expected output field '{output_key}'")
        pred_text = str(getattr(pred, output_key))
    else:
        pred_text = str(pred)

    label = benchmark.get_label(example)
    result = benchmark.evaluate(pred_text, label)
    return score_from_result(result)


class WorkflowRunner:
    """
    Evaluates a workflow against an MCQ dataset. Benchmark-agnostic —
    all domain logic is delegated to the Benchmark instance.

    Generation stack (seeder/compiler) uses async OpenAI for structured output.
    This runner uses dspy.LM because the compiled workflows are dspy.Module
    subclasses and require DSPy's runtime to execute.

    lm_kwargs: kwargs used to construct a fresh dspy.LM for each evaluation run.
    """

    def __init__(self, lm_kwargs: dict[str, Any], max_concurrent: int = 50) -> None:
        self._lm_kwargs = dict(lm_kwargs)
        self._max_concurrent = max_concurrent

    async def evaluate(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> EvalResult:
        """Evaluate from compiled code string — exec internally."""
        n = len(dataset)
        try:
            module = load_workflow_class(workflow_code)()
        except Exception:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            zero = AvgTokens(prompt=0.0, completion=0.0, total=0.0)
            return EvalResult(scenario_id=scenario_id, accuracy=0.0,
                              n_examples=n, n_errors=n, avg_tokens=zero)
        return await self._run(module, dataset, benchmark, scenario_id)

    async def evaluate_detailed(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> tuple[EvalResult, list[dict[str, Any]]]:
        """Evaluate compiled code and return per-example predictions and scores."""
        n = len(dataset)
        try:
            module = load_workflow_class(workflow_code)()
        except Exception as exc:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            zero = AvgTokens(prompt=0.0, completion=0.0, total=0.0)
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
                records.append(
                    {
                        "example_id": example_id,
                        "inputs": {},
                        "label": label,
                        "output_key": (benchmark.get_output_keys() or ["answer"])[0],
                        "prediction": None,
                        "score": 0.0,
                        "evaluation": {},
                        "error": str(exc),
                    }
                )
            return (
                EvalResult(scenario_id=scenario_id, accuracy=0.0, n_examples=n, n_errors=n, avg_tokens=zero),
                records,
            )

        return await self._run_detailed(module, dataset, benchmark, scenario_id)

    async def validate_workflow_code(
        self,
        workflow_code: str,
        example: dict | None,
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> None:
        try:
            module = load_workflow_class(workflow_code)()
        except Exception as exc:
            raise WorkflowValidationError("load", str(exc), traceback.format_exc()) from exc

        if example is None:
            return

        run_lm = dspy.LM(**self._lm_kwargs)
        try:
            with dspy.context(lm=run_lm):
                await asyncio.to_thread(_run_one_strict, module, example, benchmark)
        except Exception as exc:
            raise WorkflowValidationError("dry_run", str(exc), traceback.format_exc()) from exc

    async def evaluate_module(
        self,
        module: Any,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
    ) -> EvalResult:
        """Evaluate a live module (e.g. returned by PromptOptimizer)."""
        return await self._run(module, dataset, benchmark, scenario_id)

    async def evaluate_module_with_traces(
        self,
        module: Any,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
        max_traces: int = 3,
    ) -> tuple[EvalResult, list[FailureTrace]]:
        """Like evaluate_with_traces but accepts a live module instead of workflow code."""
        sem = asyncio.Semaphore(self._max_concurrent)
        run_lm = dspy.LM(**self._lm_kwargs)
        module_class = type(module)
        n = len(dataset)

        async def _one(ex: dict) -> tuple[float | None, FailureTrace | None]:
            m = module_class()
            async with sem:
                with dspy.context(lm=run_lm):
                    return await asyncio.to_thread(_run_one_with_trace, m, ex, benchmark)

        history_before = len(run_lm.history)
        raw: list[tuple[float | None, FailureTrace | None]] = list(
            await asyncio.gather(*[_one(ex) for ex in dataset])
        )
        new_history = run_lm.history[history_before:]

        scores = [score for score, _ in raw if score is not None]
        failures = [trace for _, trace in raw if trace is not None]
        accuracy = sum(scores) / n if n > 0 else 0.0

        prompt_total = sum(h.get("usage", {}).get("prompt_tokens", 0) for h in new_history)
        completion_total = sum(h.get("usage", {}).get("completion_tokens", 0) for h in new_history)
        divisor = n or 1

        eval_result = EvalResult(
            scenario_id=scenario_id,
            accuracy=accuracy,
            n_examples=n,
            n_errors=n - len(scores),
            avg_tokens=AvgTokens(
                prompt=prompt_total / divisor,
                completion=completion_total / divisor,
                total=(prompt_total + completion_total) / divisor,
            ),
        )
        sampled_traces = random.sample(failures, min(max_traces, len(failures)))
        return eval_result, sampled_traces

    async def evaluate_with_traces(
        self,
        workflow_code: str,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str = "",
        max_traces: int = 3,
    ) -> tuple[EvalResult, list[FailureTrace]]:
        """Evaluate from code string and collect up to max_traces failure examples.

        Failures are examples where the workflow ran without error but gave the
        wrong answer (score == 0).  Exceptions are not traces — they count as
        n_errors as usual.
        """
        n = len(dataset)
        try:
            module = load_workflow_class(workflow_code)()
        except Exception:
            logger.exception("Failed to load workflow class for scenario '%s'", scenario_id)
            zero = AvgTokens(prompt=0.0, completion=0.0, total=0.0)
            return EvalResult(scenario_id=scenario_id, accuracy=0.0,
                              n_examples=n, n_errors=n, avg_tokens=zero), []

        sem = asyncio.Semaphore(self._max_concurrent)
        run_lm = dspy.LM(**self._lm_kwargs)
        module_class = type(module)

        async def _one(ex: dict) -> tuple[float | None, FailureTrace | None]:
            m = module_class()
            async with sem:
                with dspy.context(lm=run_lm):
                    return await asyncio.to_thread(_run_one_with_trace, m, ex, benchmark)

        history_before = len(run_lm.history)
        raw: list[tuple[float | None, FailureTrace | None]] = list(
            await asyncio.gather(*[_one(ex) for ex in dataset])
        )
        new_history = run_lm.history[history_before:]

        scores = [score for score, _ in raw if score is not None]
        failures = [trace for _, trace in raw if trace is not None]
        accuracy = sum(scores) / n if n > 0 else 0.0

        prompt_total = sum(h.get("usage", {}).get("prompt_tokens", 0) for h in new_history)
        completion_total = sum(h.get("usage", {}).get("completion_tokens", 0) for h in new_history)
        divisor = n or 1

        eval_result = EvalResult(
            scenario_id=scenario_id,
            accuracy=accuracy,
            n_examples=n,
            n_errors=n - len(scores),
            avg_tokens=AvgTokens(
                prompt=prompt_total / divisor,
                completion=completion_total / divisor,
                total=(prompt_total + completion_total) / divisor,
            ),
        )
        sampled_traces = random.sample(failures, min(max_traces, len(failures)))
        return eval_result, sampled_traces

    async def _run(
        self,
        module: Any,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str,
    ) -> EvalResult:
        sem = asyncio.Semaphore(self._max_concurrent)
        n = len(dataset)
        run_lm = dspy.LM(**self._lm_kwargs)

        module_class = type(module)

        async def _one(ex: dict) -> float | None:
            m = module_class()
            async with sem:
                with dspy.context(lm=run_lm):
                    return await asyncio.to_thread(_run_one, m, ex, benchmark)

        history_before = len(run_lm.history)
        raw: list[float | None] = list(await asyncio.gather(*[_one(ex) for ex in dataset]))
        new_history = run_lm.history[history_before:]

        scores = [r for r in raw if r is not None]
        accuracy = sum(scores) / n if n > 0 else 0.0

        prompt_total = sum(h.get("usage", {}).get("prompt_tokens", 0) for h in new_history)
        completion_total = sum(h.get("usage", {}).get("completion_tokens", 0) for h in new_history)
        divisor = n or 1

        return EvalResult(
            scenario_id=scenario_id,
            accuracy=accuracy,
            n_examples=n,
            n_errors=n - len(scores),
            avg_tokens=AvgTokens(
                prompt=prompt_total / divisor,
                completion=completion_total / divisor,
                total=(prompt_total + completion_total) / divisor,
            ),
        )

    async def _run_detailed(
        self,
        module: Any,
        dataset: list[dict],
        benchmark: Benchmark,
        scenario_id: str,
    ) -> tuple[EvalResult, list[dict[str, Any]]]:
        sem = asyncio.Semaphore(self._max_concurrent)
        n = len(dataset)
        run_lm = dspy.LM(**self._lm_kwargs)
        module_class = type(module)

        async def _one(ex: dict) -> dict[str, Any]:
            m = module_class()
            async with sem:
                with dspy.context(lm=run_lm):
                    return await asyncio.to_thread(_run_one_detailed, m, ex, benchmark)

        history_before = len(run_lm.history)
        records: list[dict[str, Any]] = list(await asyncio.gather(*[_one(ex) for ex in dataset]))
        new_history = run_lm.history[history_before:]

        n_errors = sum(1 for record in records if record.get("error") is not None)
        accuracy = sum(float(record.get("score") or 0.0) for record in records) / n if n > 0 else 0.0

        prompt_total = sum(h.get("usage", {}).get("prompt_tokens", 0) for h in new_history)
        completion_total = sum(h.get("usage", {}).get("completion_tokens", 0) for h in new_history)
        divisor = n or 1

        return (
            EvalResult(
                scenario_id=scenario_id,
                accuracy=accuracy,
                n_examples=n,
                n_errors=n_errors,
                avg_tokens=AvgTokens(
                    prompt=prompt_total / divisor,
                    completion=completion_total / divisor,
                    total=(prompt_total + completion_total) / divisor,
                ),
            ),
            records,
        )
