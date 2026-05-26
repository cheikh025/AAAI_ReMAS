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


def _apply_pot_thread_safe_patch() -> None:
    """
    ProgramOfThought stores self.interpreter (a deno subprocess) and calls
    shutdown() at the end of every forward() call, making the same instance
    unusable on the next call. Concurrent threads also race on self.interpreter.

    Fix: give each _execute_code call its own PythonInterpreter local variable
    so no interpreter is ever shared across calls or threads. A no-op object
    replaces self.interpreter so forward()'s shutdown() calls are harmless.
    """
    import json

    from dspy.primitives.code_interpreter import FinalOutput
    from dspy.primitives.python_interpreter import PythonInterpreter

    class _NoOpInterpreter:
        def shutdown(self) -> None:
            pass

    _orig_init = dspy.ProgramOfThought.__init__

    def _init(self, signature, max_iters: int = 3, interpreter=None) -> None:
        _orig_init(self, signature, max_iters, interpreter=_NoOpInterpreter())

    def _execute_code(self, code: str):
        if not code:
            return None, "Error: Empty code before execution."
        interp = PythonInterpreter()
        try:
            result = interp.execute(code)
            if isinstance(result, FinalOutput):
                result = result.output
            return json.dumps(result), None
        except Exception as e:
            return None, str(e)
        finally:
            interp.shutdown()

    dspy.ProgramOfThought.__init__ = _init
    dspy.ProgramOfThought._execute_code = _execute_code
    logger.debug("ProgramOfThought patched: per-call interpreter, thread-safe.")


_apply_pot_thread_safe_patch()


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
