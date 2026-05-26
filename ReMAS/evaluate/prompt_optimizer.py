from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import dspy
from dspy import Example

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.evaluate.utils import load_workflow_class, score_from_result

logger = logging.getLogger(__name__)
BENCHMARK_LABEL_KEY = "benchmark_label"


def build_trainset(examples: list[dict], benchmark: Benchmark) -> list[Example]:
    """Convert benchmark dicts to dspy.Example objects using the benchmark key contract."""
    input_keys = benchmark.get_input_keys() or []
    output_keys = benchmark.get_output_keys() or []
    all_keys = input_keys + output_keys
    trainset: list[Example] = []
    for ex in examples:
        # Ground-truth labels come from the benchmark API, not necessarily the
        # same field name as the workflow output.
        payload = {k: ex[k] for k in all_keys if k in ex}
        payload[BENCHMARK_LABEL_KEY] = benchmark.get_label(ex)
        trainset.append(Example(**payload).with_inputs(*input_keys))
    return trainset


def make_metric(benchmark: Benchmark):
    """Return an optimizer-compatible metric backed by benchmark.evaluate()."""
    output_key = (benchmark.get_output_keys() or ["answer"])[0]

    def metric(example: Any, pred: Any, trace: Any | None = None) -> float:
        # MIPRO/BootstrapFewShot may pass a third positional trace argument.
        pred_text = str(getattr(pred, output_key, pred))
        label = getattr(example, BENCHMARK_LABEL_KEY, None)
        if label is None:
            return 0.0
        result = benchmark.evaluate(pred_text, label)
        return score_from_result(result)

    return metric


class PromptOptimizer:
    """
    Very-light MIPROv2 wrapper.

    This keeps the existing selector contract intact while replacing COPRO with
    a tiny instruction-only optimization:
    - 2 instruction candidates
    - 2 trials
    - no few-shot demo search
    - no minibatching

    All optimizer calls are funneled through a dedicated single-thread executor
    so optimization remains serialized while the rest of the pipeline can stay
    parallel.
    """

    def __init__(
        self,
        prompt_lm: dspy.LM,
        task_lm: dspy.LM,
        enabled: bool = True,
        num_candidates: int = 2,
        num_threads: int = 5,
        num_trials: int = 2,
        init_temperature: float = 1.0,
        program_aware_proposer: bool = True,
        data_aware_proposer: bool = False,
        tip_aware_proposer: bool = False,
        fewshot_aware_proposer: bool = False,
    ) -> None:
        self._prompt_lm = prompt_lm
        self._task_lm = task_lm
        self._enabled = enabled
        self._num_candidates = num_candidates
        self._num_threads = num_threads
        self._num_trials = num_trials
        self._init_temperature = init_temperature
        self._program_aware_proposer = program_aware_proposer
        self._data_aware_proposer = data_aware_proposer
        self._tip_aware_proposer = tip_aware_proposer
        self._fewshot_aware_proposer = fewshot_aware_proposer
        self._executor = (
            ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ReMAS-mipro",
            )
            if enabled
            else None
        )

    def optimize(
        self,
        workflow_code: str,
        trainset: list[Example],
        benchmark: Benchmark,
    ) -> dspy.Module:
        WorkflowClass = load_workflow_class(workflow_code)
        try:
            workflow = WorkflowClass()
        except Exception as exc:
            raise RuntimeError(f"Workflow instantiation failed: {exc}") from exc

        if not self._enabled:
            logger.info("Prompt optimization disabled; using compiled workflow as-is.")
            return workflow

        if not trainset:
            logger.warning("Skipping MIPROv2 because the optimization trainset is empty.")
            return workflow

        optimizer = dspy.MIPROv2(
            metric=make_metric(benchmark),
            prompt_model=self._prompt_lm,
            task_model=self._task_lm,
            auto=None,
            num_candidates=self._num_candidates,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            num_threads=self._num_threads,
            init_temperature=self._init_temperature,
            verbose=False,
            track_stats=False,
        )
        logger.info(
            "Running MIPROv2 (num_candidates=%d, num_trials=%d, trainset=%d, num_threads=%d) ...",
            self._num_candidates,
            self._num_trials,
            len(trainset),
            self._num_threads,
        )
        return optimizer.compile(
            student=workflow,
            trainset=trainset,
            valset=trainset,
            num_trials=self._num_trials,
            minibatch=False,
            program_aware_proposer=self._program_aware_proposer,
            data_aware_proposer=self._data_aware_proposer,
            tip_aware_proposer=self._tip_aware_proposer,
            fewshot_aware_proposer=self._fewshot_aware_proposer,
        )

    async def optimize_async(
        self,
        workflow_code: str,
        trainset: list[Example],
        benchmark: Benchmark,
    ) -> dspy.Module:
        if self._executor is None:
            return self.optimize(workflow_code, trainset, benchmark)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self.optimize,
            workflow_code,
            trainset,
            benchmark,
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
