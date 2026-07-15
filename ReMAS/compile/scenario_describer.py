from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel, Field

from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.prompts.scenario_describer_prompt import (
    SCENARIO_DESCRIBER_SYSTEM,
    SCENARIO_DESCRIBER_USER,
)

from ReMAS.benchmark.benchmark import Benchmark

logger = logging.getLogger(__name__)


class _DescriberOutput(BaseModel):
    observation: str = Field(
        description="2 to 3 short factual sentences about input content and output format."
    )


class ScenarioDescriber:
    """Generates a data-grounded scenario description from a few labelled examples.

    Called once per scenario before compilation. Augments hardcoded descriptions
    with observations drawn from actual prompts so the compiler gets a
    differentiated signal per scenario without losing the original scenario.
    """

    def __init__(self, config: LLMConfig, api_sem: asyncio.Semaphore | None = None) -> None:
        self._llm = LLMClient(config, api_sem=api_sem)

    async def describe(
        self,
        benchmark: Benchmark,
        base_description: str = "",
        scenario_id: str = "",
        input_fields: str = "",
        output_fields: str = "",
        examples: list[dict] | None = None,
        n_examples: int = 10,
    ) -> str:
        subset = list(examples or [])
        if not subset:
            subset = benchmark.get_test_data(sample_k=n_examples)
        else:
            subset = subset[:n_examples]
        if not subset:
            return base_description

        input_keys = benchmark.get_input_keys() or []
        output_keys = benchmark.get_output_keys() or []

        parts = []
        has_custom_formatter = (
            type(benchmark).format_example_for_grounding
            is not Benchmark.format_example_for_grounding
        )
        for i, ex in enumerate(subset, 1):
            if has_custom_formatter:
                parts.append(
                    f"Example {i}:\n{benchmark.format_example_for_grounding(ex)}"
                )
                continue
            lines = []
            for key in input_keys:
                if key in ex:
                    lines.append(f"  {key}: {ex[key]}")
            for key in output_keys:
                if key in ex:
                    val = str(ex[key])
                    if len(val) > 200:
                        val = val[:200] + "..."
                    lines.append(f"  {key}: {val}")
            formatted = "\n".join(lines) if lines else f"  prompt: {ex}"
            parts.append(f"Example {i}:\n{formatted}")

        out = await self._llm.call_structured(
            system=SCENARIO_DESCRIBER_SYSTEM,
            user=SCENARIO_DESCRIBER_USER.format(
                base_description=base_description.strip(),
                input_fields=input_fields or ", ".join(input_keys),
                output_fields=output_fields or ", ".join(output_keys),
                n=len(subset),
                examples="\n\n".join(parts),
            ),
            response_format=_DescriberOutput,
        )
        base = base_description.strip()
        observation = out.observation.strip()
        result = f"{base}\n\n{observation}" if base else observation
        logger.debug("ScenarioDescriber output:\n%s", result)
        return result
