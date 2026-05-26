from __future__ import annotations

import logging
from textwrap import dedent

from pydantic import BaseModel, Field

from ReMAS.core.llm import LLMClient, LLMConfig

from ReMAS.benchmark.benchmark import Benchmark

logger = logging.getLogger(__name__)

_SYSTEM = dedent("""\
You are a Scenario Description Augmenter.

Preserve the original scenario description and append a compact section named
"Technical Grounding" based only on the sampled examples. The grounding should
describe directly observed task forms, answer/output contracts requested in the
examples, variable cues that must be read from each example, and any caveat that
the broad scenario label may not fully determine the concrete task.

Do not replace the original description. Do not use ground-truth labels or
solutions. Do not suggest, imply, or describe how to solve or approach the task.
Focus only on what the task looks like, not how it should be handled.
Do not infer broad reasoning modes, solver strategies, or workflow
architecture. Do not overgeneralize from a small sample; when something appears
only in the sample, phrase it as observed or possible rather than universal.
""")

_USER = dedent("""\
Original scenario description:
{base_description}

Here are {n} sampled examples from this scenario:

{examples}

Return a JSON object with two fields:
- "original_description": the original scenario description copied verbatim
- "technical_grounding": compact evidence-only grounding derived from the sampled examples
""")


class _DescriberOutput(BaseModel):
    original_description: str = Field(
        description="The original scenario description, copied verbatim."
    )
    technical_grounding: str = Field(
        description=(
            "Compact evidence-only grounding derived from the sampled examples: "
            "observed task forms, output contracts, variable cues, and caveats."
        )
    )


class ScenarioDescriber:
    """Generates a data-grounded scenario description from a few labelled examples.

    Called once per scenario before compilation. Augments hardcoded descriptions
    with observations drawn from actual prompts so the compiler gets a
    differentiated signal per scenario without losing the original scenario.
    """

    def __init__(self, config: LLMConfig) -> None:
        self._llm = LLMClient(config)

    async def describe(
        self,
        benchmark: Benchmark,
        base_description: str = "",
        n_examples: int = 10,
    ) -> str:
        # Randomly pick fresh examples for grounding, independent of selection/eval data
        subset = benchmark.get_test_data(sample_k=n_examples)
        if not subset:
            return base_description

        parts = []
        input_keys = benchmark.get_input_keys() or []
        for i, ex in enumerate(subset, 1):
            lines = []
            for key in input_keys:
                if key in ex:
                    lines.append(f"  {key}: {ex[key]}")
            formatted = "\n".join(lines) if lines else f"  prompt: {ex}"
            parts.append(f"Prompt {i}:\n{formatted}")

        out = await self._llm.call_structured(
            system=_SYSTEM,
            user=_USER.format(
                base_description=base_description.strip(),
                n=len(subset),
                examples="\n\n".join(parts),
            ),
            response_format=_DescriberOutput,
        )
        result = f"{out.original_description.strip()}\n\nTechnical Grounding:\n{out.technical_grounding.strip()}"
        logger.debug("ScenarioDescriber output:\n%s", result)
        return result
