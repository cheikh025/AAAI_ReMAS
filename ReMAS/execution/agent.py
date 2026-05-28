from __future__ import annotations

from pydantic import BaseModel, Field, create_model

from ReMAS.core.llm import LLMClient

_SYSTEM_TEMPLATE = (
    "{instruction}\n\n"
    "You will receive these inputs:\n{input_spec}\n\n"
    "Produce a JSON object with exactly these fields, and no others:\n{output_spec}"
)


def _format_spec(fields: dict[str, str]) -> str:
    if not fields:
        return "- (none)"
    return "\n".join(f"- {name}: {desc}" for name, desc in fields.items())


def _build_response_model(outputs: dict[str, str]) -> type[BaseModel]:
    field_defs = {name: (str, Field(description=desc)) for name, desc in outputs.items()}
    return create_model("AgentOutput", **field_defs)


class LLMAgent:
    """A single LLM call with a fixed role and a typed input->output contract.

    The instruction (the agent's persistent role) plus the I/O contract form the
    system message; the per-example input values form the user message. The output
    is a JSON object containing exactly the declared output fields, parsed by the
    shared LLMClient.call_structured 3-tier strategy and returned as a dict.

    Stateless: each call is independent. Loops and history accumulation are
    expressed in the workflow's forward(), not hidden here.
    """

    def __init__(
        self,
        instruction: str,
        inputs: dict[str, str],
        outputs: dict[str, str],
        lm: LLMClient,
    ) -> None:
        if not outputs:
            raise ValueError("LLMAgent requires at least one output field.")
        self.instruction = instruction
        self.inputs = inputs
        self.outputs = outputs
        self._lm = lm
        self._system = _SYSTEM_TEMPLATE.format(
            instruction=instruction.strip(),
            input_spec=_format_spec(inputs) if inputs else "- (none)",
            output_spec=_format_spec(outputs),
        )
        self._response_model = _build_response_model(outputs)

    def _build_user(self, values: dict[str, str]) -> str:
        # Render declared inputs in order; missing values render as empty.
        parts = [f"{name}:\n{values.get(name, '')}" for name in self.inputs]
        return "\n\n".join(parts) if parts else "Produce the requested output fields."

    async def __call__(self, **input_values: str) -> dict[str, str]:
        result = await self._lm.call_structured(
            system=self._system,
            user=self._build_user(input_values),
            response_format=self._response_model,
        )
        return result.model_dump()
