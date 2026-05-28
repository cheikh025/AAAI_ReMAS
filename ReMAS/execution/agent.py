from __future__ import annotations

import json
from typing import Any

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


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


class TraceCollector:
    """Per-workflow execution trace for LLMAgent calls."""

    def __init__(self) -> None:
        self._next_step = 1
        self._calls: list[dict[str, Any]] = []

    def start_call(self, agent_name: str, input_values: dict[str, Any]) -> dict[str, Any]:
        record = {
            "step": self._next_step,
            "agent_name": agent_name,
            "inputs": _json_safe(input_values),
            "outputs": {},
            "error": None,
        }
        self._next_step += 1
        self._calls.append(record)
        return record

    def finish_call(self, record: dict[str, Any], outputs: dict[str, Any]) -> None:
        record["outputs"] = _json_safe(outputs)

    def fail_call(self, record: dict[str, Any], error: BaseException) -> None:
        record["error"] = str(error)

    def to_list(self) -> list[dict[str, Any]]:
        return _json_safe(self._calls)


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
        self._trace_collector: TraceCollector | None = None
        self._trace_agent_name: str | None = None

    def bind_trace(self, collector: TraceCollector, agent_name: str) -> None:
        self._trace_collector = collector
        self._trace_agent_name = agent_name

    def _build_user(self, values: dict[str, str]) -> str:
        # Render declared inputs in order; missing values render as empty.
        parts = [f"{name}:\n{values.get(name, '')}" for name in self.inputs]
        return "\n\n".join(parts) if parts else "Produce the requested output fields."

    async def __call__(self, **input_values: str) -> dict[str, str]:
        trace_record: dict[str, Any] | None = None
        if self._trace_collector is not None:
            trace_record = self._trace_collector.start_call(
                self._trace_agent_name or "agent",
                input_values,
            )
        try:
            result = await self._lm.call_structured(
                system=self._system,
                user=self._build_user(input_values),
                response_format=self._response_model,
            )
            outputs = result.model_dump()
            if self._trace_collector is not None and trace_record is not None:
                self._trace_collector.finish_call(trace_record, outputs)
            return outputs
        except Exception as exc:
            if self._trace_collector is not None and trace_record is not None:
                self._trace_collector.fail_call(trace_record, exc)
            raise
