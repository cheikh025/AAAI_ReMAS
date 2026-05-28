from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import BaseModel

from ReMAS.prompts.compiler_prompt import (
    COMPILER_SYSTEM_INITIALIZATION,
    COMPILER_SYSTEM_REFINEMENT,
    COMPILER_USER,
)
from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import FailureTrace


TRACE_VALUE_LIMIT = 1000
TRACE_EDGE_CHARS = 500


class CompilerOutput(BaseModel):
    node_roles: str
    compilation_rationale: str
    workflow_code: str


def _trace_value_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


def _bounded_trace_text(value: Any) -> str:
    text = _trace_value_text(value)
    if len(text) <= TRACE_VALUE_LIMIT:
        return text
    marker = (
        f"... [truncated: {len(text)} chars total; "
        f"showing first {TRACE_EDGE_CHARS} and last {TRACE_EDGE_CHARS}] ..."
    )
    return f"{text[:TRACE_EDGE_CHARS]}{marker}{text[-TRACE_EDGE_CHARS:]}"


def _append_field(lines: list[str], indent: int, name: str, value: Any) -> None:
    prefix = f"{' ' * indent}{name}: "
    text = _bounded_trace_text(value)
    parts = text.splitlines() or [""]
    lines.append(prefix + parts[0])
    continuation = " " * len(prefix)
    for part in parts[1:]:
        lines.append(continuation + part)


def _same_trace_value(left: Any, right: Any) -> bool:
    return _trace_value_text(left) == _trace_value_text(right)


def _duplicates_workflow_input(
    name: str,
    value: Any,
    workflow_inputs: dict[str, Any],
) -> bool:
    if name in workflow_inputs and _same_trace_value(value, workflow_inputs[name]):
        return True
    return any(
        _same_trace_value(value, workflow_value)
        for workflow_value in workflow_inputs.values()
    )


def _append_agent_io(
    lines: list[str],
    title: str,
    values: dict[str, Any],
    workflow_inputs: dict[str, Any],
) -> None:
    lines.append(f"  {title}:")
    if not values:
        lines.append("    (none)")
        return
    for key, value in values.items():
        if title == "inputs" and _duplicates_workflow_input(key, value, workflow_inputs):
            lines.append(f"    {key}: [workflow input shown above]")
        else:
            _append_field(lines, 4, key, value)


def format_failure_traces(traces: list[FailureTrace]) -> str:
    lines: list[str] = []
    for i, t in enumerate(traces, 1):
        if lines:
            lines.append("")
        lines.append(f"Example {i}")
        lines.append("")
        lines.append("Inputs:")
        for k, v in t.inputs.items():
            _append_field(lines, 2, k, v)
        lines.append("")
        lines.append(f"Expected: {_bounded_trace_text(t.label)}")
        if t.extracted_label is not None and not _same_trace_value(t.extracted_label, t.label):
            lines.append(f"Expected extracted answer: {_bounded_trace_text(t.extracted_label)}")
        lines.append(f"Final output: {_bounded_trace_text(t.prediction)}")
        if t.extracted_prediction is not None:
            lines.append(f"Extracted answer: {_bounded_trace_text(t.extracted_prediction)}")
        evaluation = json.dumps(t.evaluation or {}, ensure_ascii=False, default=str)
        lines.append(f"Evaluation: {_bounded_trace_text(evaluation)}")
        if t.error:
            lines.append(f"Error: {_bounded_trace_text(t.error)}")
        lines.append("")
        lines.append("Execution:")
        if not t.trace:
            lines.append("(no agent calls recorded)")
            continue
        for step_index, call in enumerate(t.trace, 1):
            if step_index > 1:
                lines.append("")
            step = call.get("step", step_index)
            agent_name = call.get("agent_name") or "agent"
            lines.append(f"{step}. {agent_name}")
            call_inputs = call.get("inputs") or {}
            call_outputs = call.get("outputs") or {}
            _append_agent_io(lines, "inputs", call_inputs, t.inputs)
            _append_agent_io(lines, "outputs", call_outputs, t.inputs)
            if call.get("error"):
                _append_field(lines, 2, "error", call["error"])
        lines.append("")
    return "\n".join(lines)


def _format_traces(traces: list[FailureTrace]) -> str:
    return format_failure_traces(traces)


def _format_context_sections(*sections: tuple[str, str | None]) -> str:
    blocks: list[str] = []
    for title, content in sections:
        text = (content or "").strip()
        if text:
            blocks.append(f"{title}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _build_parent_context(
    parent_topology: str,
    parent_workflow_code: str,
    parent_score: float,
) -> str:
    parts = [
        "=== EVOLUTIONARY CONTEXT ===",
        f"This workflow design is for a mutated topology — a structural improvement attempt over a previous",
        f"generation that scored {parent_score:.2f} / 1.00 on this scenario.\n",
        f"The parent topology:",
        f"  {parent_topology}\n",
        f"...was implemented as this workflow for this scenario:",
        "```python",
        parent_workflow_code.strip(),
        "```\n",
        "The topology you are now designing for (shown below) is a structural evolution of the parent.",
        "Read the parent workflow carefully: understand the roles assigned, the data flowing",
        "between nodes, and what the architecture was trying to achieve.",
        "Let this inform the agent configurations and message flow for the new topology —",
        "carry forward what made sense, and rethink what the score suggests did not work.",
        "=== END EVOLUTIONARY CONTEXT ===\n",
    ]
    return "\n".join(parts) + "\n"


def _build_refinement_context(
    prior_code: str,
    prior_score: float,
    modification_history: list[dict] | None,
    traces: list[FailureTrace] | None,
) -> str:
    parts: list[str] = []

    parts.append("=== PREVIOUS CANDIDATE ===")
    parts.append(f"Score on selection set: {prior_score:.2f} / 1.00\n")
    parts.append("Workflow code:\n```python")
    parts.append(prior_code.strip())
    parts.append("```\n")

    if traces:
        parts.append(
            "Failure examples from this workflow — diagnose the underlying logic error,\n"
            "do NOT hard-code fixes for these specific inputs:\n"
        )
        parts.append(_format_traces(traces))
    else:
        parts.append(
            "No failure examples — the previous workflow was perfect on the selection set.\n"
            "Focus your improvement on reasoning depth or robustness rather than accuracy correction.\n"
        )

    if modification_history:
        parts.append("History of previous modifications:")
        for entry in modification_history:
            step = entry["step"]
            outcome = entry["outcome"]
            score = entry["score"]
            rationale = entry["rationale"]
            label = f"{outcome}, score {score:.2f}"
            parts.append(f"  Step {step} [{label}]: {rationale}")
            if outcome == "improved":
                parts.append(
                    "    This approach improved accuracy — build further in this direction."
                )
            elif outcome == "regressed":
                parts.append(
                    "    This approach made things worse — undo it and try a different direction."
                )
            elif outcome == "equal":
                parts.append(
                    "    This approach had no effect on accuracy — try a meaningfully different direction."
                )
        parts.append("")

    parts.append("ALLOWED CHANGES:")
    parts.append("  - Agent responsibility and role")
    parts.append("  - Agent input/output fields, field names, and field descriptions")
    parts.append("  - Agent calls, downstream field consumption, and final returned-dict assembly")
    parts.append("  - Reduce/integration logic and routing labels/conditions")
    parts.append("  - Agent instructions")
    parts.append("")
    parts.append("REFINEMENT RULE:")
    parts.append("  - Make all agent-configuration and workflow changes needed to improve the solution.")
    parts.append("  - Do not default to docstring-only edits; use them only for true instruction ambiguity.")
    parts.append("  - If a field changes, update every producer, consumer, and final output consistently.")
    parts.append("")
    parts.append("LOCKED — do not change:")
    parts.append("  - Node count and operator types (cot, predict, reduce)")
    parts.append("  - Execution order and topology structure")
    parts.append("  - The meaning of active vs inactive route branches")
    parts.append("")

    return "\n".join(parts) + "\n"


class TopologyCompiler:
    def __init__(self, config: LLMConfig, api_sem: asyncio.Semaphore | None = None) -> None:
        self._llm = LLMClient(config, api_sem=api_sem)

    def total_tokens(self) -> dict[str, int]:
        return self._llm.total_tokens()

    async def compile(
        self,
        topology: Topology,
        scenario: dict,
        repair_feedback: str | None = None,
        traces: list[FailureTrace] | None = None,
        prior_code: str | None = None,
        prior_score: float | None = None,
        modification_history: list[dict] | None = None,
        parent_topology: str | None = None,
        parent_workflow_code: str | None = None,
        parent_score: float | None = None,
    ) -> CompilerOutput:
        # --- refinement mode vs initialization mode ---
        if prior_code is not None:
            system_prompt = COMPILER_SYSTEM_REFINEMENT
            refinement_context = _build_refinement_context(
                prior_code, prior_score or 0.0, modification_history, traces
            )
            trace_feedback = ""  # traces are embedded inside refinement_context
            parent_context = ""  # parent context only relevant for c0 initialization mode
            task_instruction = (
                "Improve the workflow above using the evidence provided. "
                "Return a complete workflow_code that clearly builds on the prior version."
            )
        else:
            system_prompt = COMPILER_SYSTEM_INITIALIZATION
            refinement_context = ""
            task_instruction = "Design a complete Workflow class for this scenario."
            if parent_topology and parent_workflow_code and parent_score is not None:
                parent_context = _build_parent_context(
                    parent_topology, parent_workflow_code, parent_score
                )
            else:
                parent_context = ""
            if traces:
                trace_lines = [
                    "The following are a few examples where the previous workflow gave wrong answers.",
                    "They are sampled illustrations of a broader failure pattern — do NOT hard-code",
                    "fixes for these specific inputs. Instead, use them to diagnose the underlying",
                    "logic error in the workflow and fix it at the root.\n",
                ]
                trace_lines.append(_format_traces(traces))
                trace_feedback = "\n".join(trace_lines) + "\n"
            else:
                trace_feedback = ""

        context_sections = _format_context_sections(
            ("BACKGROUND CONTEXT", parent_context),
            ("PRIOR WORKFLOW / REFINEMENT EVIDENCE", refinement_context),
            ("VALIDATION REPAIR FEEDBACK", repair_feedback),
            ("FAILURE TRACE EVIDENCE", trace_feedback),
        )

        out = await self._llm.call_structured(
            system=system_prompt,
            user=COMPILER_USER.format(
                topology_json=topology.to_json(),
                scenario_description=scenario["description"],
                input_fields=scenario["input_fields"],
                output_fields=scenario["output_fields"],
                context_sections=context_sections,
                task_instruction=task_instruction,
            ),
            response_format=CompilerOutput,
        )
        return out
