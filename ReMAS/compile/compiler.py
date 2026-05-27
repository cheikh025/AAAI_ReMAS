from __future__ import annotations

from pydantic import BaseModel

from ReMAS.prompts.compiler_prompt import (
    COMPILER_SYSTEM_INITIALIZATION,
    COMPILER_SYSTEM_REFINEMENT,
    COMPILER_USER,
)
from ReMAS.core.llm import LLMClient, LLMConfig
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import FailureTrace


class CompilerOutput(BaseModel):
    node_roles: str
    compilation_rationale: str
    workflow_code: str


def _format_traces(traces: list[FailureTrace]) -> str:
    lines: list[str] = []
    for i, t in enumerate(traces, 1):
        lines.append(f"Example {i}:")
        for k, v in t.inputs.items():
            lines.append(f"  {k}: {repr(v)}")
        lines.append(f"  Workflow output: {t.prediction}")
        lines.append(f"  Expected: {t.label}")
        lines.append("")
    return "\n".join(lines)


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
    parts.append("  - Signature input/output fields, field names, and field descriptions")
    parts.append("  - Module calls, downstream field consumption, and final Prediction assembly")
    parts.append("  - Reduce/integration logic and routing labels/conditions")
    parts.append("  - Signature docstrings and instructions")
    parts.append("")
    parts.append("REFINEMENT RULE:")
    parts.append("  - Make all agent-configuration and workflow changes needed to improve the solution.")
    parts.append("  - Do not default to docstring-only edits; use them only for true instruction ambiguity.")
    parts.append("  - If a field changes, update every producer, consumer, and final output consistently.")
    parts.append("")
    parts.append("LOCKED — do not change:")
    parts.append("  - Node count and DSPy operator types (cot, predict, reduce)")
    parts.append("  - Execution order and topology structure")
    parts.append("  - The meaning of active vs inactive route branches")
    parts.append("")

    return "\n".join(parts) + "\n"


class TopologyCompiler:
    def __init__(self, config: LLMConfig) -> None:
        self._llm = LLMClient(config)

    def total_tokens(self) -> dict[str, int]:
        return self._llm.total_tokens()

    async def compile(
        self,
        topology: Topology,
        scenario: dict,
        previous: list[CompilerOutput] | None = None,
        repair_feedback: str | None = None,
        traces: list[FailureTrace] | None = None,
        prior_code: str | None = None,
        prior_score: float | None = None,
        modification_history: list[dict] | None = None,
        parent_topology: str | None = None,
        parent_workflow_code: str | None = None,
        parent_score: float | None = None,
    ) -> CompilerOutput:
        # --- diversity block (initialization mode only) ---
        if previous:
            lines = [
                "Previous workflow designs already produced - your design must differ in agent configurations and field names:"
            ]
            for i, p in enumerate(previous, 1):
                lines.append(f"Compilation {i}:\n{p.node_roles.strip()}")
            previous_compilations = "\n\n".join(lines) + "\n\n"
        else:
            previous_compilations = ""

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
            task_instruction = "Design a complete DSPy Workflow class for this scenario."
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
            ("DIVERSITY CONTEXT", previous_compilations),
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
