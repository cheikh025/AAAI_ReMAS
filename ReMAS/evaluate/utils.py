from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

logger = logging.getLogger(__name__)

# Pre-seeded into every exec namespace so that generated code which uses
# capital-letter typing aliases (List, Dict, …) or Literal — with or without
# the matching imports, and even when `from __future__ import annotations`
# makes all annotations lazy strings — can still be resolved by get_type_hints().
_TYPING_BUILTINS: dict[str, Any] = {
    "Literal": Literal,
    "Optional": Optional,
    "Union": Union,
    "List": List,
    "Dict": Dict,
    "Tuple": Tuple,
    "Set": Set,
}


def load_workflow_class(code: str) -> type:
    # Strip markdown fences the LLM sometimes wraps around code in structured output
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    ns: dict[str, Any] = dict(_TYPING_BUILTINS)
    try:
        exec(compile(stripped, "<workflow>", "exec"), ns)  # noqa: S102
    except Exception:
        logger.debug("Generated workflow code that failed to load:\n%s", stripped)
        raise

    if "Workflow" not in ns:
        fallback = next(
            (
                v
                for v in ns.values()
                if isinstance(v, type)
                and v.__name__ != "LLMAgent"
                and callable(getattr(v, "forward", None))
            ),
            None,
        )
        if fallback is not None:
            logger.warning("Compiler used class name '%s' instead of 'Workflow' — aliasing.", fallback.__name__)
            ns["Workflow"] = fallback
        else:
            logger.debug("Generated workflow code that failed to load:\n%s", stripped)
            raise NameError("Workflow class not found in compiled code")

    return ns["Workflow"]


def score_from_result(result: dict) -> float:
    """Extract a numeric score from benchmark.evaluate() result dict."""
    for key in ("accuracy", "solve_rate", "pass_rate", "score", "f1", "em"):
        if key in result:
            return float(result[key])
    return float(next((v for v in result.values() if isinstance(v, (int, float))), 0.0))


def reconstruct_execution_tokens(eval_summary: dict[str, Any]) -> tuple[int, int]:
    """Reconstruct prompt/completion totals from per-scored-unit averages."""
    n_token_units = eval_summary.get("n_token_units")
    n_scored_units = eval_summary.get("n_scored_units")
    unit_count = (
        int(n_token_units)
        if n_token_units is not None
        else (
            int(n_scored_units)
            if n_scored_units is not None
            else int(eval_summary["n_examples"])
        )
    )
    avg_tokens = eval_summary["avg_tokens"]
    return (
        round(float(avg_tokens["prompt"]) * unit_count),
        round(float(avg_tokens["completion"]) * unit_count),
    )
