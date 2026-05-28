# Design Plan: Direct `LLMAgent` Execution Layer (replacing DSPy)

Status: **proposal**. No implementation yet. This document is self-contained — it assumes
no prior context beyond the codebase itself.

---

## 1. Overview

ReMAS is an evolutionary search over **multi-agent workflow topologies**. For a given task
(e.g. answering MMLU-Pro questions), it searches for the best arrangement of LLM "agents" —
how many, in what structure (sequential, parallel, looped, routed, debating), and with what
roles — to maximize accuracy under a token budget.

A *topology* is written in a small DSL (`seq`, `par`, `loop`, `route`, `debate`,
`residual`, `spawn`, with `node(id, op)` where `op ∈ {cot, predict, reduce}`). A *compiler*
(itself an LLM) turns a topology + a task scenario into runnable Python *workflow code*. A
*runner* executes that code against benchmark examples to produce a fitness score. A
*mutator* then evolves the topologies.

Today the workflow code runs on **DSPy**: it subclasses `dspy.Module`, declares
`dspy.Signature` classes, and calls `dspy.ChainOfThought` / `dspy.Predict`; the runner
drives it with `dspy.LM`. This document proposes replacing that execution layer with a
small, self-owned primitive — **`LLMAgent`** — that calls the model directly.

Note: the *generation* side of ReMAS (seeder, mutator, compiler, scenario-describer)
already does **not** use DSPy. It talks to the model through `ReMAS/core/llm.py::LLMClient`
and a robust 3-tier `call_structured()` method. DSPy survives only in the execution path.
This plan removes that last dependency by reusing the client we already trust.

---

## 2. How execution works today

1. The compiler LLM emits a string of Python code defining a `Workflow(dspy.Module)` with a
   synchronous `forward(self, <input_fields>)` that returns `dspy.Prediction(<output_fields>)`.
2. `ReMAS/evaluate/utils.py::load_workflow_class` `exec`s that string and returns the class.
3. `ReMAS/evaluate/runner.py::WorkflowRunner` constructs a `dspy.LM` from the executor
   config, then for each benchmark example runs the module under `dspy.context(lm=...)`
   inside `asyncio.to_thread` (because DSPy modules are synchronous). It scores each
   prediction with the benchmark and mines `dspy.LM.history` for token usage.
4. An optional `PromptOptimizer` (MIPROv2) can tune instructions — **disabled by default**.

What DSPy contributes that we must replace:
- A module API (`ChainOfThought`/`Predict`) for the generated code to call.
- An adapter that turns a typed signature into the actual prompt text, then parses the
  response back into fields.
- `ChainOfThought`'s automatic injection of a reasoning step before the answer.
- An LM wrapper (provider routing, retries, token tracking).

---

## 3. Goal and rationale

Replace the DSPy execution layer with a direct `LLMAgent` primitive. Reasons:

- **Transparency of the actual prompt.** With DSPy the exact text sent to the model is
  assembled inside an adapter and is hard to inspect or vary. Since the *generated workflow*
  is the research artifact, "what was the model actually prompted with?" should be a
  first-class, controllable thing — not something recovered by tracing a framework.
- **Simpler generated code.** One `LLMAgent(...)` call per agent replaces a `Signature`
  class + a module construction + a `Prediction` assembly. Fewer moving parts for the
  compiler LLM to get wrong.
- **Removes a large rule surface.** `ReMAS/prompts/dspy_conventions.py` exists solely to
  stop the compiler LLM from misusing DSPy (don't invent `dspy.cot(...)`, don't read
  `result.reasoning` unless declared, etc.). That whole failure surface disappears.
- **Fewer dependencies** (drop `dspy` and its transitive stack).
- **Reuses trusted code.** `LLMClient.call_structured()` is already battle-tested on the
  generation side; the execution side becomes a second consumer of it.

This is a real tradeoff, not a free win — §10 is the honest accounting. The chief cost is
that DSPy's *automatic* chain-of-thought becomes an explicit, compiler-controlled output
field (§6).

---

## 4. The `LLMAgent` primitive

Proposed location: `ReMAS/execution/agent.py`.

An agent is one LLM call with a fixed role and a typed input→output contract:

```python
class LLMAgent:
    def __init__(
        self,
        instruction: str,          # the agent's role/task — stable across all examples
        inputs: dict[str, str],    # input field name -> description
        outputs: dict[str, str],   # output field name -> description
        lm: LLMClient,
    ): ...

    async def __call__(self, **input_values: str) -> dict[str, str]:
        # 1. system message  = instruction + the input/output contract  (see §5)
        # 2. user message     = the labeled input VALUES for this example
        # 3. response_format  = a Pydantic model built dynamically from `outputs`
        # 4. result = await lm.call_structured(system, user, response_format)
        # 5. return result.model_dump()   ->  {output_name: value}
```

Key properties:

- **Four arguments.** Easy for the compiler LLM to fill; mirrors how a person would brief a
  worker (here's your job, here's what you'll get, here's what to hand back).
- **Stateless.** Each call is independent. Loops and history accumulation are expressed in
  the generated `forward`, not hidden in the agent.
- **String fields only.** Every input and output is a string. This matches what the
  benchmarks need (answers, analyses, choices) and avoids type-coercion complexity. Typed
  outputs can be added later if a benchmark ever requires it.
- **Errors propagate.** If all output-parsing tiers fail, the call raises; the runner
  catches it per-example and counts it as an error (matching today's behavior). The agent
  does not swallow failures.

The output model is built per call with `pydantic.create_model`, one `str` field per entry
in `outputs`, each carrying its description. That model is handed to `call_structured`,
whose 3-tier strategy (native structured output → JSON mode → text+JSON-extraction) makes
the call robust across providers without us choosing a single output mechanism.

---

## 5. Prompt construction: instruction in system, inputs in user

An agent does the same job on every example. That job description is the agent's persistent
**role**, so it belongs in the **system message**. The specific example's data is the
per-turn request, so it belongs in the **user message**. Concretely:

**System message** (stable for a given agent — the full contract):

```
You are an agent in a multi-agent reasoning workflow.

Task:
{instruction}

You will receive these inputs:
- {in_name}: {in_description}
- ...

Produce a JSON object with exactly these fields:
- {out_name}: {out_description}
- ...
```

**User message** (varies per example — only the values):

```
{in_name}:
{value}

{in_name}:
{value}
```

Why this split is the right design:

- **Role vs. data.** Models treat the system message as authoritative role-setting. The
  task and the I/O contract are exactly that; the example inputs are data.
- **Prompt caching.** A single agent runs across many examples (e.g. 20 in a final eval),
  all sharing an identical system message while only the user message changes. Providers
  that cache stable prefixes can reuse the system portion across those calls. Putting the
  large, stable instruction in the system message is what makes this possible.
- **Clean separation for analysis.** When inspecting a run, "what is this agent" (system)
  is cleanly separated from "what did it see this time" (user).

Different agents have different system messages — that is correct and expected. There is no
single global system prompt; each agent's system message is its own role plus contract.

---

## 6. How `cot` / `predict` / `reduce` map

The DSL keeps these operators — they are how the seeder and mutator reason about structure.
But the **runtime `LLMAgent` is operator-agnostic**: it knows nothing about cot/predict/
reduce. The distinction is realized entirely by *which output fields the compiler declares*
and *their order*. This is mechanically equivalent to what DSPy did, but explicit.

- **`predict`** — output the answer directly. No standalone reasoning field.
- **`cot`** — reasoning must precede the terminal answer. Realized by declaring a reasoning
  output field *before* the final field, e.g.
  `outputs={"reasoning": "...", "answer": "..."}`. Because dict order is preserved through
  the schema and prompt, the model generates the reasoning first, and those tokens condition
  the answer — exactly how chain-of-thought works. Note: for a node whose primary output is
  *already* elaborative (e.g. `principle_analysis`), that field is itself the reasoning; a
  separate `reasoning` field matters most when the terminal output is short (a letter, a
  number, yes/no).
- **`reduce`** — an agent that consumes several upstream outputs and integrates them. No
  special runtime behavior; mechanically just an agent with multiple inputs. It may declare
  a reasoning field like any other node.

Where the mapping lives: the compiler LLM's instructions (a new
`ReMAS/prompts/agent_conventions.py` replacing `dspy_conventions.py`). The executor never
needs to know about it.

A bonus over DSPy: a `cot` node's reasoning is a normal output field, so the compiler can
**pass it downstream** to another agent or drop it — the workflow controls reasoning flow
explicitly, instead of it being an internal rationale.

**Reliability:** this relies on the compiler LLM following the convention. If it omits the
reasoning field on a `cot` node, that node simply behaves like `predict` — a minor, local
quality loss for one candidate. Because the search compiles several candidates per scenario
and keeps the best, selection pressure absorbs occasional misses; no runtime enforcement is
required. (An optional deterministic safety net is listed in §13.)

---

## 7. What generated workflows look like

Each agent becomes one `LLMAgent(...)` construction; `forward` becomes `async`, node calls
become `await`, outputs are dicts, and the return is a plain dict. Example — a topology of
`par(N1 cot, N2 cot)` → `loop(N3, n=2)` → `reduce N4` for an economics MCQ task:

```python
from ReMAS.execution.agent import LLMAgent

class Workflow:
    def __init__(self, lm):
        self.principle_agent = LLMAgent(
            instruction="Identify the core economic principle or market failure tested. "
                        "Evaluate each option A-J against it, rating align(+)/contradict(-) with a reason.",
            inputs={"question": "The economic question",
                    "formatted_choices": "The options labeled A-J"},
            outputs={"principle_analysis": "Core principle and per-option +/- ratings"},
            lm=lm,
        )
        self.tradeoff_agent = LLMAgent(
            instruction="For each option A-J identify the key tradeoff or unintended consequence. "
                        "Rank options best to worst by how well they handle secondary effects.",
            inputs={"question": "The economic question",
                    "formatted_choices": "The options labeled A-J"},
            outputs={"tradeoff_ranking": "Ranked options with reasoning"},
            lm=lm,
        )
        self.synthesis_agent = LLMAgent(
            instruction="Integrate the principle analysis and tradeoff ranking into a tentative answer.",
            inputs={"question": "...", "formatted_choices": "...",
                    "principle_analysis": "Principle-based evaluation",
                    "tradeoff_ranking": "Tradeoff-based ranking"},
            outputs={"synthesis_reasoning": "Reasoning integrating both analyses",   # cot: reasoning first
                     "synthesis_choice": "Tentative answer letter (A-J)"},
            lm=lm,
        )
        # check_agent (loop iteration 2) and confirm_agent (reduce -> final answer)
        # follow the same shape; confirm_agent outputs {"answer": "..."} only.

    async def forward(self, question, formatted_choices):
        # par = branches with no data dependency; run order is irrelevant.
        principle_out = await self.principle_agent(question=question, formatted_choices=formatted_choices)
        tradeoff_out  = await self.tradeoff_agent(question=question, formatted_choices=formatted_choices)

        # loop(N3, n=2): iteration 1 synthesizes, iteration 2 reviews/revises.
        loop_out = await self.synthesis_agent(
            question=question, formatted_choices=formatted_choices,
            principle_analysis=principle_out["principle_analysis"],
            tradeoff_ranking=tradeoff_out["tradeoff_ranking"],
        )
        loop_out = await self.check_agent(
            question=question, formatted_choices=formatted_choices,
            principle_analysis=principle_out["principle_analysis"],
            tradeoff_ranking=tradeoff_out["tradeoff_ranking"],
            previous_reasoning=loop_out["synthesis_reasoning"],
            previous_choice=loop_out["synthesis_choice"],
        )

        # reduce: integrate everything into the final answer.
        final = await self.confirm_agent(
            question=question, formatted_choices=formatted_choices,
            principle_analysis=principle_out["principle_analysis"],
            tradeoff_ranking=tradeoff_out["tradeoff_ranking"],
            synthesis_reasoning=loop_out["synthesis_reasoning"],
            synthesis_choice=loop_out["synthesis_choice"],
        )
        return {"answer": final["answer"]}
```

`par` branches are written as plain sequential `await`s because they only need to be
*independent* (no data dependency) — execution order does not matter and concurrency is not
a goal here.

---

## 8. The runner (async-native)

`WorkflowRunner` stops using DSPy. For one evaluation of one compiled workflow against a
dataset:

1. Build **one** `LLMClient` from the executor `LLMConfig`, sharing the global API
   semaphore. (HTTP-call gating already lives inside `call_structured`, so the shared
   semaphore bounds total concurrency across all agents and examples.)
2. Load the `Workflow` class from the code string.
3. For each example, instantiate `Workflow(lm=client)`, extract the input fields the
   benchmark declares, and `await workflow.forward(**inputs)`. (A fresh instance per example
   keeps things safe even if generated `forward` code is not perfectly pure; constructing a
   few stateless agents is negligible next to the LLM calls.)
4. Read the output field (`benchmark.get_output_keys()[0]`) from the returned dict, score it
   with `benchmark.evaluate`, and catch per-example exceptions as errors.
5. After all examples, token usage for the run is `client.total_tokens()`; divide by the
   example count for `AvgTokens`. This replaces mining `dspy.LM.history` and preserves the
   current "average tokens per example over the run" semantics.

All current async methods are rewritten to this pattern (`evaluate`, `evaluate_detailed`,
`evaluate_with_traces`, `validate_workflow_code`). The synchronous `_run_one*` helpers and
the `dspy.context` / `asyncio.to_thread` machinery are removed. `validate_workflow_code`
keeps its job — a strict single-example dry run that surfaces generated-code errors before a
full evaluation — now as a direct `await workflow.forward(...)` with an output-field check.

---

## 9. Compiler changes

The compiler still uses an LLM to generate workflow code; only the target API changes.

- `ReMAS/prompts/dspy_conventions.py` → new `ReMAS/prompts/agent_conventions.py` describing
  the `LLMAgent` API, the system/user contract, and the cot/predict/reduce field convention
  from §6.
- `ReMAS/prompts/compiler_prompt.py` — update the output contract: generate
  `class Workflow:` with `async def forward(...)` returning a `dict`; access upstream
  outputs as `out["field"]`; import `LLMAgent`. Remove all `dspy.Prediction` / `dspy.Module`
  language.
- `ReMAS/compile/compiler.py` — adjust any DSPy-specific assumptions in code assembly or
  validation.

---

## 10. Tradeoffs (honest)

**Gained**
- Exact, inspectable control of the prompt text sent to the executor.
- The `dspy_conventions.py` rule surface and its failure modes disappear.
- No hidden behavior: declared fields are the only fields.
- A `cot` node's reasoning is a real field — passable downstream or droppable, by choice.
- Smaller dependency tree; one structured-output path shared with the generation side.

**Lost / at risk**
- DSPy's *automatic, tuned* chain-of-thought. `cot` now depends on the compiler LLM
  declaring a reasoning field (mitigated by convention + selection pressure; §6).
- DSPy's mature adapter parsing. Weak models can emit malformed JSON more often than DSPy's
  marker format; softened by the Tier-3 text-extraction fallback. If JSON proves unreliable
  for the executor model in practice, a marker-style format is a fallback option.
- Type coercion (DSPy can coerce to int/list/Pydantic). We are string-only by choice.
- The prompt-optimization path (MIPROv2) is removed; rebuilding it later would be from
  scratch. It is currently unused, so this is a latent, not active, cost.

**Why the new surface is small:** `LLMClient` and `call_structured` already exist and are
trusted, and `LLMClient` already tracks tokens. The genuinely new code is the `LLMAgent`
prompt construction, the dynamic Pydantic model, and the async runner loop.

---

## 11. Required change to `LLMClient`

`LLMConfig` has no `max_tokens` field and `call_structured` never sends one; it relies on
provider defaults. The executor is configured with `max_tokens=16384` today. To preserve
that, add a `max_tokens` field to `LLMConfig` and pass it through all three tiers of
`call_structured`. Without this, long executor outputs will be truncated.

(The generation stack does not set `max_tokens`, so the field is optional/`None` there with
no behavior change.)

---

## 12. File-by-file changes

**New**
- `ReMAS/execution/__init__.py`
- `ReMAS/execution/agent.py` — `LLMAgent`, the system/user prompt builder, the dynamic
  Pydantic-model builder.

**Modify**
- `ReMAS/core/llm.py` — add `max_tokens` to `LLMConfig`; thread it through `call_structured`.
- `ReMAS/evaluate/runner.py` — async-native execution; per-run `LLMClient`; dict output
  access; drop `dspy.LM` / `dspy.context` / `asyncio.to_thread`; rewrite `_run_one*` helpers.
- `ReMAS/evaluate/utils.py` — `load_workflow_class`: the fallback that finds the workflow via
  `issubclass(v, dspy.Module)` (line ~38) must change, since `Workflow` is now a plain class;
  detect a class named `Workflow` (or one exposing an async `forward`). Ensure `LLMAgent` is
  importable from generated code (normal import works inside `exec`).
- `ReMAS/compile/compiler.py` — generate `LLMAgent`-based code.
- `ReMAS/prompts/compiler_prompt.py` — rewrite the output contract (§9).
- `ReMAS/prompts/dspy_conventions.py` → replace with `agent_conventions.py` (§9).
- `ReMAS/compile/selector.py` — remove the `PromptOptimizer` dependency from the selection
  flow (compile → evaluate → keep best by score).
- `ReMAS/core/optimizer.py` — drop the `dspy.LM` construction (`prompt_lm`, `task_lm`), drop
  the `PromptOptimizer` wiring, and drop the `executor_lm_kwargs → extra_body` massaging; the
  executor now uses an `LLMConfig` consumed by `LLMClient`, which already encodes
  provider/reasoning via its `_extra_body`.
- `ReMAS/experiments/common.py` — `build_executor_lm_kwargs` → an `LLMConfig` builder for the
  executor; remove the prompt-optimization flag and optimizer-LM args once unreferenced.

**Remove**
- `ReMAS/evaluate/prompt_optimizer.py` (MIPROv2 wrapper; unused).
- The `dspy` dependency from project metadata.
- Possibly dead after the optimizer removal: `WorkflowRunner.evaluate_module` and
  `evaluate_module_with_traces` (they exist to score live optimizer-produced modules) —
  confirm no other caller before deleting.

---

## 13. Implementation order

1. `ReMAS/execution/agent.py` — the `LLMAgent` primitive + prompt builders.
2. `ReMAS/core/llm.py` — `max_tokens` support.
3. Async-native `WorkflowRunner` + per-run token accounting. **Validate against a
   hand-written `LLMAgent` workflow** before touching the compiler — this de-risks the
   runtime independently of code generation.
4. Compiler code-gen + `agent_conventions.py` + `compiler_prompt.py` rewrite + the
   `load_workflow_class` fallback fix.
5. Remove the prompt optimizer (`optimizer.py`, `selector.py`, `common.py`; delete
   `prompt_optimizer.py`).
6. Remove the `dspy` dependency; update tests.

Optional hardening (step 4): a deterministic safety net in the compiler that, when a `cot`
node's declared outputs contain no reasoning-like field, prepends one — so `cot` always
reasons regardless of the LLM's wording.

---

## 14. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Compiler LLM omits reasoning on a `cot` node | Explicit convention in `agent_conventions.py`; selection pressure across candidates; optional safety net (§13). |
| Weak executor model emits malformed JSON | Tier-3 text-extraction fallback in `call_structured`; marker format as a later fallback. |
| Executor output truncated | Add `max_tokens` to `LLMConfig` (§11). |
| `load_workflow_class` fallback assumes `dspy.Module` | Replace with `Workflow`-name / async-`forward` detection (§12). |
| Generated `forward` mutates `self` | Fresh `Workflow` instance per example in the runner (§8). |
| Token miscount under shared client | `_track_usage` has no `await` between read and increment, so it is safe under single-threaded asyncio; one client per run, read total at the end. |

---

## 15. Open questions

1. **Reasoning field name** — `reasoning`, `thinking`, or `analysis`? (`reasoning` is the
   most common convention.)
2. **`cot` safety net** — implement the deterministic compiler fallback (§13), or trust the
   compiler LLM plus selection pressure?
3. **Output access in generated code** — dict (`out["field"]`) as proposed, or a small
   attribute-access wrapper (`out.field`) for ergonomics?
4. **Landing strategy** — one branch rip-and-replace, or behind a flag alongside DSPy until
   the new path is validated on a full run?
