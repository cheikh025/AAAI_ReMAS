from textwrap import dedent

# ─────────────────────────────────────────────────────────────────────────────
# LLMAGENT WORKFLOW CONVENTIONS
# ─────────────────────────────────────────────────────────────────────────────

AGENT_OPERATOR_MAPPING = dedent("""\
AGENT MODEL

Every topology node becomes one LLMAgent: a single LLM call with a fixed
instruction and a typed input -> output contract. There is one agent type. The
operator (cot, predict, reduce) is expressed through the agent's declared output
fields, not through different classes.

Node operator mapping:
- predict -> an agent that produces its output field(s) directly.
- cot     -> an agent that reasons before committing. Declare a reasoning output
             field BEFORE the terminal answer field so the reasoning is generated
             first and conditions the answer. Name the reasoning field for what it
             reasons about (e.g. analysis, derivation, assessment). A node whose
             main output is already an elaborated analysis needs no separate
             reasoning field — that output IS the reasoning.
- reduce  -> an agent that takes several upstream output fields and integrates
             them into the required output. No special construct — just an agent
             with multiple inputs.

Structural DSL components are implemented with ordinary Python control flow and
agent calls, not special constructors:
- seq, par, spawn, loop, route, debate, residual, END

Do not invent constructors such as cot(...), predict(...), reduce(...),
spawn(...), route(...), debate(...), or residual(...). The only building block is
LLMAgent.
""")

AGENT_WORKFLOW_IMPLEMENTATION_PATTERNS = dedent("""\
WORKFLOW IMPLEMENTATION PATTERNS

Construct every agent in Workflow.__init__(self, lm), passing lm to each agent.
Use functional Python names based on responsibilities (e.g. self.solver), not node
IDs such as self.n1. Keep node IDs in node_roles so the mapping to the fixed
topology stays clear.

Workflow.forward is async. Call an agent with await and keyword arguments; the
result is a plain dict keyed by that agent's output field names:
    out = await self.solver(question=question)
    draft = out["draft"]
Wire state with explicit local variables. If a later call needs a value, pass the
concrete field it needs. Do not rely on hidden memory or implicit access to other
agents' outputs.

Structural implementation patterns:
- seq: await components in order; later calls receive fields produced by earlier
  calls.
- par: branches have no data dependency on each other. await each branch with the
  same incoming fields (run order does not matter). Collect each branch's output
  fields for downstream use.
- spawn: read the runtime item list from an upstream field. Use a Python loop to
  await the same agent once per item, passing the item plus needed context.
  Collect per-item outputs in a list.
- loop: use a fixed Python range loop. Each iteration receives fields produced by
  the previous iteration. If the first iteration needs a previous value, seed it
  from incoming fields, or use an explicit neutral value only when meaningful.
- route: await the selector once, read its explicit selection field, then use
  if/elif to execute only the selected branch. Downstream fields come from the
  selected branch, or from the current state if END is selected.
- debate: keep previous-round outputs in local variables or lists. Round 1 runs
  participants from the same incoming fields. Later rounds pass the same incoming
  fields plus the previous round's outputs from the other participants.
- residual: run the component on the incoming fields. The component after residual
  may use both the incoming fields and the component's output fields.
- END: call no agent; terminate the current path with the current state.
""")

AGENT_DEFINITION_POLICY = dedent("""\
LLMAGENT DEFINITION & WORKFLOW CODE RULES

Imports: `from ReMAS.execution.agent import LLMAgent`. Add `import asyncio` only if
you actually use it. Do not import dspy. Do not import the typing module.

Define each agent with four arguments:
    self.solver = LLMAgent(
        instruction="A clear directive telling the agent exactly what to do.",
        inputs={"question": "the question to answer"},
        outputs={"reasoning": "step-by-step working", "answer": "final answer letter A-J"},
        lm=lm,
    )
- instruction: what this agent does (its responsibility), stated operationally.
- inputs: {field_name: description} for every value the agent consumes.
- outputs: {field_name: description} for every value the agent produces. Order
  matters: for a cot node, declare the reasoning field before the answer field.
- All input and output values are strings.

Workflow class:
    class Workflow:
        def __init__(self, lm):
            self.solver = LLMAgent(..., lm=lm)

        async def forward(self, question):
            out = await self.solver(question=question)
            return {"answer": out["answer"]}
- THE MAIN CLASS MUST BE NAMED EXACTLY `Workflow`. Any other name is a runtime error.
- `def __init__(self, lm)` accepts the LM and passes it to every agent.
- `async def forward(self, ...)` takes exactly the requested workflow input fields
  and returns a dict containing exactly the requested final output fields.

FIELD CONSISTENCY RULES
- An agent's input field name must match the keyword used when calling that agent.
- An agent's output field name must match the key read from that agent's result dict.
- Read result["field"] only for a field declared in that agent's outputs.
- Every keyword passed to an agent must come from Workflow.forward inputs, an
  earlier agent output, or an explicit local value.
- The returned dict must use exactly the requested final output field names, each
  assigned from an available value.

FIELD ACCESS EXAMPLE
    self.summarizer = LLMAgent(
        instruction="Summarize the provided text.",
        inputs={"text": "the text to summarize"},
        outputs={"summary": "a concise summary"},
        lm=lm,
    )
    result = await self.summarizer(text=text)
    return {"summary": result["output"]}   # WRONG: 'output' is not a declared output
    return {"summary": result["summary"]}  # CORRECT: matches the declared output
""")
