from textwrap import dedent

# ─────────────────────────────────────────────────────────────────────────────
# DSPY WORKFLOW CONVENTIONS
# ─────────────────────────────────────────────────────────────────────────────

DSPY_OPERATOR_MAPPING = dedent("""\
DSPY MODULE MAPPING

Correct DSPy constructors used here:
- dspy.Predict(Sig)
- dspy.ChainOfThought(Sig)

Node operator mapping:
- predict -> dspy.Predict(Sig)
- cot -> dspy.ChainOfThought(Sig)
- reduce -> dspy.Predict(Sig) or dspy.ChainOfThought(Sig)

Structural DSL components are implemented with normal Python control flow and
module calls, not DSPy constructors:
- seq, par, spawn, loop, route, debate, residual, END

Do not invent lowercase or DSL-named DSPy constructors such as dspy.predict(...),
dspy.cot(...), dspy.reduce(...), dspy.spawn(...), dspy.route(...),
dspy.debate(...), or dspy.residual(...).

Call DSPy modules as module(...), not module.forward(...).
""")

DSPY_WORKFLOW_IMPLEMENTATION_PATTERNS = dedent("""\
DSPY WORKFLOW IMPLEMENTATION PATTERNS

Create DSPy modules in Workflow.__init__. In workflow_code, use functional
Python names for modules and signatures based on the assigned responsibilities,
not node IDs such as self.n1 or N1Sig. Keep node IDs in node_roles so the mapping
to the fixed topology stays clear.

Inside Workflow.forward, wire state with explicit local variables and keyword
arguments. If a later call needs a value, pass the concrete field it needs. Do
not rely on hidden memory, implicit access to previous module outputs, or raw
DSPy result objects.

Structural implementation patterns:
- seq: call components in order; later calls receive fields produced or carried
  forward by earlier calls.
- par: call each branch with the same incoming fields. Real concurrency is not
  required. Collect concrete output fields from each branch for downstream use.
- spawn: get the runtime item list from an upstream field. Use a Python loop to
  call the same component once per item, passing the item plus needed context.
  Collect per-item outputs in a list or structured field.
- loop: use a fixed Python loop. Each iteration receives fields produced by the
  previous iteration. If the first iteration needs a previous value, seed it from
  incoming fields when possible, or use an explicit neutral value only when that
  value is meaningful for the field.
- route: call the selector once, read its explicit selection field, then use
  if/elif to execute only the selected branch. The downstream fields come from
  the selected branch, or from the current state if END is selected.
- debate: keep previous-round participant outputs in local variables or lists.
  Round 1 runs participants from the same incoming fields. Later rounds pass the
  same incoming fields plus previous-round outputs from the other participants.
- residual: run the component using the incoming fields. For the component after
  residual, the incoming fields and the component's output fields can both be
  used as inputs if needed.
- END: call no DSPy module; terminate the current path with the current state.
""")

DSPY_SIGNATURE_POLICY = dedent("""\
DSPY SIGNATURE & WORKFLOW CODE RULES
- Imports: `import dspy`. Use built-in `list`/`dict`. FORBIDDEN: `typing` module imports.
- Types: `str, int, float, bool, list[...], dict[...]`. NO user-defined models or Literal types.
- INPUT vs OUTPUT: If a node needs to read a value from Workflow.forward inputs,
  an earlier component output, or an explicit local value, it MUST be a
  `dspy.InputField`. `dspy.OutputField` is ONLY for what that specific node
  generates.
- Class Sig (ALWAYS use ''' triple single-quotes for the docstring — NEVER triple double-quotes):
    class Name(dspy.Signature):
        '''Write a clear directive telling the agent exactly what to do for its task.'''
        i: type = dspy.InputField(desc="...")
        o: type = dspy.OutputField(desc="...")
- Always use Class Signatures. Do not use inline signatures such as "in1, in2 -> out".
- Workflow: `class Workflow(dspy.Module):` + `super().__init__()`. `forward()` returns `dspy.Prediction(...)`.

FIELD CONSISTENCY RULES
- A Signature InputField name must match the keyword used when calling that module.
- A Signature OutputField name must match the attribute read from that module's result.
- Do not read result.output, result.answer, or result.reasoning unless that exact
  field is declared as an OutputField in that module's Signature.
- Every keyword passed to a module must come from Workflow.forward inputs, an
  earlier module output, or an explicit local value.
- Every final dspy.Prediction field must use exactly the requested output field
  name and must be assigned from an available value.

1. FIELD ACCESS (Prevent AttributeError)
   class SumSig(dspy.Signature):
       '''Summarize the provided text.'''
       text: str = dspy.InputField()
       summary: str = dspy.OutputField()
   result = self.summarizer(text=text)
   return result.output   # WRONG: 'output' not in signature
   return result.summary  # CORRECT: matches signature exactly

2. CHAINING (Prevent Input Ignored Warning)
   # WRONG: Node2 declares 'logic' as OutputField but tries to read it as input
   class Node2Sig(dspy.Signature):
       '''Use prior logic to produce the next result.'''
       logic: str = dspy.OutputField()
       result: str = dspy.OutputField()

   # CORRECT: Node2 declares 'logic' as InputField to consume it
   class Node2Sig(dspy.Signature):
       '''Use prior logic to produce the next result.'''
       logic: str = dspy.InputField()
       result: str = dspy.OutputField()
""")
