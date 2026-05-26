from textwrap import dedent

# ─────────────────────────────────────────────────────────────────────────────
# DSPY WORKFLOW CONVENTIONS
# ─────────────────────────────────────────────────────────────────────────────

DSPY_OPERATOR_MAPPING = dedent("""\
OPERATOR MAPPING
- cot    -> dspy.ChainOfThought(Sig)
- custom -> dspy.Predict(Sig)
- reduce -> dspy.Predict(Sig) or dspy.ChainOfThought(Sig) (must consume combined predecessor outputs)
- gate   -> dspy.Predict(Sig) or dspy.ChainOfThought(Sig) (must output a routing selection field)

FORBIDDEN APIS (Never generate):
- dspy.cot(), dspy.reduce(), dspy.spawn(), dspy.gate()
- module.forward() (Always call module(...) directly)
""")

DSPY_SIGNATURE_POLICY = dedent("""\
SIGNATURE & WORKFLOW CONTRACT
- Imports: `import dspy`. Use built-in `list`/`dict`. FORBIDDEN: `typing` module imports.
- Types: `str, int, float, bool, list[...], dict[...]`. NO custom models or Literal types.
- INPUT vs OUTPUT: If a node needs to READ a value (from global input or a previous node), it MUST be a `dspy.InputField`. `dspy.OutputField` is ONLY for what THAT specific node generates.
- Class Sig (ALWAYS use ''' triple single-quotes for the docstring — NEVER triple double-quotes):
    class Name(dspy.Signature):
        '''Write a clear directive telling the agent exactly what to do for its task.'''
        i: type = dspy.InputField(desc="...")
        o: type = dspy.OutputField(desc="...")
- Inline Sig: "in1, in2 -> out" (Exactly one "->"; NO types/descriptions). Only use when no task description is needed.
- RULE: Use Class Signatures unless the task is trivially simple and self-explanatory; Inline is strictly reserved for
  ▎ complication-free steps where field names alone fully guide the logic and no prompt is required.
- Workflow: `class Workflow(dspy.Module):` + `super().__init__()`. `forward()` returns `dspy.Prediction(...)`.

1. FIELD ACCESS (Prevent AttributeError)
   class SumSig(dspy.Signature):
       summary: str = dspy.OutputField()
   result = self.summarizer(...)
   return result.output   # WRONG: 'output' not in signature
   return result.summary  # CORRECT: matches signature exactly

2. CHAINING (Prevent Input Ignored Warning)
   # WRONG: Node2 declares 'logic' as OutputField but tries to read it as input
   class Node2Sig(dspy.Signature):
       logic: str = dspy.OutputField()

   # CORRECT: Node2 declares 'logic' as InputField to consume it
   class Node2Sig(dspy.Signature):
       logic: str = dspy.InputField()
""")

DSPY_EDGE_CONTRACT_POLICY = ""
