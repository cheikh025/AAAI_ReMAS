from textwrap import dedent


def _join(*sections: str) -> str:
    return "\n".join(section.strip() for section in sections if section.strip()) + "\n"


# ---------------------------------------------------------------------------
# Shared DSL truth
# ---------------------------------------------------------------------------

DSL2_PURPOSE = dedent("""\
DSL PURPOSE

This DSL describes execution structure only.
It is not a prompt language, not a role language, and not a field schema.

Stage 1 uses this DSL to design anonymous coordination skeletons.
Stage 2 compiles those skeletons into concrete DSPy workflows by assigning
roles, signatures, field names, and instructions.

The same topology must be reusable across scenarios. Therefore, the topology
must never contain semantic role names such as Planner, Verifier, Judge,
Solver, Critic, Writer, Extractor, or DomainExpert.
""")


DSL2_GRAMMAR = dedent("""\
DSL GRAMMAR

topology := component

component :=
    node(id, op)
  | seq(component, component, ...)
  | par(component, component, ...)
  | spawn(component)
  | loop(component, n=int)
  | route(node(id, gate), branch, branch, ...)
  | debate(component, component, n=int)
  | residual(component)
  | END

branch := component | END
id     := N1 | N2 | N3 | ...
op     := cot | custom | reduce | gate
""")


DSL2_OPERATORS = dedent("""\
DSL OPERATORS

cot
  A reasoning-oriented node. It is usually compiled to a DSPy reasoning module.

custom
  A standard single-step node. It is usually compiled to a direct DSPy
  prediction module.

reduce
  A convergence node. It merges multiple available upstream outputs into one
  downstream result or final answer.

gate
  A routing selector node. It is valid only as the first argument of route(...).
  Do not use node(N, gate) anywhere else.
""")


DSL2_VALIDITY_RULES = dedent("""\
DSL VALIDITY RULES

- The topology must be a single-line DSL expression.
- Use node IDs N1, N2, N3, ... in left-to-right topological order.
- Node IDs must be unique and contiguous across the entire expression.
- HARD LIMIT: Maximum 6 nodes total. Never exceed this under any circumstance.
- Prefer the simplest architecture that can solve the task.
- Do not use semantic names in the topology.
- Every node must be reachable.
- Every execution path must end at END or at the natural end of the expression.
- END must not appear before components that should still run on the same path.
- A gate node is valid only as route(node(N, gate), ...).
- route(...) must have node(N, gate) as its first argument.
- In route(...), exactly one selected branch runs.
- Non-selected route branches do not run and must not affect downstream state.
- Use par(...) for a fixed number of branches that receive the same upstream state.
- Use spawn(...) only for runtime item collections or subtasks.
- In spawn(...), the same component runs once per item.
- Do not use spawn(...) to represent different specialized branch roles.
- Use reduce when multiple available outputs must become one downstream result.
""")


DSL2_DATAFLOW_MODEL = dedent("""\
DSL DATAFLOW MODEL

state
  The values available to the current component.

initial state
  At the start of a topology, the state is the scenario input.

upstream state
  The state received from the immediately previous component.

node output
  A node may emit one or more named values after compilation. The DSL does not
  name those values. The compiler chooses concrete field names.

state lifetime
  Global scenario inputs may be reused by any node.
  Intermediate node outputs flow only along DSL edges unless they are preserved,
  re-emitted, or carried forward by residual(...).

multiple-output state
  par(...), spawn(...), debate(...), and residual(...) can create several
  available values. A downstream node(..., reduce) is normally used to merge
  those values into one result.
""")


# ---------------------------------------------------------------------------
# Component semantics
# ---------------------------------------------------------------------------

DSL2_SEQ_SEMANTICS = dedent("""\
seq(c1, c2, ...)
  Sequential chain.
  Run c1, then c2, then each later component in order.
  The output state of each component becomes the upstream state for the next.

  Example:
    seq(node(N1, cot), node(N2, custom))

  Meaning:
    Run N1 first. Run N2 using N1's output state.
""")


DSL2_PAR_SEMANTICS = dedent("""\
par(c1, c2, ...)
  Fixed parallel fork.
  Every branch receives the exact same upstream state from the previous
  component.

  Branches may do different operations with that same state:
    - independent attempts
    - different perspectives
    - different checks
    - different transformations
    - different extraction strategies
    - different use of different fields emitted by the previous node

  Branches do not communicate while running.
  A branch does not see another branch's output until after par finishes.
  After all branches finish, every branch's final output is available downstream.

  Important:
    par does not automatically split state. It gives each branch the full
    upstream state. The compiler decides which fields each branch consumes.

  Example:
    seq(node(N1, custom), par(node(N2, cot), node(N3, custom)), node(N4, reduce))

  Meaning:
    N1 may emit multiple values, for example value_a and value_b.
    N2 and N3 both receive the full N1 output state.
    The compiler may make N2 consume value_a and N3 consume value_b.
    The compiler may also make both N2 and N3 consume both value_a and value_b
    if both branches need the full upstream state.
    N4 then merges the branch outputs.

  Use par when the number of branches is known in the topology and the branches
  can have different structural purposes.
""")


DSL2_SPAWN_SEMANTICS = dedent("""\
spawn(c)
  Dynamic fan-out over runtime items.

  Use spawn when the current state contains, or a previous node creates, a
  collection of runtime items or subtasks, such as:
    - subquestions
    - documents
    - evidence chunks
    - files
    - candidate answers
    - extracted entities
    - plan steps

  The same component c runs once per runtime item.
  Each run receives one item plus any shared upstream context needed for that
  item.
  The outputs from all spawned runs become available downstream.

  Important:
    spawn repeats the same operation across many runtime items.
    It is not for different specialized branch roles. Use par for that.

  If no runtime item collection exists in the upstream state, use an upstream
  node to create one before spawn.

  Example:
    seq(node(N1, custom), spawn(node(N2, cot)), node(N3, reduce))

  Meaning:
    N1 creates or exposes multiple items.
    N2 runs once per item.
    N3 merges all spawned outputs.
""")


DSL2_LOOP_SEMANTICS = dedent("""\
loop(c, n=int)
  Sequential repetition.
  Run the same component c exactly n times.
  Each iteration receives the previous iteration's output state.

  Use loop for fixed-count refinement, repeated checking, or iterative update.

  Example:
    loop(node(N1, cot), n=2)

  Meaning:
    Run N1 once, then run N1 again using the first iteration's output.
""")


DSL2_ROUTE_SEMANTICS = dedent("""\
route(node(N, gate), c1, c2, ...)
  Conditional routing.

  Run the gate node first.
  The gate reads the upstream state and outputs an explicit branch selection.
  The selection must identify exactly one route branch by branch position or by
  a branch label supplied during compilation.

  Exactly one branch executes.
  All non-selected branches are inactive.
  Non-selected branches do not run and cannot affect downstream state.

  A branch may be END.
  If END is selected, the current execution path returns immediately with the
  current state.

  Important:
    node(N, gate) is reserved for route.
    Do not write seq(node(N1, gate), ...).
    Do not write par(node(N1, gate), ...).
    Do not write spawn(node(N1, gate)).

  Avoid vague routing:
    Do not compile route as "if gate_output is truthy" unless the route has
    exactly two branches and the gate output explicitly names the two branch
    meanings.

  Example:
    route(node(N1, gate), node(N2, cot), node(N3, custom), END)

  Meaning:
    N1 chooses branch 1, branch 2, or END.
    Only the selected branch runs.

  Downstream compatibility:
    If route(...) is followed by another component, every non-END branch should
    produce a downstream state that the next component can consume.

  Important:
    route(...) does not produce multiple active branch outputs. Only one branch
    runs, so do not place node(..., reduce) immediately after route just to
    "merge" route branches. Use a normal downstream node for post-processing.
    A reduce after route is useful only if there are other active upstream
    values to merge, for example because route is inside par(...) or
    residual(...).
""")


DSL2_DEBATE_SEMANTICS = dedent("""\
debate(c1, c2, n=int)
  Alternating exchange between two components for n rounds.

  Each round:
    1. Run c1 using the shared upstream state and c2's previous output if it
       exists.
    2. Run c2 using the shared upstream state and c1's current output.
    3. Store both outputs for the next round.

  After n rounds, the final output of c1 and the final output of c2 are both
  available downstream.

  If one final result is needed after debate, use node(..., reduce).
""")


DSL2_RESIDUAL_SEMANTICS = dedent("""\
residual(c)
  Pass-through plus transformation.

  Preserve the upstream state unchanged.
  Run c on that same upstream state.
  After residual finishes, both the preserved upstream state and c's output are
  available downstream.

  Use residual when later components need both the original state and a derived
  or transformed value.

  If one final result is needed after residual, use node(..., reduce).
""")


DSL2_NODE_SEMANTICS = dedent("""\
node(id, op)
  One anonymous executable node.

  A node receives the upstream state and emits one or more named values chosen
  later by the compiler.

  The node ID is only for structural traceability.
  The node ID is not a role name.
  The node ID must not become the semantic identity of the agent.

  Valid examples:
    node(N1, cot)
    node(N2, custom)
    node(N3, reduce)

  Valid only inside route:
    route(node(N1, gate), node(N2, cot), END)

  Invalid:
    seq(node(N1, gate), node(N2, cot))
    par(node(N1, gate), node(N2, cot))
""")


DSL2_END_SEMANTICS = dedent("""\
END
  Immediate termination of the current execution path.

  END produces no new node output.
  If END is selected inside route, return the current state immediately and skip
  later components on that path.

  Use END mainly as:
    - a route branch
    - a final terminal path marker

  Invalid:
    seq(END, node(N1, cot))
""")


DSL2_SEMANTICS = _join(
    "DSL SEMANTICS",
    DSL2_SEQ_SEMANTICS,
    DSL2_PAR_SEMANTICS,
    DSL2_SPAWN_SEMANTICS,
    DSL2_LOOP_SEMANTICS,
    DSL2_ROUTE_SEMANTICS,
    DSL2_DEBATE_SEMANTICS,
    DSL2_RESIDUAL_SEMANTICS,
    DSL2_NODE_SEMANTICS,
    DSL2_END_SEMANTICS,
)


# ---------------------------------------------------------------------------
# Stage-specific guidance
# ---------------------------------------------------------------------------

DSL2_SEARCH_GUIDANCE = dedent("""\
DSL SEARCH GUIDANCE FOR SEEDER AND MUTATOR

When generating or mutating topologies:

- Think only about coordination structure.
- Do not choose semantic roles.
- Use node IDs only: N1, N2, N3, ...
- Keep the topology short.
- Prefer seq for simple pipelines.
- Use par when fixed branches should perform different processing on the same
  upstream state.
- Use spawn only when the task naturally has many runtime items or subtasks.
- Use route only when conditional activation/deactivation is structurally useful.
- Use loop only when fixed repeated refinement is useful.
- Use debate only when reciprocal exchange is structurally useful.
- Use residual only when later work must keep both original and transformed state.
- Use reduce after par, spawn, debate, or residual when a single result is needed.
""")


DSL2_COMPILER_GUIDANCE = dedent("""\
DSL COMPILER GUIDANCE

When compiling a topology into DSPy:

- Preserve the topology exactly: node IDs, operators, order, branches, and loops.
- Assign semantic roles only during compilation.
- Give every node concrete input and output fields.
- A downstream node may consume all or part of the upstream state.
- In par(...), every branch receives the full upstream state; each branch may
  consume different fields from that state.
- In spawn(...), each run receives one runtime item plus shared context.
- In route(...), compile the gate to produce an explicit branch selection field.
- In route(...), execute exactly one branch.
- If a route is followed by another component, make non-END branch outputs
  compatible with the downstream component.
- In reduce nodes, explicitly pass the relevant outputs from all active upstream
  branches or spawned runs. Do not pass raw branch objects.
- Do not let inactive route branches affect reduce inputs.
- END returns immediately from the current path.
""")


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

DSL2_VALID_EXAMPLES = dedent("""\
DSL VALID EXAMPLES

Simple chain:
  seq(node(N1, cot), node(N2, custom))

Parallel attempts or perspectives:
  seq(node(N1, custom), par(node(N2, cot), node(N3, cot)), node(N4, reduce))

Parallel use of different values emitted by one node:
  seq(node(N1, custom), par(node(N2, cot), node(N3, custom)), node(N4, reduce))

Dynamic item processing:
  seq(node(N1, custom), spawn(node(N2, cot)), node(N3, reduce))

Conditional routing:
  route(node(N1, gate), node(N2, cot), node(N3, custom), END)

Conditional routing followed by shared post-processing:
  seq(route(node(N1, gate), node(N2, cot), node(N3, custom)), node(N4, custom))

Route inside parallel structure, followed by real merge:
  seq(par(route(node(N1, gate), node(N2, cot), node(N3, custom)), node(N4, cot)), node(N5, reduce))

Residual preservation:
  seq(residual(node(N1, cot)), node(N2, reduce))
""")


DSL2_INVALID_EXAMPLES = dedent("""\
DSL INVALID EXAMPLES

Gate outside route:
  seq(node(N1, gate), node(N2, cot))

Gate inside par:
  par(node(N1, gate), node(N2, cot))

Spawn used for different branch roles:
  spawn(par(node(N1, cot), node(N2, custom)))

Unreachable component after END:
  seq(END, node(N1, cot))

Semantic names instead of anonymous IDs:
  seq(node(Planner, cot), node(Verifier, custom))
""")


# ---------------------------------------------------------------------------
# Assembled prompt blocks
# ---------------------------------------------------------------------------

# Shared canonical DSL reference. Use this when a prompt needs the DSL grammar,
# constraints, dataflow model, and semantics, but no stage-specific instructions.
DSL2_CORE_SPEC = _join(
    DSL2_PURPOSE,
    DSL2_GRAMMAR,
    DSL2_OPERATORS,
    DSL2_VALIDITY_RULES,
    DSL2_DATAFLOW_MODEL,
    DSL2_SEMANTICS,
)

# Stage 1 prompt block for topology generation and mutation. Used by the seeder
# and mutator, where the model should design structure but not compile DSPy code.
DSL2_SEARCH_SPEC = _join(
    DSL2_CORE_SPEC,
    DSL2_SEARCH_GUIDANCE,
    DSL2_VALID_EXAMPLES,
    DSL2_INVALID_EXAMPLES,
)

# Stage 2 prompt block for semantic compilation. Used by the compiler, where the
# model must preserve the provided topology exactly and turn it into executable
# DSPy dataflow. It intentionally omits topology examples so the compiler does
# not copy example shapes instead of the fixed input topology.
DSL2_COMPILER_SPEC = _join(
    DSL2_CORE_SPEC,
    DSL2_COMPILER_GUIDANCE,
)

# Complete reference block containing both search and compiler guidance. Use for
# documentation, debugging, or prompts that need the full DSL contract.
DSL2_FULL_SPEC = _join(
    DSL2_CORE_SPEC,
    DSL2_SEARCH_GUIDANCE,
    DSL2_COMPILER_GUIDANCE,
    DSL2_VALID_EXAMPLES,
    DSL2_INVALID_EXAMPLES,
)

# Backward-compatible canonical names for older imports. New code should prefer
# the DSL2_* constants above, especially DSL2_SEARCH_SPEC and DSL2_COMPILER_SPEC.
DSL_GRAMMAR = DSL2_GRAMMAR
DSL_SEMANTICS = DSL2_SEMANTICS
DSL_VALIDITY_RULES = DSL2_VALIDITY_RULES


__all__ = [
    "DSL_GRAMMAR",
    "DSL_SEMANTICS",
    "DSL_VALIDITY_RULES",
    "DSL2_PURPOSE",
    "DSL2_GRAMMAR",
    "DSL2_OPERATORS",
    "DSL2_VALIDITY_RULES",
    "DSL2_DATAFLOW_MODEL",
    "DSL2_SEMANTICS",
    "DSL2_SEARCH_GUIDANCE",
    "DSL2_COMPILER_GUIDANCE",
    "DSL2_VALID_EXAMPLES",
    "DSL2_INVALID_EXAMPLES",
    "DSL2_CORE_SPEC",
    "DSL2_SEARCH_SPEC",
    "DSL2_COMPILER_SPEC",
    "DSL2_FULL_SPEC",
]
