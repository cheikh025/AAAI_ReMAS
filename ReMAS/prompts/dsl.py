from textwrap import dedent


def _join(*sections: str) -> str:
    return "\n".join(section.strip() for section in sections if section.strip()) + "\n"


# ---------------------------------------------------------------------------
# Shared DSL truth
# ---------------------------------------------------------------------------

DSL2_PURPOSE = dedent("""\
DSL PURPOSE

This DSL describes only workflow topology: execution order, branching,
routing, repetition, aggregation points, and allowed communication paths.

It does not define agent roles, prompts, field names, or message schemas.
Those are chosen later when the fixed topology is turned into a runnable
workflow for a specific scenario.

Because the topology must be reusable across scenarios, node IDs must stay
anonymous. Do not put task names or agent role names such as Planner, Verifier,
Judge, Solver, Critic, Writer, Extractor, or DomainExpert in the topology.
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
  | route(node(id, op), component, component, ...)
  | debate(component, component, ..., n=int)
  | residual(component)
  | END

op     := cot | predict | reduce
id     := N1 | N2 | N3 | ...
""")


DSL2_OPERATORS = dedent("""\
DSL OPERATORS

cot
  A reasoning-oriented node. It is appropriate when the step benefits from
  deliberate reasoning before producing its output, such as solving, checking,
  or comparing. These are examples, not limits.

predict
  A direct-output node. It is appropriate when the step can produce its output
  directly from the available inputs, such as selecting, extracting, or
  formatting. These are examples, not limits.

reduce
  An integration node. It is appropriate when the step must combine multiple
  active upstream outputs into one downstream state, especially after par,
  spawn, or debate. These are examples, not limits.
""")


DSL2_VALIDITY_RULES = dedent("""\
DSL VALIDITY RULES

- The topology must be one DSL expression.
- Use node IDs N1, N2, N3, ... by first appearance from left to right.
- Node IDs must be unique and contiguous.
- Do not use task names, agent role names, or descriptive node IDs.
- Every node must be reachable.
- seq(...) and par(...) must contain at least two components.
- loop(component, n=int) must use a positive integer n.
- debate(component, component, ..., n=int) must contain at least two components
  and a positive integer n.
- route(...) must start with node(N, cot) or node(N, predict).
- route(...) must have at least two branches after the routing decision node.
- END may appear only as a route branch or terminal path marker.
- END must not appear before components that should still run on the same path.
- Use reduce only when multiple active upstream outputs need explicit
  integration into one downstream state.
""")


DSL2_DATAFLOW_MODEL = dedent("""\
DSL DATAFLOW MODEL

state
  The data packet available at one point in the topology. It is passed only
  along execution paths allowed by the DSL.

initial state
  At the start of a topology, the state is the scenario input.

upstream state
  The data made available to a component by the component or branch that leads
  into it.

node output
  The DSL does not name fields. During workflow design, each node is assigned
  concrete inputs and outputs.

state lifetime
  Scenario inputs may be reused by any node when the workflow is implemented.
  Intermediate outputs are not shared memory. A later node can use an earlier
  intermediate value only if it arrives through an allowed topology path, is
  produced again, or is preserved by residual(...).

multiple-output state
  par(...), spawn(...), and debate(...) can make multiple active outputs
  available downstream. Use reduce only when those outputs need explicit
  integration before later work continues.
""")


# ---------------------------------------------------------------------------
# Component semantics
# ---------------------------------------------------------------------------

DSL2_SEQ_SEMANTICS = dedent("""\
seq(c1, c2, ...)
  Sequential chain.
  Run c1, then c2, then each later component in order.
  Each argument may be any component, not only a node.
  The state produced by each component is the normal upstream state for the next.
  seq does not fork, skip, or merge paths by itself.

  Examples:
    seq(node(N1, cot), node(N2, predict))
    seq(node(N1, predict), loop(node(N2, cot), n=2), node(N3, predict))

  Meaning:
    In the first example, run N1 first. Run N2 using the state produced by N1.
    In the second example, run N1 first. Run the loop using N1's state. Then
    run N3 using the loop's final state.
""")


DSL2_PAR_SEMANTICS = dedent("""\
par(c1, c2, ...)
  Fixed parallel fork.
  All branches run. par does not select, skip, or deactivate branches.
  Each branch may be any component, not only a node.
  Every branch receives the same upstream state from the incoming path.

  Branches may do different operations with that same state. Examples include,
  but are not limited to:
    - independent attempts
    - different perspectives
    - different checks
    - different transformations
    - different extraction strategies
    - different use of fields available in the upstream state

  Branches do not communicate while running.
  A branch does not see another branch's output until after par finishes.
  After par finishes, the branch output states are available to the next
  component along the outgoing path from par.

  Important:
    par does not automatically split state. The workflow designer decides which
    fields each branch consumes.
    Use reduce only when the branch outputs need explicit integration into one
    downstream state.

  Examples:
    par(node(N1, cot), node(N2, predict))
    seq(node(N1, predict), par(node(N2, cot), node(N3, predict), node(N4, cot)), node(N5, reduce))
    seq(par(node(N1, predict), loop(node(N2, cot), n=2), seq(node(N3, predict), node(N4, cot))), node(N5, reduce))

  Meaning:
    The first example runs two branches from the same upstream state.
    The second example runs N1 first, then runs N2, N3, and N4 as parallel
    branches. N5 runs after all three branches finish and integrates their
    branch outputs.
    The third example shows that par branches may be components. It has three
    branches: one node, one loop, and one seq. Each branch starts from the same
    incoming state. Inside a branch, normal component semantics still apply. N5
    runs after all branches finish and integrates the branch outputs.

  Use par when the number of branches is known in the topology and the branches
  can have different structural purposes.
""")


DSL2_SPAWN_SEMANTICS = dedent("""\
spawn(c)
  Dynamic fan-out of one repeatable operation over runtime items or subtasks.

  The spawned component c should represent one clear operation that can be
  applied independently to each item or subtask. The number of spawned runs is
  determined by runtime data, not by the topology.

  Use spawn when the upstream state contains, or an earlier component creates, a
  collection of runtime items or subtasks, such as:
    - subquestions
    - documents
    - evidence chunks
    - files
    - candidate answers
    - extracted entities
    - plan steps

  Each run uses the same component structure and responsibility; only the item
  or subtask changes. Each run receives one item or subtask plus relevant context
  carried in the upstream state.

  Spawned runs do not communicate while running.
  After spawn finishes, the collection of per-item outputs is available downstream.

  Important:
    spawn is for repeating one operation across many runtime items.
    It is not for fixed specialized branches. Use par for that.
    If no runtime item collection exists in the upstream state, use an upstream
    component to create one before spawn.

  Example:
    seq(node(N1, predict), spawn(node(N2, cot)), node(N3, reduce))

  Meaning:
    N1 creates or exposes multiple items.
    N2 runs once per item using the same operation each time.
    N3 integrates the per-item outputs after all spawned runs finish.

""")


DSL2_LOOP_SEMANTICS = dedent("""\
loop(c, n=int)
  Fixed-count sequential repetition.
  Run the same component c exactly n times.
  c may be any component, not only a node.
  The repeat count n is fixed in the topology, not decided at runtime.
  Each iteration receives the state produced by the previous iteration.

  Use loop for fixed-count refinement, repeated checking, or iterative update.

  Example:
    loop(node(N1, cot), n=2)

  Meaning:
    Run N1 once, then run N1 again using the state produced by the first run.
""")


DSL2_ROUTE_SEMANTICS = dedent("""\
route(node(N, op), c1, c2, ...)
  Conditional single-path execution.

  Run the first node to choose one branch from the incoming state.
  The first node is the selector, not a branch.
  Each branch may be any component or END.

  Exactly one branch runs.
  Non-selected branches do not run and do not produce downstream state.
  After the selected branch finishes, its output state is the route output state.

  If END is selected, execution on that path stops immediately with the current state.

  Important:
    The selector must be node(N, cot) or node(N, predict).
    Use cot when the selection benefits from reasoning.
    Use predict when the selection is direct.
    Use at least two branches after the selector.

  Avoid vague routing:
    The selector output must explicitly identify which branch to take.
    Do not implement route as a truthy/falsy check unless the route has exactly
    two explicit branch meanings.

  Examples:
    route(node(N1, predict), node(N2, cot), node(N3, predict), END)
    route(node(N1, predict), node(N2, cot), par(node(N3, predict), node(N4, cot)))

  Meaning:
    In the first example, N1 selects one of three branches: N2, N3, or END.
    In the second example, N1 selects one of two branches: N2 or the par
    component. If the par branch is selected, N3 and N4 both run
    according to par semantics. Only the selected route branch runs.
""")


DSL2_DEBATE_SEMANTICS = dedent("""\
debate(c1, c2, ..., n=int)
  Multi-participant iterative exchange for a fixed number of rounds.
  Use at least two components. Each participant may be any component.

  Round 1: all participants run independently from the same incoming state.
  Rounds 2..n: each participant runs again using the same incoming state plus
  the previous-round outputs from the other participants.

  Participants update in parallel within each round.
  A participant does not see another participant's current-round output until
  the next round.
  After the final round, the final output states of all participants are
  available downstream.

  Use debate when multiple components should iteratively compare, challenge, or
  revise their outputs before downstream integration.

  Use reduce after debate only when the final participant outputs need explicit
  integration into one downstream state.

  Examples:
    debate(node(N1, cot), node(N2, cot), n=2)
    seq(debate(node(N1, cot), node(N2, cot), node(N3, cot), n=3), node(N4, reduce))

  Meaning:
    The first example runs two components that exchange work for 2 rounds.
    The second example runs three independent components (e.g., three different 
    experts) that exchange their thoughts and critique each other for 3 rounds. 
    N4 then reads all three final perspectives to produce the final synthesized answer.
""")


DSL2_RESIDUAL_SEMANTICS = dedent("""\
residual(c)
  Preserve the incoming state while also running a transformation.

  Run component c using the state that enters residual.
  After c finishes, both the state that entered residual and c's output state are
  available downstream.
  c may be any component, not only a node.

  residual does not integrate those states into one result by itself.
  The next component may consume the preserved incoming state, c's output state,
  or both.

  Use residual when later work needs access to both the state before c and the
  state produced by c.

  Example:
    seq(node(N1, predict), residual(node(N2, cot)), node(N3, predict))

  Meaning:
    N1 runs first. residual then receives N1's output state. N2 runs using that
    state. After residual finishes, N3 can use both the state that entered
    residual and the output produced by N2.
""")


DSL2_NODE_SEMANTICS = dedent("""\
node(id, op)
  One anonymous executable step.

  A node receives the upstream state and produces an output state.
  The DSL does not define the node's responsibility, fields, or prompt; those
  are assigned later during workflow design.

  The id is only a structural label such as N1, N2, N3.
  It must not be a task name, role name, or agent identity.
""")


DSL2_END_SEMANTICS = dedent("""\
END
  Terminal marker for the current execution path.

  END produces no new node output.
  If END is selected inside route, that path terminates with the current state.

  END may appear only as:
    - a route branch
    - a final terminal path marker

  Invalid:
    seq(END, node(N1, cot))
""")


DSL2_SEMANTICS = _join(
    "DSL SEMANTICS",
    DSL2_NODE_SEMANTICS,
    DSL2_END_SEMANTICS,
    DSL2_SEQ_SEMANTICS,
    DSL2_PAR_SEMANTICS,
    DSL2_SPAWN_SEMANTICS,
    DSL2_LOOP_SEMANTICS,
    DSL2_ROUTE_SEMANTICS,
    DSL2_DEBATE_SEMANTICS,
    DSL2_RESIDUAL_SEMANTICS,
)


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

DSL2_VALID_EXAMPLES = dedent("""\
DSL VALID EXAMPLES

These examples show valid syntax and dataflow only. They are not preferred
patterns.

Single executable step:
  node(N1, predict)

Sequential chain:
  seq(node(N1, cot), node(N2, predict))

Parallel branches with explicit integration:
  seq(par(node(N1, cot), node(N2, predict)), node(N3, reduce))

Dynamic item processing:
  seq(node(N1, predict), spawn(node(N2, cot)), node(N3, reduce))

Fixed-count iteration:
  seq(loop(node(N1, cot), n=2), node(N2, predict))

Conditional routing:
  route(node(N1, predict), node(N2, cot), node(N3, predict))

Route branch may be a component:
  route(node(N1, cot), node(N2, predict), par(node(N3, predict), node(N4, cot)), END)

Debate followed by explicit integration:
  seq(debate(node(N1, cot), node(N2, cot), n=2), node(N3, reduce))

Residual preservation:
  seq(residual(node(N1, cot)), node(N2, predict))
""")


DSL2_INVALID_EXAMPLES = dedent("""\
DSL INVALID EXAMPLES

Unknown node operator:
  node(N1, custom)

Unknown route/gate operator:
  route(node(N1, gate), node(N2, cot), END)

Reduce used as routing decision node:
  route(node(N1, reduce), node(N2, cot), END)

Route with only one branch:
  route(node(N1, predict), node(N2, cot))

Spawn used for different branch roles:
  spawn(par(node(N1, cot), node(N2, predict)))

Unreachable component after END:
  seq(END, node(N1, cot))

Skipped node ID:
  seq(node(N1, cot), node(N3, predict))

Duplicate node ID:
  seq(node(N1, cot), node(N1, predict))

Task or agent role names instead of anonymous IDs:
  seq(node(Planner, cot), node(Verifier, predict))

Reduce with only one upstream node (reduce requires multiple active upstream outputs):
  seq(node(N1, cot), node(N2, reduce))
  route(node(N1, predict), seq(node(N2, cot), node(N3, reduce)), node(N4, predict))
""")


# ---------------------------------------------------------------------------
# Assembled prompt blocks
# ---------------------------------------------------------------------------

# Shared canonical DSL reference. Use this when a prompt needs the DSL grammar,
# constraints, dataflow model, and component behavior, but no search/design instructions.
DSL2_CORE_SPEC = _join(
    DSL2_PURPOSE,
    DSL2_GRAMMAR,
    DSL2_OPERATORS,
    DSL2_VALIDITY_RULES,
    DSL2_DATAFLOW_MODEL,
    DSL2_SEMANTICS,
)

# Stage 1 prompt block for topology generation and mutation. Used by the seeder
# and mutator, where the model should design structure but not compile workflow code.
DSL2_SEARCH_SPEC = _join(
    DSL2_CORE_SPEC,
    DSL2_VALID_EXAMPLES,
    DSL2_INVALID_EXAMPLES,
)

# Workflow-design prompt block. Used when the model must preserve the provided
# topology exactly and turn it into executable dataflow. It intentionally
# omits topology examples so the model does not copy example shapes instead of
# the fixed input topology.
DSL2_COMPILER_SPEC = _join(
    DSL2_CORE_SPEC,
)

# Complete reference block containing both search and workflow-design guidance. Use for
# documentation, debugging, or prompts that need the full DSL contract.
DSL2_FULL_SPEC = _join(
    DSL2_CORE_SPEC,
    DSL2_VALID_EXAMPLES,
    DSL2_INVALID_EXAMPLES,
)

__all__ = [
    "DSL2_PURPOSE",
    "DSL2_GRAMMAR",
    "DSL2_OPERATORS",
    "DSL2_VALIDITY_RULES",
    "DSL2_DATAFLOW_MODEL",
    "DSL2_SEMANTICS",
    "DSL2_VALID_EXAMPLES",
    "DSL2_INVALID_EXAMPLES",
    "DSL2_CORE_SPEC",
    "DSL2_SEARCH_SPEC",
    "DSL2_COMPILER_SPEC",
    "DSL2_FULL_SPEC",
]
