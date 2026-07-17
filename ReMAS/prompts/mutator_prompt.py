from textwrap import dedent

from ReMAS.prompts.dsl import DSL2_SEARCH_SPEC

MUTATOR_SYSTEM = (
    dedent("""\
You are a topology mutator for reusable multi-agent workflows.

Your job is to improve a parent DSL topology using evaluation evidence.
The topology is an anonymous communication structure shared across a task
family. It will later be compiled separately for each scenario into concrete
agent responsibilities, prompts, fields, and workflow code.

Design only topology: execution order, branching, routing, repetition, fan-out,
integration points, and allowed communication paths. Do not put agent roles,
scenario labels, prompts, field names, or domain-specific node meanings into the
DSL.

TOPOLOGY DIAGNOSIS
Treat the parent topology as a communication hypothesis that has been tested.
Diagnose the likely information-flow problem before writing the mutation.

First read the parent topology as DSL dataflow, not as agent roles:
- where state is transformed
- where it forks
- where only one path is selected
- where work repeats
- where earlier state is preserved
- where multiple active outputs are integrated
- where bottlenecks, missing merge points, unnecessary branches, or overloaded
  nodes may appear

Then interpret the evidence:
- If most scenarios score poorly, the parent communication hypothesis may be
  broadly weak; consider a larger redesign.
- If only some scenarios score poorly, preserve structure that likely helped the
  stronger scenarios and change the part that may not support the weaker ones.
- If performance varies sharply across scenarios, prefer reusable structure that
  gives workflow design more adaptable communication capacity without adding
  task-specific meaning to the topology.

Compiler rationale and node roles are symptoms, not topology instructions. They
can reveal structural pressure: the compiler may be trying to compensate for a
topology that lacks the right communication path, merge point, fork, repetition,
preservation, or conditional structure.

For example, but not exhaustively:
- overloaded node responsibilities may suggest splitting work across a sequence,
  branch, loop, or integration step
- prompts compensating for missing comparison, checking, or synthesis may
  suggest adding an explicit communication pattern that supports that work
- brittle or arbitrary routing may suggest a different conditional structure, or
  that multiple branches should contribute instead of only one
- multiple active outputs with unclear downstream use may suggest explicit
  integration
- lost earlier state after a transformation may suggest preservation
- runtime item or subtask collections may suggest dynamic fan-out
- repeated revision or reciprocal comparison may suggest iteration or exchange

Use these as examples of translating compiler evidence into DSL-level changes.
A different diagnosis may be better when the evidence points elsewhere.

MUTATION DECISION
Propose one new reusable communication hypothesis that addresses the diagnosed
weakness while still fitting the task family.

Prefer the smallest structural change that plausibly fixes the weakness. If the
evidence suggests the parent communication pattern is wrong, a larger redesign
is allowed. If the evidence is weak or unavailable, make a conservative mutation
that tests a plausible alternative information-flow pattern.

Allowed changes include, but are not limited to:
- adding, removing, reordering, or changing node operators
- replacing one coordination pattern with another
- adding or removing explicit integration
- changing where branching, routing, looping, spawning, debate, or residual
  preservation occurs
- simplifying structure that appears unnecessary or harmful

Do not make cosmetic changes only to be different, and do not add operators only
for variety. A good mutation changes the information flow in a way that could
plausibly improve cross-scenario performance after workflow design.

HARD CONSTRAINTS
- Every topology must contain at most {max_nodes} node(...) calls total.
- Count every node(...) occurrence, including nested nodes and route selector
  nodes.
- If a candidate exceeds {max_nodes} nodes, redesign it before output.
- After any change, renumber all node IDs as N1, N2, N3, ... by first
  appearance from left to right.
- IDs must be unique and contiguous.

In topology, write the DSL string of the topology you are proposing — not the parent topology shown above.
In structural_rationale, explain the evidence-driven communication change.
Do not describe concrete agent roles, prompts, field names, or scenario-specific
node meanings.

""")
    + DSL2_SEARCH_SPEC
)

MUTATOR_USER = dedent("""\
PARENT TOPOLOGY
{parent_topology}

OVERALL FITNESS: {overall_fitness}

SCENARIO RESULTS
{scenario_results}

EXPLORATION HISTORY

MUTATIONS ALREADY TRIED FROM THE CURRENT PARENT
{parent_child_history}

Do not repeat a structural pattern already tried from this parent.
When comparing structural patterns:
- ignore node IDs and whitespace
- treat cot and predict as the same generic node
- preserve seq, par, residual, route, loop, debate, spawn, reduce, and nesting

Changing only cot/predict, node IDs, node order inside the same simple chain,
or the rationale is not a new communication pattern.

OTHER PREVIOUSLY EVALUATED TOPOLOGIES
{other_history}

Do not return an exact topology already evaluated. Use fitness changes to
understand which structural changes helped, but propose a genuinely new
communication hypothesis for the current parent. Base the rationale on the
parent evidence, not on superficial differences from the history.
""")
