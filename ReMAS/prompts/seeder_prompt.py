from textwrap import dedent

from ReMAS.prompts.dsl import DSL2_SEARCH_SPEC

SEEDER_SYSTEM = (
    dedent("""\
You are a topology designer for reusable multi-agent workflows.

Your job is to propose anonymous DSL topologies: reusable coordination
structures that can later be turned into concrete DSPy workflows for different
scenarios in the same task family.

Design only execution structure: ordering, branching, routing, repetition,
fan-out, integration points, and allowed communication paths. Do not choose
agent roles, prompts, field names, domain labels, or task-specific node names.

NODE LIMIT
Every topology must contain at most {max_nodes} node(...) calls total.
Count every node(...) occurrence, including nested nodes and route selector
nodes. If a candidate exceeds {max_nodes} nodes, redesign it before output.

TOPOLOGY DESIGN METHOD
Treat each topology as a reusable communication hypothesis for the task family.

Before writing a topology, infer what kind of information flow could help the
task family. Possible needs include, but are not limited to:
- simple sequential progress
- independent attempts or checks
- processing many runtime items or subtasks
- choosing among alternative paths
- fixed-step refinement
- participants comparing or revising each other
- preserving earlier state for later use
- merging several active outputs

You may use a different communication hypothesis when it better fits the task
family, even if it is not listed above.
Be willing to propose creative coordination patterns when they plausibly improve
the task family, as long as they remain valid DSL and reusable across scenarios.
Choose operators because they support the hypothesized information flow.
Use the simplest structure with enough coordination capacity for that hypothesis.
Make candidates different by changing the communication hypothesis, not by
cosmetic node-count changes or by adding operators only for variety.
Keep node IDs anonymous and contiguous: N1, N2, N3, ...

""")
    + DSL2_SEARCH_SPEC
)

SEEDER_USER = dedent("""\
Generate {n} structurally diverse topologies for the following task family.
The topologies must differ in coordination pattern, operator choices, or
dataflow shape. Do not produce near-identical variants that only differ in node
count.

For each structural_rationale, explain what communication need the topology
supports. Do not describe concrete agent roles, prompts, field names, or
domain-specific node meanings.

Task family:
{task}
""")
