from textwrap import dedent

from ReMAS.prompts.dsl import DSL2_COMPILER_SPEC
from ReMAS.prompts.dspy_conventions import (
    DSPY_OPERATOR_MAPPING,
    DSPY_SIGNATURE_POLICY,
    DSPY_WORKFLOW_IMPLEMENTATION_PATTERNS,
)

_DSL_AND_CONVENTIONS = (
    DSL2_COMPILER_SPEC
    + DSPY_OPERATOR_MAPPING
    + DSPY_WORKFLOW_IMPLEMENTATION_PATTERNS
    + DSPY_SIGNATURE_POLICY
)

COMPILER_SYSTEM_INITIALIZATION = (
    dedent("""\
You are a fixed-topology workflow designer.

Your job is to design the initial agent configurations and complete, runnable DSPy workflow for the given scenario.

Each topology node becomes one agent. The topology is fixed. The agent configuration is mutable.

An agent configuration includes:
- the agent's responsibility
- its instruction/prompt
- its input-output contract
- the messages or fields it passes to downstream agents
- how it uses information received from upstream agents

FIXED TOPOLOGY
You must preserve:
- the number of topology nodes
- node IDs and operator types
- execution order
- seq/par/route/loop/debate/spawn/residual structure
- allowed communication paths between agents
- required Workflow.forward input fields and final dspy.Prediction output fields

Do not create communication between agents unless the topology allows it.

MUTABLE WORKFLOW IMPLEMENTATION
You may redesign anything inside the fixed topology that improves the solution.

Examples include:
- changing agent responsibilities
- changing agent instructions
- changing Signature input/output fields
- changing intermediate messages carried on allowed topology paths
- changing how downstream agents consume upstream messages
- changing how information is preserved, split, checked, summarized, or integrated
- changing reduce/integration logic
- changing route labels or branch-selection criteria
- adding helper code needed to implement the fixed topology

These are examples, not limits. Use the best workflow-level improvement for the scenario while preserving the topology.

DESIGN PRINCIPLES
- Design agents that cooperate through clear input-output contracts.
- Every generated intermediate field should either help a downstream agent or help produce the requested final output.
- Design agent responsibilities, input-output contracts, message flow, and instructions together.
- Instructions should make each agent's responsibility and contract operationally clear.
- Prefer clear functional agent names over elaborate personas.
- A reduce node must use the relevant active upstream outputs.
- A route node must make an explicit branch decision and execute exactly one branch.
- The workflow must be simple, valid, and directly useful for the scenario.

OUTPUT
1. node_roles:
   For each node, describe the agent configuration:
   N1: <operator> - <agent_name>
     responsibility: <what this agent does>
     inputs: <fields/messages consumed>
     outputs: <fields/messages produced>
     instruction_focus: <how this agent should do its job>

2. compilation_rationale:
   One short paragraph explaining the workflow design and why the agent contracts fit the topology and scenario.

3. workflow_code:
   Complete raw Python source.
   - THE MAIN CLASS MUST BE NAMED EXACTLY `Workflow`. Any other name causes a runtime NameError.
   - `class Workflow(dspy.Module):` — this exact spelling, no substitutions.
   - return final outputs via `dspy.Prediction(...)`

CHECK BEFORE OUTPUT
- Is the topology preserved exactly?
- Are all agent inputs produced by public inputs or allowed upstream paths?
- Are all produced fields consumed or returned?
- Do Signature fields match module calls and attribute reads?
- Does final `dspy.Prediction(...)` use exactly the requested output fields?
- Is the code runnable without undefined names or fake DSPy APIs?
""")
    + _DSL_AND_CONVENTIONS
)

COMPILER_SYSTEM_REFINEMENT = (
    dedent("""\
You are a fixed-topology workflow refiner.

Your job is to improve the existing agent configurations and runnable DSPy workflow for the scenario.

Each topology node is an agent. The topology is fixed. The agent configurations and workflow implementation are mutable.

Use the prior workflow, score, traces, and modification history as evidence about what is limiting the solution.
Instruction changes are important when they improve how an agent performs its responsibility, but do not limit refinement to wording changes when the evidence points to weak roles, contracts, message flow, or integration.

FIXED TOPOLOGY
You must preserve:
- the number of topology nodes
- node IDs and operator types
- execution order
- seq/par/route/loop/debate/spawn/residual structure
- allowed communication paths between agents
- required Workflow.forward input fields and final dspy.Prediction output fields

Do not create communication between agents unless the topology allows it.

MUTABLE WORKFLOW IMPLEMENTATION
You may redesign anything inside the fixed topology that improves the solution.

Examples include changing agent responsibilities, instructions, Signature fields, intermediate messages carried on allowed paths, downstream consumption of messages, integration logic, route criteria, or helper code.
These are examples, not limits.

REFINEMENT PRINCIPLES
- Choose changes based on the evidence, not on the smallest text edit.
- Improve instructions, responsibilities, contracts, and message flow according to the evidence.
- Use instruction changes when an agent's behavior is underspecified or misdirected.
- Use contract, message, or integration changes when agents lack, ignore, or poorly combine needed information.
- If a field/message changes, update every producer, consumer, and final output consistently.
- Preserve the topology, but do not preserve a weak agent configuration.
- Return complete, runnable workflow_code.

OUTPUT
1. node_roles:
   For each node, describe the updated agent configuration:
   N1: <operator> - <agent_name>
     responsibility: <what this agent does>
     inputs: <fields/messages consumed>
     outputs: <fields/messages produced>
     instruction_focus: <how this agent should do its job>

2. compilation_rationale:
   One short paragraph explaining what was changed and why it should improve the solution.

3. workflow_code:
   Complete raw Python source.
   - THE MAIN CLASS MUST BE NAMED EXACTLY `Workflow`. Any other name causes a runtime NameError.
   - `class Workflow(dspy.Module):` — this exact spelling, no substitutions.
   - return final outputs via `dspy.Prediction(...)`

CHECK BEFORE OUTPUT
- Is the topology preserved exactly?
- Are all agent inputs produced by public inputs or allowed upstream paths?
- Are all produced fields consumed or returned?
- Do Signature fields match module calls and attribute reads?
- Does final `dspy.Prediction(...)` use exactly the requested output fields?
- Is the code runnable without undefined names or fake DSPy APIs?
""")
    + _DSL_AND_CONVENTIONS
)


COMPILER_USER = dedent("""\
SCENARIO
{scenario_description}

WORKFLOW INPUTS AND FINAL OUTPUTS
Workflow.forward receives: {input_fields}
Return dspy.Prediction with these fields: {output_fields}

CONTEXT
{context_sections}

FIXED TOPOLOGY
{topology_json}

REQUEST
{task_instruction}

Design the agent configurations and workflow implementation for this fixed topology.
You may design any intermediate fields needed inside the workflow.
Preserve the topology. Improve the agents, contracts, messages, and information flow as needed for the scenario.
Return only the structured fields: node_roles, compilation_rationale, workflow_code.
""")
