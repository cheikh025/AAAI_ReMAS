# ReMAS

Automated multi-agent LLM system design through evolutionary topology search, semantic compilation, and instruction optimization.

---

## Overview

Designing a multi-agent LLM system requires choosing how many agents to use, how they communicate, in what order they run, and what roles they play. This search space is enormous and task-dependent — manual design is slow and rarely optimal.

ReMAS automates this by treating agent system design as a search problem:

1. **Evolve** structurally diverse agent topologies over generations (Stage 1).
2. **Compile** each topology into a concrete, runnable DSPy workflow with task-specific roles and signatures (Stage 2).
3. **Optimize** the compiled workflow's instruction text (Stage 2).

The result is a task-specific multi-agent system that was discovered automatically rather than hand-crafted.

---

## Architecture

```
RobustOptimizer
│
├── TopologySeeder          generates initial population (Stage 1)
├── TopologyMutator         evolves topologies across generations (Stage 1)
│
├── CompilationSelector     per-member compilation orchestrator
│   ├── TopologyCompiler    topology → DSPy Workflow class (Stage 2)
│   ├── WorkflowRunner      executes compiled workflows, returns EvalResult
│   └── PromptOptimizer     COPRO instruction refinement (Stage 3)
│
├── Population              tracks members, fitness, parent selection
└── Benchmark               data loading, answer extraction, scoring
```

---

## Directory Structure

```
ReMAS/
├── core/
│   ├── llm.py                      LLMConfig, LLMClient (async OpenAI wrapper)
│   ├── optimizer.py                Main orchestrator — RobustOptimizer + RunResult
│   ├── persistence.py              PersistenceManager for run artifacts
│   ├── population.py               Member, Population models
│   └── topology.py                 Topology data model
├── search/
│   ├── seeder.py                   TopologySeeder — generates initial population
│   ├── mutator.py                  TopologyMutator — evolves topologies
│   ├── prompts.py                  Seeder templates
│   └── mutation_prompts.py         Mutator templates
├── compile/
│   ├── compiler.py                 TopologyCompiler topology → DSPy Workflow
│   ├── selector.py                 CompilationSelector — iterative refinement
│   ├── scenario_describer.py       Scenario grounding via few-shot examples
│   └── prompts.py                  Compiler templates
├── evaluate/
│   ├── runner.py                   WorkflowRunner — executes dspy.Module workflows
│   ├── prompt_optimizer.py         COPRO wrapper for instruction refinement
│   └── utils.py                    Loading/scoring utilities
├── benchmark/
│   ├── benchmark.py                Abstract base class
│   ├── mmlu_pro_benchmark.py       MMLU-Pro (14 categories, 10-way MCQ)
│   ├── math_benchmark.py           MATH (Competition math)
│   └── fullstack_benchmark.py      FullStackBench (Code generation)
├── scripts/
│   ├── experiment_mmlu_pro.py      Run MMLU-Pro evolutionary search
│   ├── experiment_math.py          Run MATH evolutionary search
│   ├── experiment_fullstack.py      Run FullStack evolutionary search
│   ├── visualize_run.py            Interactive tree visualization
│   └── eval_best_workflow.py       Held-out evaluation of best member
└── prompts/
    ├── dsl.py                      Topology DSL grammar and combinators
    └── dspy_conventions.py         DSPy operator mapping rules
```

---

## Quick Start

1.  **Environment Setup**:
    ```bash
    pip install -r requirements.txt
    cp .env.example .env  # Add your OPENROUTER_API_KEY
    ```

2.  **Run an Experiment**:
    ```bash
    # Run MMLU-Pro evolution
    python scripts/experiment_mmlu_pro.py
    ```

3.  **Visualize Results**:
    ```bash
    python scripts/visualize_run.py artifacts/mmlu_pro
    ```

4.  **Evaluate Best Member**:
    ```bash
    python scripts/eval_best_workflow.py
    ```

---

## Module Reference: `RobustOptimizer`

The main orchestrator that wires together all components.

```python
from ReMAS.core.optimizer import RobustOptimizer
from ReMAS.core.llm import LLMConfig

optimizer = RobustOptimizer(
    topology_llm=LLMConfig(model="...", api_key="..."),
    compiler_llm=LLMConfig(model="...", api_key="..."),
    executor_lm_kwargs={"model": "...", "temperature": 1.0},
    benchmark=MMLUPro(),
    scenarios=scenarios,
    task_description="Answer academic multiple-choice questions.",
    output_dir=Path("artifacts/mmlu_pro"),
    initial_population_size=8,
    generation_limit=10,
    compilations_per_scenario=3,
    fitness_threshold=1.0,
    seed=42,
)

result = await optimizer.run()
```

---

## Output Artifacts

After a run, `artifacts/` contains:
- `config.json`: Run hyperparameters and model settings.
- `final_results.json`: Final population ranked by fitness.
- `members/`: Directory per member containing:
  - `topology.json`: DSL expression and rationale.
  - `member.json`: Aggregate scores and metadata.
  - `{scenario_id}/`: Best compiled `workflow.py` and evaluation details.
- `generations/`: Snapshots of the population at each generation.
- `token_usage.json`: Comprehensive token tracking across all stages.
