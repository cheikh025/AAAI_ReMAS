# ReMAS

ReMAS searches for task-specific multi-agent LLM workflows. It evolves topology
DSL programs, compiles each topology into runnable Python workflow code, evaluates the
compiled workflows on benchmark scenarios, and saves all run artifacts.

## Overview

The system has two main stages:

1. Start from a fixed minimal single-node topology (`node(N1, cot)`) and mutate
   candidate multi-agent topologies from it across generations.
2. Compile each topology into a concrete `Workflow` and evaluate it.

Every candidate is evaluated on the scenario's full evaluation set, so all
candidates within a scenario are directly comparable.

The main entrypoint is `RobustOptimizer`, which wires together topology search,
compilation, evaluation, population selection, and artifact persistence.

## Architecture

```text
RobustOptimizer
├── SEED_TOPOLOGY           fixed single-node baseline seed
├── TopologyMutator         topology mutation across generations
├── CompilationSelector     per-scenario compile/evaluate/select loop
│   ├── TopologyCompiler    topology DSL -> Python Workflow code
│   └── WorkflowRunner      executes compiled workflow code
├── Population              member tracking and selection
└── Benchmark               data loading, labels, and scoring
```

## Repository Layout

```text
ReMAS/
├── benchmark/              benchmark loaders and filtered benchmark slices
├── compile/                scenario grounding, topology compilation, selection
├── core/                   optimizer, LLM client, persistence, population
├── evaluate/               workflow execution and scoring
├── experiments/            shared CLI/config/reporting helpers for scripts
├── prompts/                DSL, compiler, seeder, mutator, and LLMAgent prompt text
└── search/                 topology seeding and mutation

scripts/
├── experiment_mmlu_pro.py  MMLU-Pro evolutionary search
├── experiment_math.py      MATH evolutionary search
├── experiment_fullstack.py FullStackBench evolutionary search
├── experiment_scicode.py   SciCode trajectory search
├── experiment_gpqa_transfer.py GPQA Diamond transfer search
├── eval_best_workflow.py   held-out evaluation for standard evolved members
├── eval_gpqa_transfer.py   held-out evaluation for GPQA transfer workflows
├── build_gpqa_transfer_data.py builder for canonical GPQA dataset manifests
├── download_scicode_data.py SciCode dataset downloader
└── visualize_run.py        interactive search-tree visualization
```

## Setup

Install the package from the repository root:

```bash
python3 -m pip install -e .
```

Copy `.env.example` to `.env` and set your API keys:

```bash
cp .env.example .env
```

Or set environment variables directly:

```bash
export OPENROUTER_API_KEY=your_key_here
```

For local OpenAI-compatible servers:

```bash
export OPENROUTER_API_KEY=local
export LOCAL_BASE_URL=http://localhost:8000/v1
```

FullStackBench evaluation also needs a running SandboxFusion-compatible endpoint:

```bash
export SANDBOX_FUSION_ENDPOINT=http://localhost:8080
```

The visualization script requires Plotly:

```bash
python3 -m pip install plotly
```

## Running Experiments

MMLU-Pro:

```bash
python3 scripts/experiment_mmlu_pro.py
```

MATH:

```bash
python3 scripts/experiment_math.py
```

FullStackBench:

```bash
python3 scripts/experiment_fullstack.py
```

SciCode (Mathematics, Physics, and Material Science):

```bash
python3 scripts/download_scicode_data.py
python3 scripts/experiment_scicode.py
```

The numeric target file is distributed through the
[official SciCode download folder](https://drive.google.com/drive/folders/1W5GZW6_bdiDAiipuFMqdUhvUaHIj6-pR?usp=drive_link).

SciCode uses three complete main problems per field for search and up to ten
different main problems per field for held-out evaluation. Subproblems execute
sequentially inside each main problem, while fitness is the total subproblem
pass rate. Main Problem Resolve Rate is also aggregated and reported, but it does
not affect optimization fitness. SciCode executor sampling uses temperature 1.0.
The evaluator follows SciCode's direct Python subprocess evaluator; it does not
require Docker.

GPQA Transfer:

```bash
python3 scripts/experiment_gpqa_transfer.py
```

## Held-Out Evaluation

After an experiment finishes, evaluate the evolved workflow on held-out examples:

```bash
python3 scripts/eval_best_workflow.py --experiment mmlu_pro
python3 scripts/eval_best_workflow.py --experiment math
python3 scripts/eval_best_workflow.py --experiment fullstack
python3 scripts/eval_best_workflow.py --experiment scicode --num-eval-queries 10
python3 scripts/eval_gpqa_transfer.py --run-dir artifacts/gpqa_transfer/<timestamp>
```

This writes both a text summary and a detailed JSON file under
`artifacts/<experiment>/results/` (or `artifacts/gpqa_transfer/...`). The JSON file includes per-scenario,
per-round, per-example records with:

- held-out example ID
- workflow inputs used for that example
- benchmark label
- model prediction text
- numeric score for that example
- raw benchmark evaluation dictionary
- execution error, if the workflow failed on that example

## Visualization

Render an interactive search tree:

```bash
python3 scripts/visualize_run.py artifacts/mmlu_pro
```

The script writes `tree.html` inside the selected artifact directory.

## Output Artifacts

Each experiment writes to one artifact root:

```text
artifacts/mmlu_pro/
artifacts/math/
artifacts/fullstack/
artifacts/scicode/
artifacts/gpqa_transfer/
```

Typical contents:

```text
config.json
scenario_descriptions.json
seeder_output.json
token_usage.json
final_results.json
generations/
  g000.json
  g001.json
members/
  <member_id>/
    topology.json
    member.json
    <scenario_id>/
      selection.json
      final_score.json
      candidates/
        c0/
          workflow.py
          meta.json
```

Key files:

- `config.json`: saved run settings, models, seeds, scenarios, and search limits.
- `seeder_output.json`: the fixed single-node seed topology.
- `scenario_descriptions.json`: grounded scenario descriptions when enabled.
- `generations/g*.json`: ranked population snapshots.
- `members/<member_id>/topology.json`: topology DSL and rationale.
- `members/<member_id>/<scenario_id>/candidates/*/workflow.py`: compiled Python workflow code.
- `members/<member_id>/<scenario_id>/selection.json`: selected candidate.
- `members/<member_id>/<scenario_id>/final_score.json`: scenario score.
- `final_results.json`: final ranked population.
- `token_usage.json`: token accounting for generation, compilation, and execution.
- `results/heldout_eval_*.txt`: held-out evaluation summary.
- `results/heldout_eval_*.json`: held-out per-example predictions, labels, and scores.

## Programmatic Use

```python
from pathlib import Path

from ReMAS.benchmark.mmlu_pro_benchmark import MMLUPro
from ReMAS.core.llm import LLMConfig
from ReMAS.core.optimizer import RobustOptimizer

benchmark = MMLUPro()

optimizer = RobustOptimizer(
    topology_llm=LLMConfig(model="deepseek/deepseek-v4-flash", api_key="..."),
    compiler_llm=LLMConfig(model="deepseek/deepseek-v4-flash", api_key="..."),
    executor_lm_kwargs={
        "model": "deepseek/deepseek-v4-flash",
        "api_key": "...",
        "base_url": "https://openrouter.ai/api/v1",
        "temperature": 1.0,
        "cache": False,
    },
    benchmark=benchmark,
    scenarios=[],
    task_description="Answer academic multiple-choice questions.",
    output_dir=Path("artifacts/example"),
    population_size=5,
    generation_limit=10,
    compilations_per_scenario=2,
    seed=42,
)

result = await optimizer.run()
```

For normal paper experiments, prefer the scripts because they define the exact
benchmark scenario slices and defaults.

## Reproducibility Notes

- The main experiment seed is controlled with `--seed`.
- LLM structured-output calls can receive `--search-seed` when the provider supports it.
- Benchmark data is loaded under `~/.ReMAS/data/` by default.
- FullStackBench results depend on the configured sandbox endpoint.
