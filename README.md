# ReMAS

ReMAS searches for task-specific multi-agent LLM workflows. It evolves topology
DSL programs, compiles each topology into runnable DSPy code, evaluates the
compiled workflows on benchmark scenarios, and saves all run artifacts.

Prompt optimization support is present in the codebase, but it is disabled by
default and should be treated as off for the standard experiment scripts unless
`--enable-prompt-optimization` is explicitly used.

## Overview

The system has two main stages:

1. Start from a fixed minimal single-node topology (`node(N1, cot)`) and mutate
   candidate multi-agent topologies from it across generations.
2. Compile each topology into a concrete `Workflow` and evaluate it.

Candidate evaluation uses a baseline-derived staged race. The seed member's
full evaluation fixes, per scenario, a six-example screen containing four
baseline failures and two baseline successes; either group backfills missing
slots from the other. Candidates that are not clearly separated receive a
four-example confirmation batch (two failures and two successes, with the same
backfill rule), producing a 6 -> 10 -> full evaluation schedule. Member scores
are always full-fidelity. Screening is skipped automatically when a scenario
has fewer than twice the screening subset size (e.g. SciCode).

The main entrypoint is `RobustOptimizer`, which wires together topology search,
compilation, evaluation, population selection, and artifact persistence.

## Architecture

```text
RobustOptimizer
├── SEED_TOPOLOGY           fixed single-node baseline seed (seeder bypassed)
├── TopologyMutator         topology mutation across generations
├── CompilationSelector     per-scenario compile/evaluate/select loop
│   ├── TopologyCompiler    topology DSL -> DSPy Workflow code
│   └── WorkflowRunner      executes compiled DSPy modules
├── PromptOptimizer         optional, disabled by default
├── Population              member tracking and selection
└── Benchmark               data loading, labels, and scoring
```

## Repository Layout

```text
ReMAS/
├── benchmark/              benchmark loaders and filtered benchmark slices
├── compile/                scenario grounding, topology compilation, selection
├── core/                   optimizer, LLM client, persistence, population
├── evaluate/               workflow execution, scoring, optional prompt optimizer
├── experiments/            shared CLI/config/reporting helpers for scripts
├── prompts/                DSL, compiler, seeder, mutator, and DSPy prompt text
└── search/                 topology seeding and mutation

scripts/
├── experiment_mmlu_pro.py  MMLU-Pro evolutionary search
├── experiment_math.py      MATH evolutionary search
├── experiment_fullstack.py FullStackBench evolutionary search
├── experiment_mind2web.py  Mind2Web causal train-split proxy
├── experiment_scicode.py   SciCode trajectory search
├── eval_best_workflow.py   held-out evaluation for the best saved member
├── visualize_run.py        interactive search-tree visualization
└── debug_describer.py      scenario-describer debugging utility
```

## Setup

Install the package from the repository root:

```bash
python3 -m pip install -e .
```

Set the LLM API key before running experiments:

```bash
export OPENROUTER_API_KEY=your_key_here
```

For local OpenAI-compatible servers, use:

```bash
export OPENROUTER_API_KEY=local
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
mkdir -p ~/.ReMAS/data/scicode
# Download the official numeric test data and save it as:
# ~/.ReMAS/data/scicode/test_data.h5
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

Mind2Web ranked/pruned train-split proxy (Travel, Shopping, and Entertainment):

```bash
python3 scripts/experiment_mind2web.py \
  --final-eval-examples 20 \
  --top-k 20
```

Download and prepare the complete official train split and saved candidate ranks
before starting the experiment:

```bash
python3 scripts/download_mind2web_data.py
```

The source train shards are approximately 5.93 GB and contain 1,009 tasks; the
official `scores_all_data.pkl` ranking file adds 245 MB. Hugging Face cache
preparation requires additional disk space. The downloader is pinned to the
official dataset revision, verifies the ranking file and task count, and does not
download the official test archive or any model weights. The experiment reuses
the prepared cache directly.

One sampled Mind2Web example is one complete task. Its actions execute in
separate teacher-forced workflow calls with gold preceding actions. Independent
actions and tasks run concurrently under the shared `--api-concurrency` limit,
while results are regrouped before calculating task-macro Step Success Rate.
Held-out evaluation defaults to 100 different public-train tasks per domain.
Candidate selection always uses the official saved DeBERTa ranks, and page context
always uses the official candidate-neighborhood DOM pruning and compact tree
representation. Gold candidates are not injected, so ranker misses score zero.
This remains a public-train proxy and is not directly comparable to the official
test-set/tournament numbers. Token averages and the soft token-budget penalty are
normalized per action, while fitness remains equally weighted per task.

Useful shared options:

```bash
--population-size
--generation-limit
--mutations-per-generation
--compilations-per-scenario
--max-topology-nodes
--final-eval-examples
--screening-examples
--api-concurrency
--seed
--search-seed
--enable-scenario-grounding / --no-enable-scenario-grounding
--enable-prompt-optimization / --no-enable-prompt-optimization
```

`--population-size` controls how many evaluated members are retained. Every run
starts from the fixed single-node seed topology `node(N1, cot)`.

Prompt optimization defaults to off:

```bash
--no-enable-prompt-optimization
```

## Held-Out Evaluation

After an experiment finishes, evaluate the best evolved workflow on held-out
examples:

```bash
python3 scripts/eval_best_workflow.py --experiment mmlu_pro
python3 scripts/eval_best_workflow.py --experiment math
python3 scripts/eval_best_workflow.py --experiment fullstack
python3 scripts/eval_best_workflow.py --experiment mind2web --num-eval-queries 100
python3 scripts/eval_best_workflow.py --experiment scicode --num-eval-queries 10
```

This writes both a text summary and a detailed JSON file under
`artifacts/<experiment>/results/`. The JSON file includes per-scenario,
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
artifacts/mind2web/
artifacts/scicode/
```

Typical contents:

```text
config.json
scenario_descriptions.json
seeder_output.json
token_usage.json
final_results.json
screen_subsets/
  <scenario_id>.json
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
- `screen_subsets/<scenario_id>.json`: the baseline-derived screening subset per scenario.
- `generations/g*.json`: ranked population snapshots.
- `members/<member_id>/topology.json`: topology DSL and rationale.
- `members/<member_id>/<scenario_id>/candidates/*/workflow.py`: compiled DSPy workflow code.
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
    enable_prompt_optimization=False,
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
- Prompt optimization is disabled by default in the standard experiment scripts.
