# ReMAS New-Machine Setup

This is the minimal setup needed to run the ReMAS experiments on a clean
machine. Commands below use Windows PowerShell from the ReMAS repository root.

## 1. Install the base tools

Install:

- Git
- Python 3.10 or newer
- Docker Desktop only if you want to run FullStackBench

Create an isolated Python environment and install ReMAS:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install gdown
```

`gdown` is needed only by the SciCode H5 downloader. Plotly is optional:

```powershell
python -m pip install plotly
```

## 2. Configure the LLM key

Create a `.env` file in the ReMAS root:

```text
OPENROUTER_API_KEY=your_openrouter_key
```

The experiment scripts load this file automatically. The default OpenRouter
model is `deepseek/deepseek-v4-flash`.

## 3. Prepare each benchmark

| Experiment | Required preparation | Default data location |
|---|---|---|
| MMLU-Pro | Nothing manual; downloads from Hugging Face on first run | `~/.ReMAS/data/mmlu_pro` |
| MATH | Nothing manual; downloads and extracts MATH on first run | `~/.ReMAS/data/math` |
| Mind2Web / Web2Mind | Run the dedicated downloader | `~/.ReMAS/data/mind2web` |
| SciCode | Install official `scicode`, then download `test_data.h5` | `~/.ReMAS/data/scicode` |
| FullStackBench | Start SandboxFusion; dataset downloads automatically | `~/.ReMAS/data/fullstack_en` |

### Mind2Web / Web2Mind

Prepare the complete public training split and official saved candidate ranks:

```powershell
python scripts\download_mind2web_data.py
```

This downloads:

- Approximately 5.93 GB of official training shards
- `scores_all_data.pkl`, approximately 245 MB
- 1,009 public training tasks in total

Allow at least 15 GB of free disk space because Hugging Face preparation can
temporarily keep downloaded and processed copies. It does not download model
weights or the private/official test archive.

Source: [official Mind2Web Hugging Face dataset](https://huggingface.co/datasets/osunlp/Mind2Web).

Run:

```powershell
python scripts\experiment_mind2web.py
```

### SciCode

SciCode requires two components that are not included in the base ReMAS install.

First, install the official package. It provides helpers such as
`scicode.compare`, which are imported by some official tests:

```powershell
git clone https://github.com/scicode-bench/SciCode.git "$HOME\scicode-official"
python -m pip install -e "$HOME\scicode-official"
python -c "from scicode.compare.cmp import cmp_tuple_or_list; print('scicode package OK')"
```

Then download and validate the approximately 1 GB numeric target file:

```powershell
python scripts\download_scicode_data.py
```

The full experiment downloads the SciCode validation and test problem
definitions automatically from Hugging Face. The expected H5 path is:

```text
C:\Users\YOUR_NAME\.ReMAS\data\scicode\test_data.h5
```

Source: [official SciCode repository and setup](https://github.com/scicode-bench/SciCode#instructions-to-evaluate-a-new-model-using-inspect_ai-recommended).

Run:

```powershell
python scripts\experiment_scicode.py
```

Optional smoke checks use loose `problems_dev.jsonl` and
`problems_test.jsonl` files in the SciCode data directory. Those loose files are
not required by the full experiment, which uses the pinned Hugging Face dataset.

### MMLU-Pro

The public `TIGER-Lab/MMLU-Pro` dataset downloads automatically on first use.

```powershell
python scripts\experiment_mmlu_pro.py
```

Source: [MMLU-Pro Hugging Face dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).

### MATH

The MATH archive downloads and extracts automatically on first use.

```powershell
python scripts\experiment_math.py
```

Source: [MATH archive used by ReMAS](https://www.modelscope.cn/datasets/opencompass/competition_math).

### FullStackBench

Install and start Docker Desktop, then start the official SandboxFusion image:

```powershell
docker run -d --rm --name sandbox-fusion -p 8080:8080 volcengine/sandbox-fusion:server-20241204
```

Configure ReMAS to use it:

```powershell
$env:SANDBOX_FUSION_ENDPOINT="http://localhost:8080"
python scripts\experiment_fullstack.py
```

The `ByteDance/FullStackBench` dataset downloads automatically. Generated code
is evaluated by the running sandbox service.

Sources: [official FullStackBench dataset](https://huggingface.co/datasets/ByteDance/FullStackBench) and [official SandboxFusion repository](https://github.com/bytedance/SandboxFusion).

## 4. Evaluate the saved best workflows

After the corresponding search experiment finishes:

```powershell
python scripts\eval_best_workflow.py --experiment mmlu_pro
python scripts\eval_best_workflow.py --experiment math
python scripts\eval_best_workflow.py --experiment fullstack
python scripts\eval_best_workflow.py --experiment mind2web --num-eval-queries 100
python scripts\eval_best_workflow.py --experiment scicode --num-eval-queries 10
```

Artifacts are written under `artifacts/<experiment>/`.

## 5. Quick readiness checklist

Before an expensive run, verify:

- The virtual environment is active.
- `OPENROUTER_API_KEY` is available from `.env`.
- Mind2Web reports 1,009 tasks and verifies `scores_all_data.pkl`.
- SciCode reports 338 HDF5 root groups and the `scicode.compare` import works.
- Docker and SandboxFusion are running before FullStackBench.
- There is enough disk space for the selected benchmark and its cache.
