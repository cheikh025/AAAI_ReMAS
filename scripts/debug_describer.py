#!/usr/bin/env python3
"""Debug: run ScenarioDescriber for 3 MMLU-Pro, 3 MATH, and 3 code scenarios and print output."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ReMAS.benchmark.category_mmlu_pro_benchmark import CategoryMMLUProBenchmark
from ReMAS.benchmark.mmlu_pro_benchmark import MMLUPro
from ReMAS.benchmark.subject_math_benchmark import SubjectMATHBenchmark
from ReMAS.benchmark.math_benchmark import MATH
from ReMAS.benchmark.subject_fullstack_benchmark import SubjectFullStackBench
from ReMAS.benchmark.fullstack_benchmark import FullStackBench
from ReMAS.compile.scenario_describer import ScenarioDescriber
from ReMAS.core.llm import LLMConfig

# ── Config ────────────────────────────────────────────────────────────────────

API_KEY  = os.getenv("OPENROUTER_API_KEY", "local")
MODEL    = os.getenv("DESCRIBER_MODEL", "deepseek/deepseek-v4-flash")
BASE_URL = os.getenv("DESCRIBER_BASE_URL", "https://openrouter.ai/api/v1")

# ── Scenarios ─────────────────────────────────────────────────────────────────

def mmlu_pro_scenarios() -> list[dict]:
    benchmark = MMLUPro()
    input_fields  = ", ".join(benchmark.get_input_keys() or [])
    output_fields = ", ".join(benchmark.get_output_keys() or [])
    return [
        {
            "id": "mmlu_physics",
            "description": (
                "Multiple-choice questions from the MMLU-Pro physics category, involving "
                "physical principles and problem-solving in areas such as mechanics, energy, "
                "forces, waves, electricity, thermodynamics, and related concepts. "
                "The answer is selected from options A to J."
            ),
            "input_fields": input_fields,
            "output_fields": output_fields,
            "benchmark": CategoryMMLUProBenchmark(category="physics"),
        },
        {
            "id": "mmlu_economics",
            "description": (
                "Multiple-choice questions from the MMLU-Pro economics category, involving "
                "economic principles and reasoning about markets, incentives, tradeoffs, "
                "microeconomics, macroeconomics, and related concepts. "
                "The answer is selected from options A to J."
            ),
            "input_fields": input_fields,
            "output_fields": output_fields,
            "benchmark": CategoryMMLUProBenchmark(category="economics"),
        },
        {
            "id": "mmlu_philosophy",
            "description": (
                "Multiple-choice questions from the MMLU-Pro philosophy category, involving "
                "philosophical concepts, arguments, ethics, logic, knowledge, reality, and "
                "related ideas. The answer is selected from options A to J."
            ),
            "input_fields": input_fields,
            "output_fields": output_fields,
            "benchmark": CategoryMMLUProBenchmark(category="philosophy"),
        },
    ]


def math_scenarios() -> list[dict]:
    subjects = [
        (
            "Number Theory",
            "Solve competition-level number theory problems step by step and state the final answer inside \\boxed{}.",
        ),
        (
            "Precalculus",
            "Solve competition-level precalculus problems step by step and state the final answer inside \\boxed{}.",
        ),
        (
            "Counting & Probability",
            "Solve competition-level counting and probability problems step by step and state the final answer inside \\boxed{}.",
        ),
    ]
    return [
        {
            "id": subject.lower().replace(" ", "_").replace("&", "and"),
            "description": description,
            "input_fields": "problem",
            "output_fields": "solution",
            "benchmark": SubjectMATHBenchmark(subject=subject, level="Level 5"),
        }
        for subject, description in subjects
    ]


def code_scenarios() -> list[dict]:
    categories = [
        (
            "Advanced Programming",
            "Advanced programming involves developing complex software solutions and focuses "
            "on creating efficient, scalable, and robust applications while implementing "
            "sophisticated algorithms, data structures, and design patterns.",
        ),
        (
            "Scientific Computing",
            "Scientific computing solves complex scientific and engineering problems, which "
            "encompasses the tasks of numerical analysis, and high-performance computing to "
            "simulate, model, and analyze phenomena across various scientific disciplines.",
        ),
        (
            "Data Analysis",
            "Data analysis is the cleaning, processing, and analysis of collected data to "
            "discover meaningful patterns and relationships to make data-driven decisions.",
        ),
    ]
    sandbox_endpoint = os.getenv("SANDBOX_FUSION_ENDPOINT", "http://localhost:8080")
    return [
        {
            "id": category.lower().replace(" ", "_").replace("&", "and"),
            "description": description,
            "input_fields": "content",
            "output_fields": "code",
            "benchmark": SubjectFullStackBench(
                category=category,
                sandbox_endpoint=sandbox_endpoint,
                compile_timeout=120,
                run_timeout=120,
                n_hard=10,
                n_medium=10,
                build_seed=42,
            ),
        }
        for category, description in categories
    ]


# ── Runner ────────────────────────────────────────────────────────────────────

async def run_scenario(describer: ScenarioDescriber, scenario: dict) -> tuple[str, str, str]:
    """Returns (scenario_id, base_description, full_output)."""
    try:
        result = await describer.describe(
            benchmark=scenario["benchmark"],
            base_description=scenario["description"],
            scenario_id=scenario["id"],
            input_fields=scenario["input_fields"],
            output_fields=scenario["output_fields"],
            n_examples=5,
        )
        return scenario["id"], scenario["description"], result
    except Exception as exc:
        return scenario["id"], scenario["description"], f"[ERROR] {exc}"


async def main() -> None:
    config = LLMConfig(
        model=MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.8,
        provider={"order": ["alibaba", "deepseek"], "allow_fallbacks": True},
        reasoning={"effort": "medium"},
        ssl_verify=(API_KEY != "local"),
    )
    describer = ScenarioDescriber(config)

    out_dir = ROOT / "artifacts" / "describer_debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"descriptions_{timestamp}.jsonl"

    print(f"Model  : {MODEL}")
    print(f"API    : {BASE_URL}")
    print(f"Output : {out_path}")
    print()

    groups = [
        ("MMLU-Pro", mmlu_pro_scenarios()),
        ("MATH",     math_scenarios()),
        ("Code",     code_scenarios()),
    ]

    records: list[dict] = []

    for group_name, scenarios in groups:
        print(f"\n{'#'*70}")
        print(f"# {group_name}")
        print(f"{'#'*70}")

        results = await asyncio.gather(
            *[run_scenario(describer, s) for s in scenarios]
        )

        for scenario_id, base, output in results:
            print(f"\n{'─'*60}")
            print(f"Scenario : {scenario_id}")
            print(f"{'─'*60}")
            print(f"[BASE]\n{base}\n")
            print(f"[OUTPUT]\n{output}")

            records.append({
                "group": group_name,
                "scenario_id": scenario_id,
                "model": MODEL,
                "base_description": base,
                "generated_description": output,
            })

    with out_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n\nSaved {len(records)} records → {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
