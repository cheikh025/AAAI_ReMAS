from ReMAS.benchmark.scicode_benchmark import SciCodeBenchmark
from ReMAS.evaluate.runner import WorkflowRunner


def test_scicode_reports_main_rate_without_changing_subproblem_fitness() -> None:
    records = [
        {
            "score": 1.0,
            "score_weight": 2,
            "token_weight": 2,
            "evaluation": {"main_problem_passed": True},
            "error": None,
        },
        {
            "score": 1 / 3,
            "score_weight": 3,
            "token_weight": 3,
            "evaluation": {"main_problem_passed": False},
            "error": None,
        },
    ]
    benchmark = object.__new__(SciCodeBenchmark)

    result = WorkflowRunner.result_from_records(
        records=records,
        tokens={"prompt_tokens": 0, "completion_tokens": 0, "total": 0},
        scenario_id="physics",
        n=2,
        benchmark=benchmark,
    )

    assert result.accuracy == 3 / 5
    assert result.metrics == {
        "subproblem_pass_rate": 3 / 5,
        "passed_subproblems": 3.0,
        "total_subproblems": 5,
        "main_problem_resolve_rate": 1 / 2,
        "passed_main_problems": 1,
        "total_main_problems": 2,
    }


def test_scicode_main_rate_counts_failed_records_in_denominator() -> None:
    records = [
        {
            "score": 0.0,
            "score_weight": 4,
            "evaluation": {},
            "error": "generation failed",
        }
    ]
    benchmark = object.__new__(SciCodeBenchmark)

    metrics = benchmark.aggregate_evaluation_records(records)

    assert metrics["main_problem_resolve_rate"] == 0.0
    assert metrics["passed_main_problems"] == 0
    assert metrics["total_main_problems"] == 1
    assert metrics["total_subproblems"] == 4
