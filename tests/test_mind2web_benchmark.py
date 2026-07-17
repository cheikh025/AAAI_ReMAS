from __future__ import annotations

import asyncio
import json
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

from ReMAS.benchmark.mind2web_benchmark import Mind2Web
from ReMAS.benchmark.mind2web_dom import format_pruned_html
from ReMAS.core.llm import LLMConfig
from ReMAS.evaluate.runner import WorkflowRunner


class RepeatedActionRanks(dict):
    def __init__(self, ranks: dict[str, int]):
        self.ranks = dict(ranks)

    def __getitem__(self, sample_id: str) -> dict[str, int]:
        return self.ranks


def _benchmark(top_k: int = 5, ranks: dict[str, int] | None = None) -> Mind2Web:
    benchmark = Mind2Web.__new__(Mind2Web)
    benchmark.top_k = top_k
    benchmark._candidate_ranks = RepeatedActionRanks(ranks or {})
    return benchmark


def _candidate(node_id: str, text: str) -> dict:
    return {
        "backend_node_id": node_id,
        "tag": "button",
        "attributes": json.dumps({"aria_label": text}),
    }


def _page(*nodes: tuple[str, str], marker_id: str | None = None) -> str:
    elements = []
    for index, (node_id, text) in enumerate(nodes):
        marker = (
            ' data_pw_testid_buckeye_candidate="1"'
            if node_id == marker_id
            else ""
        )
        elements.append(
            f'<button backend_node_id="{node_id}" aria_label="{text}"{marker}>'
            f'<text backend_node_id="text-{index}">{text}</text>'
            "</button>"
        )
    return (
        '<html backend_node_id="root"><body backend_node_id="body">'
        '<main backend_node_id="main">'
        + "".join(elements)
        + "</main></body></html>"
    )


def _action(
    uid: str,
    positives: list[dict],
    *,
    operation: str = "CLICK",
    value: str = "",
    negatives: list[dict] | None = None,
    cleaned_html: str | None = None,
) -> dict:
    negatives = negatives or []
    all_candidates = positives + negatives
    return {
        "action_uid": uid,
        "pos_candidates": positives,
        "neg_candidates": negatives,
        "cleaned_html": cleaned_html
        or _page(*[(_node["backend_node_id"], json.loads(_node["attributes"])["aria_label"])
                   for _node in all_candidates]),
        "operation": {"op": operation, "value": value},
    }


def _row(actions: list[dict], action_reprs: list[str]) -> dict:
    return {
        "annotation_id": "task-1",
        "confirmed_task": "Complete the web task",
        "domain": "Travel",
        "subdomain": "Airlines",
        "website": "example",
        "actions": actions,
        "action_reprs": action_reprs,
    }


def test_benchmark_loads_official_pickle_structure_directly() -> None:
    action = _action("a1", [_candidate("p1", "Target")])
    row = _row([action], ["[button] Target -> CLICK"])
    sample_id = "task-1_a1"
    with tempfile.TemporaryDirectory() as directory:
        score_file = Path(directory) / "scores_all_data.pkl"
        with score_file.open("wb") as stream:
            pickle.dump(
                {
                    "scores": {sample_id: {"p1": 0.9}},
                    "ranks": {sample_id: {"p1": 0}},
                },
                stream,
            )
        fake_datasets = types.SimpleNamespace(load_dataset=lambda *args, **kwargs: [row])
        Mind2Web._prepared_cache.clear()
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
            benchmark = Mind2Web(path=directory, top_k=1)

        example = benchmark.get_data_by_mode("test")[0]
        assert example["gold_actions"][0]["acceptable_letters"] == ["A"]
        assert benchmark._candidate_ranks is None
        Mind2Web._prepared_cache.clear()


def test_prediction_parser_accepts_explicit_answer_formats() -> None:
    benchmark = _benchmark()
    for value in ("B", "B)", "Answer: B", "Element: B", "option B", "choice B"):
        assert benchmark._extract_letter(value, {"B"}) == "B"
    assert benchmark._extract_letter("Answer: C", {"B"}) == ""
    assert benchmark._extract_letter("because this is better", {"B"}) == ""


def test_official_rank_cutoff_does_not_inject_missed_gold() -> None:
    positive = _candidate("p1", "Target")
    negatives = [_candidate("n1", "First"), _candidate("n2", "Second")]
    benchmark = _benchmark(top_k=2, ranks={"n1": 0, "n2": 1, "p1": 2})
    step, gold = benchmark._build_step(
        _action("a1", [positive], negatives=negatives), 0, [], "task-1"
    )

    assert set(step["letter_to_node_id"].values()) == {"n1", "n2"}
    assert "p1" not in step["letter_to_node_id"].values()
    assert gold["acceptable_letters"] == []
    assert benchmark._evaluate_action({}, gold)["candidate_recall"] == 0.0


def test_ranked_candidates_are_shuffled_deterministically_and_all_positives_count() -> None:
    positives = [_candidate("p1", "First target"), _candidate("p2", "Second target")]
    negative = _candidate("n1", "Other")
    benchmark = _benchmark(top_k=3, ranks={"p1": 0, "n1": 1, "p2": 2})
    action = _action("a1", positives, negatives=[negative])

    first_step, first_gold = benchmark._build_step(action, 0, [], "task-1")
    second_step, second_gold = benchmark._build_step(action, 0, [], "task-1")

    assert first_step["letter_to_node_id"] == second_step["letter_to_node_id"]
    assert first_gold["acceptable_letters"] == second_gold["acceptable_letters"]
    assert len(first_gold["acceptable_letters"]) == 2
    for letter in first_gold["acceptable_letters"]:
        result = benchmark._evaluate_action(
            {"element": letter, "operation": "CLICK", "value": ""}, first_gold
        )
        assert result["element_correct"] is True


def test_official_pruning_keeps_local_siblings_and_removes_far_nodes() -> None:
    page = _page(
        ("far-left", "Far Left"),
        ("left-3", "Left Three"),
        ("left-2", "Left Two"),
        ("left-1", "Left One"),
        ("target", "Target"),
        ("right-1", "Right One"),
        ("right-2", "Right Two"),
        ("right-3", "Right Three"),
        ("far-right", "Far Right"),
    )
    context, candidates = format_pruned_html(page, ["target"])

    assert "target" in context
    assert "left three" in context
    assert "right three" in context
    assert "far left" not in context
    assert "far right" not in context
    assert "target" in candidates


def test_pruned_representation_removes_annotation_only_marker() -> None:
    context, candidates = format_pruned_html(
        _page(("p1", "Go"), marker_id="p1"), ["p1"]
    )
    assert "go" in context
    assert "buckeye" not in context
    assert "buckeye" not in candidates["p1"]


def test_official_action_f1_rejects_extra_click_value_and_candidate_miss() -> None:
    benchmark = _benchmark()
    gold = {
        "step": 0,
        "candidate_letters": ["A"],
        "acceptable_letters": ["A"],
        "acceptable_node_ids": ["p1"],
        "op": "CLICK",
        "value": "",
    }
    extra_value = benchmark._evaluate_action(
        {"element": "A", "operation": "CLICK", "value": "garbage"}, gold
    )
    assert extra_value["element_correct"] is True
    assert extra_value["action_f1"] < 1.0
    assert extra_value["step_success"] is False

    missed = benchmark._evaluate_action(
        {"element": "A", "operation": "CLICK", "value": ""},
        {**gold, "acceptable_letters": []},
    )
    assert missed["candidate_recall"] == 0.0
    assert missed["action_f1"] == 0.0


def test_record_aggregation_is_task_macro_not_step_micro() -> None:
    benchmark = _benchmark()
    success = {
        "element_correct": True,
        "action_f1": 1.0,
        "step_success": True,
        "candidate_recall": 1.0,
    }
    failure = {**success, "element_correct": False, "action_f1": 0.0, "step_success": False}
    short_success = benchmark._aggregate_task([success])
    long_failure = benchmark._aggregate_task([failure for _ in range(9)])
    metrics = benchmark.aggregate_evaluation_records(
        [{"evaluation": short_success}, {"evaluation": long_failure}]
    )
    assert abs(metrics["macro_step_success_rate"] - 0.5) < 1e-12
    assert metrics["n_tasks"] == 2
    assert metrics["n_steps"] == 10


def test_parallel_execution_forwards_gold_history_and_preserves_step_order() -> None:
    ranks = {"p1": 0, "p2": 0, "p3": 0}
    benchmark = _benchmark(top_k=1, ranks=ranks)
    representations = [
        "[button] First -> CLICK",
        "[input] Second -> TYPE: private value",
        "[button] Third -> CLICK",
    ]
    example = benchmark._build_example(
        _row(
            [
                _action("a1", [_candidate("p1", "First")]),
                _action("a2", [_candidate("p2", "Second")], operation="TYPE", value="private value"),
                _action("a3", [_candidate("p3", "Third")]),
            ],
            representations,
        )
    )

    class RecordingWorkflow:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.active = 0
            self.max_active = 0

        async def forward(self, **kwargs):
            self.calls.append(kwargs)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(0)
                is_type_step = kwargs["previous_actions"] == representations[0]
                return {
                    "action": {
                        "element": "A",
                        "operation": "TYPE" if is_type_step else "CLICK",
                        "value": "private value" if is_type_step else "",
                    }
                }
            finally:
                self.active -= 1

    workflow = RecordingWorkflow()
    result = asyncio.run(benchmark.run_workflow_example(workflow, example, "action"))

    assert len(workflow.calls) == 3
    assert workflow.max_active == 3
    assert all(call["page_context"] for call in workflow.calls)
    calls_by_history = {call["previous_actions"]: call for call in workflow.calls}
    assert set(calls_by_history) == {
        "None",
        representations[0],
        "\n".join(representations[:2]),
    }
    assert "private value" not in json.dumps(calls_by_history["None"])
    predictions = json.loads(result["prediction"])
    assert [prediction["step"] for prediction in predictions] == [0, 1, 2]
    assert result["score"] == 1.0
    assert result["token_weight"] == 3


def test_candidate_miss_skips_workflow_call() -> None:
    benchmark = _benchmark(top_k=1, ranks={"n1": 0, "p1": 1})
    example = benchmark._build_example(
        _row(
            [_action("a1", [_candidate("p1", "Target")], negatives=[_candidate("n1", "Other")])],
            ["[button] Target -> CLICK"],
        )
    )

    class NeverCalledWorkflow:
        async def forward(self, **kwargs):
            raise AssertionError("candidate misses must not invoke the workflow")

    result = asyncio.run(
        benchmark.run_workflow_example(NeverCalledWorkflow(), example, "action")
    )
    assert result["score"] == 0.0
    assert result["evaluation"]["candidate_recall"] == 0.0


def test_runner_uses_tasks_for_score_and_actions_for_tokens() -> None:
    benchmark = _benchmark(top_k=1, ranks={"p1": 0, "p2": 0})
    example = benchmark._build_example(
        _row(
            [
                _action("a1", [_candidate("p1", "First")]),
                _action("a2", [_candidate("p2", "Second")]),
            ],
            ["[button] First -> CLICK", "[button] Second -> CLICK"],
        )
    )
    workflow_code = """
class Workflow:
    def __init__(self, lm):
        self.lm = lm
        self.calls = 0

    async def forward(self, task, previous_actions, page_context, candidates):
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError("workflow instance was reused across actions")
        return {"action": {"element": "A", "operation": "CLICK", "value": ""}}
"""
    config = LLMConfig(model="test-model", api_key="test-key", base_url="http://localhost")
    result = asyncio.run(
        WorkflowRunner(config).evaluate(workflow_code, [example], benchmark, "travel")
    )

    assert result.accuracy == 1.0
    assert result.n_scored_units == 1
    assert result.n_token_units == 2
    assert result.metrics["macro_step_success_rate"] == 1.0


def test_runner_applies_shared_semaphore_to_actual_llm_calls() -> None:
    async def exercise_limit() -> tuple[object, object, int]:
        semaphore = asyncio.Semaphore(2)
        config = LLMConfig(
            model="test-model",
            api_key="test-key",
            base_url="http://localhost",
        )
        client = WorkflowRunner(config, api_sem=semaphore)._new_client()
        active = 0
        max_active = 0

        async def one_call() -> None:
            nonlocal active, max_active
            async with client._gate():
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0)
                active -= 1

        await asyncio.gather(*[one_call() for _ in range(5)])
        return client._api_sem, semaphore, max_active

    client_semaphore, expected_semaphore, max_active = asyncio.run(exercise_limit())

    assert client_semaphore is expected_semaphore
    assert max_active == 2


def test_missing_official_candidate_rank_fails_fast() -> None:
    benchmark = _benchmark(top_k=2, ranks={"p1": 0})
    with unittest.TestCase().assertRaises(KeyError):
        benchmark._build_step(
            _action(
                "a1",
                [_candidate("p1", "Target")],
                negatives=[_candidate("n1", "Other")],
            ),
            0,
            [],
            "task-1",
        )


class Mind2WebBenchmarkTests(unittest.TestCase):
    test_benchmark_loads_official_pickle_structure_directly = staticmethod(
        test_benchmark_loads_official_pickle_structure_directly
    )
    test_prediction_parser_accepts_explicit_answer_formats = staticmethod(
        test_prediction_parser_accepts_explicit_answer_formats
    )
    test_official_rank_cutoff_does_not_inject_missed_gold = staticmethod(
        test_official_rank_cutoff_does_not_inject_missed_gold
    )
    test_ranked_candidates_are_shuffled_deterministically_and_all_positives_count = staticmethod(
        test_ranked_candidates_are_shuffled_deterministically_and_all_positives_count
    )
    test_official_pruning_keeps_local_siblings_and_removes_far_nodes = staticmethod(
        test_official_pruning_keeps_local_siblings_and_removes_far_nodes
    )
    test_pruned_representation_removes_annotation_only_marker = staticmethod(
        test_pruned_representation_removes_annotation_only_marker
    )
    test_official_action_f1_rejects_extra_click_value_and_candidate_miss = staticmethod(
        test_official_action_f1_rejects_extra_click_value_and_candidate_miss
    )
    test_record_aggregation_is_task_macro_not_step_micro = staticmethod(
        test_record_aggregation_is_task_macro_not_step_micro
    )
    test_parallel_execution_forwards_gold_history_and_preserves_step_order = staticmethod(
        test_parallel_execution_forwards_gold_history_and_preserves_step_order
    )
    test_candidate_miss_skips_workflow_call = staticmethod(
        test_candidate_miss_skips_workflow_call
    )
    test_runner_uses_tasks_for_score_and_actions_for_tokens = staticmethod(
        test_runner_uses_tasks_for_score_and_actions_for_tokens
    )
    test_runner_applies_shared_semaphore_to_actual_llm_calls = staticmethod(
        test_runner_applies_shared_semaphore_to_actual_llm_calls
    )
    test_missing_official_candidate_rank_fails_fast = staticmethod(
        test_missing_official_candidate_rank_fails_fast
    )


if __name__ == "__main__":
    unittest.main()
