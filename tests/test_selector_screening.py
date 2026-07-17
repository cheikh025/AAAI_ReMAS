"""Tests for the baseline-derived staged race in CompilationSelector.

All LLM and benchmark machinery is stubbed: the fake compiler returns scripted
workflow codes and the fake runner scores each (code, example_id) pair from a
lookup table, so the tests exercise exactly the screen/promote control flow.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from ReMAS.compile.compiler import CompilerOutput
from ReMAS.compile.selector import CompilationSelector
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import WorkflowRunner, sample_failure_traces
from ReMAS.evaluate.utils import reconstruct_execution_tokens

TOKENS_PER_EXAMPLE = (10, 5)  # prompt, completion


def make_record(example_id, score, weight=1, error=None):
    return {
        "example_id": example_id,
        "inputs": {"question": f"q{example_id}"},
        "label": "label",
        "output_key": "answer",
        "prediction": None if error else "prediction",
        "extracted_prediction": None,
        "extracted_label": None,
        "score": score,
        "score_weight": weight,
        "token_weight": weight,
        "evaluation": {},
        "error": error,
        "trace": [],
    }


class FakeCompiler:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    async def compile(self, topology, scenario, **kwargs):
        self.calls.append(kwargs)
        code = self.codes[len(self.calls) - 1]
        return CompilerOutput(
            node_roles="roles",
            compilation_rationale="rationale",
            workflow_code=code,
        )

    def total_tokens(self):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total": 0}


class FakeRunner:
    """Scores each dataset example from scores_by_code[code][example_id]."""

    def __init__(self, scores_by_code, weights=None):
        self.scores_by_code = scores_by_code
        self.weights = weights or {}
        self.calls = []  # (code, tuple of example ids)

    async def validate_workflow_code(self, code, example, benchmark, scenario_id=""):
        return None

    async def evaluate_records(self, code, dataset, benchmark, scenario_id=""):
        ids = [example["id"] for example in dataset]
        self.calls.append((code, tuple(ids)))
        records = [
            make_record(i, self.scores_by_code[code][i], self.weights.get(i, 1))
            for i in ids
        ]
        n = len(dataset)
        prompt, completion = TOKENS_PER_EXAMPLE
        tokens = {
            "prompt_tokens": prompt * n,
            "completion_tokens": completion * n,
            "total": (prompt + completion) * n,
        }
        result = WorkflowRunner.result_from_records(
            records, tokens, scenario_id, n, benchmark
        )
        return result, records, tokens

    async def evaluate(self, code, dataset, benchmark, scenario_id=""):
        result, _, _ = await self.evaluate_records(code, dataset, benchmark, scenario_id)
        return result

    async def evaluate_with_traces(
        self, code, dataset, benchmark, scenario_id="", max_traces=3
    ):
        result, records, _ = await self.evaluate_records(
            code, dataset, benchmark, scenario_id
        )
        return result, sample_failure_traces(records, scenario_id, max_traces)


TOPOLOGY = Topology(topology="node(N1, cot)", structural_rationale="baseline")


def make_selector(tmp_path, runner, codes, compilations=2, screen_size=6):
    return CompilationSelector(
        compiler=FakeCompiler(codes),
        runner=runner,
        benchmark=object(),
        compilations_per_scenario=compilations,
        screen_size=screen_size,
        screen_subset_dir=tmp_path / "screen_subsets",
    )


def run_select(selector, tmp_path, eval_data, sid="s1", member="m"):
    scenario = {"id": sid, "description": "test scenario"}
    return asyncio.run(
        selector.select(TOPOLOGY, scenario, tmp_path / "members" / member, eval_data)
    )


def eval_data_of(n=20):
    return [{"id": i, "question": f"q{i}"} for i in range(n)]


def const_scores(value, n=20):
    return {i: value for i in range(n)}


# Baseline "A": fails examples 0-9 and solves 10-19. The first stage takes
# four failures plus two successes; the confirmation stage adds two of each.
BASELINE_SCORES = {i: (0.0 if i < 10 else 1.0) for i in range(20)}
SPLIT = (0, 1, 2, 3, 10, 11)
CONFIRM = (4, 5, 12, 13)
REST_AFTER_SCREEN = tuple(i for i in range(20) if i not in SPLIT)
REST_AFTER_CONFIRM = tuple(i for i in range(20) if i not in SPLIT + CONFIRM)


def test_baseline_full_eval_derives_split_and_promotes_winner(tmp_path):
    scores_b = {i: (0.0 if i in (3, 4) else 1.0) for i in range(20)}
    runner = FakeRunner({"A": BASELINE_SCORES, "B": scores_b})
    selector = make_selector(tmp_path, runner, codes=["A", "B"])

    compiled, result = run_select(selector, tmp_path, eval_data_of())

    # A ran full (defines the split), B screened then was promoted to the rest.
    assert runner.calls == [
        ("A", tuple(range(20))),
        ("B", SPLIT),
        ("B", REST_AFTER_SCREEN),
    ]
    assert compiled.workflow_code == "B"
    assert result.accuracy == pytest.approx(18 / 20)
    assert result.n_examples == 20

    split_file = json.loads(
        (tmp_path / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
    )
    assert split_file["screen_indices"] == list(SPLIT)
    assert split_file["source"] == "baseline_failure_success_stratified"
    assert split_file["confirmation_indices"] == list(CONFIRM)
    assert split_file["rest_indices"] == list(REST_AFTER_CONFIRM)
    assert split_file["screen_failure_count"] == 4
    assert split_file["screen_success_count"] == 2

    scenario_dir = tmp_path / "members" / "m" / "s1"
    selection = json.loads((scenario_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection["selected_candidate"] == "c1"
    assert selection["screen_indices"] == list(SPLIT)
    assert [c["fidelity"] for c in selection["candidates"]] == ["full", "full"]
    # A solves the two regression canaries; B fixes three of the four failures
    # while retaining both successes, so it is already clear after stage one.
    assert selection["candidates"][0]["screen_accuracy"] == pytest.approx(2 / 6)
    assert selection["candidates"][1]["screen_accuracy"] == pytest.approx(5 / 6)
    assert selection["confirmation_indices"] == []

    # Combined token accounting stays exact for the optimizer's reconstruction.
    meta = json.loads(
        (scenario_dir / "candidates" / "c1" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["fidelity"] == "full"
    assert meta["quick_eval"]["n_examples"] == 20
    prompt, completion = reconstruct_execution_tokens(meta["quick_eval"])
    assert (prompt, completion) == (10 * 20, 5 * 20)


def test_later_member_screens_only_and_prunes_clear_loser(tmp_path):
    scores_c = const_scores(0.0)
    scores_d = {**const_scores(1.0), 18: 0.0}  # screen 6/6, full 19/20
    runner = FakeRunner(
        {"A": BASELINE_SCORES, "B": const_scores(1.0), "C": scores_c, "D": scores_d}
    )
    selector = make_selector(tmp_path, runner, codes=["A", "B", "C", "D"])
    run_select(selector, tmp_path, eval_data_of(), member="m1")
    runner.calls.clear()

    compiled, result = run_select(selector, tmp_path, eval_data_of(), member="m2")

    # The second member's c0 never touches the full set; the clear screen
    # loser C is pruned and never promoted.
    assert runner.calls == [
        ("C", SPLIT),
        ("D", SPLIT),
        ("D", REST_AFTER_SCREEN),
    ]
    assert compiled.workflow_code == "D"
    assert result.accuracy == pytest.approx(19 / 20)

    scenario_dir = tmp_path / "members" / "m2" / "s1"
    selection = json.loads((scenario_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection["selected_candidate"] == "c1"
    assert [c["fidelity"] for c in selection["candidates"]] == ["screen", "full"]
    meta_c = json.loads(
        (scenario_dir / "candidates" / "c0" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta_c["fidelity"] == "screen"
    assert meta_c["quick_eval"]["n_examples"] == 6


def test_ambiguous_screen_promotes_both_and_full_set_decides(tmp_path):
    # C screens 4/6, D screens 5/6 → within the 1/6 margin → both promoted.
    # On the full set C is far better, so the screen runner-up must win.
    scores_c = {**const_scores(1.0), 0: 0.0, 1: 0.0}   # screen 4/6, full 18/20
    scores_d = {
        **const_scores(0.0),
        **{i: 1.0 for i in (0, 1, 2, 3, 4, 5, 10, 12)},
    }  # screen 5/6, stage-10 8/10, full 8/20
    runner = FakeRunner(
        {"A": BASELINE_SCORES, "B": const_scores(1.0), "C": scores_c, "D": scores_d}
    )
    selector = make_selector(tmp_path, runner, codes=["A", "B", "C", "D"])
    run_select(selector, tmp_path, eval_data_of(), member="m1")
    runner.calls.clear()

    compiled, result = run_select(selector, tmp_path, eval_data_of(), member="m2")

    confirmation_calls = [call for call in runner.calls if call[1] == CONFIRM]
    assert {code for code, _ in confirmation_calls} == {"C", "D"}
    promoted = [call for call in runner.calls if call[1] == REST_AFTER_CONFIRM]
    assert {code for code, _ in promoted} == {"C", "D"}
    assert compiled.workflow_code == "C"
    assert result.accuracy == pytest.approx(18 / 20)


def test_ambiguous_screen_can_be_resolved_at_confirmation_stage(tmp_path):
    scores_c = {**const_scores(1.0), 0: 0.0, 1: 0.0}
    scores_d = {
        **const_scores(0.0),
        **{i: 1.0 for i in (0, 1, 2, 3, 10)},
    }
    runner = FakeRunner(
        {"A": BASELINE_SCORES, "B": const_scores(1.0), "C": scores_c, "D": scores_d}
    )
    selector = make_selector(tmp_path, runner, codes=["A", "B", "C", "D"])
    run_select(selector, tmp_path, eval_data_of(), member="m1")
    runner.calls.clear()

    compiled, result = run_select(selector, tmp_path, eval_data_of(), member="m2")

    assert runner.calls == [
        ("C", SPLIT),
        ("D", SPLIT),
        ("C", CONFIRM),
        ("D", CONFIRM),
        ("C", REST_AFTER_CONFIRM),
    ]
    assert compiled.workflow_code == "C"
    assert result.accuracy == pytest.approx(18 / 20)
    selection = json.loads(
        (tmp_path / "members" / "m2" / "s1" / "selection.json").read_text(
            encoding="utf-8"
        )
    )
    assert selection["confirmation_indices"] == list(CONFIRM)
    assert [c["fidelity"] for c in selection["candidates"]] == ["full", "stage10"]


def test_perfect_baseline_c0_skips_refinement(tmp_path):
    runner = FakeRunner({"A": const_scores(1.0)})
    selector = make_selector(tmp_path, runner, codes=["A"])

    compiled, result = run_select(selector, tmp_path, eval_data_of())

    assert runner.calls == [("A", tuple(range(20)))]
    assert result.accuracy == 1.0
    selection = json.loads(
        (tmp_path / "members" / "m" / "s1" / "selection.json").read_text(encoding="utf-8")
    )
    assert selection["selection_skipped"] is True
    assert selection["selection_skip_reason"] == "perfect_c0"
    # With no baseline failures, every screen and confirmation slot is filled
    # from baseline successes.
    split_file = json.loads(
        (tmp_path / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
    )
    assert split_file["source"] == "baseline_failure_success_stratified"
    assert len(split_file["screen_indices"]) == 6
    assert split_file["screen_failure_count"] == 0
    assert split_file["screen_success_count"] == 6
    assert split_file["confirmation_failure_count"] == 0
    assert split_file["confirmation_success_count"] == 4


def test_split_backfills_with_solved_examples_when_baseline_has_few_failures(tmp_path):
    # Baseline solves 18/20 (fails only 7 and 13): both failures enter the
    # screen and solved examples backfill the remaining four slots.
    baseline = {**const_scores(1.0), 7: 0.0, 13: 0.0}
    runner = FakeRunner({"A": baseline, "B": const_scores(1.0)})
    selector = make_selector(tmp_path, runner, codes=["A", "B"])

    run_select(selector, tmp_path, eval_data_of())

    split_file = json.loads(
        (tmp_path / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
    )
    assert split_file["source"] == "baseline_failure_success_stratified"
    indices = split_file["screen_indices"]
    assert len(indices) == 6
    assert 7 in indices and 13 in indices
    assert split_file["screen_failure_count"] == 2
    assert split_file["screen_success_count"] == 4


def test_all_failure_baseline_fills_screen_only_with_failures(tmp_path):
    def derive(subdir):
        runner = FakeRunner({"A": const_scores(0.0), "B": const_scores(0.0)})
        selector = make_selector(tmp_path / subdir, runner, codes=["A", "B"])
        run_select(selector, tmp_path / subdir, eval_data_of())
        return json.loads(
            (tmp_path / subdir / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
        )

    first, second = derive("run1"), derive("run2")
    assert first["source"] == "baseline_failure_success_stratified"
    assert first["screen_indices"] == second["screen_indices"]
    assert len(first["screen_indices"]) == 6
    assert first["screen_indices"] == sorted(set(first["screen_indices"]))
    assert first["screen_failure_count"] == 6
    assert first["screen_success_count"] == 0


def test_fewer_than_two_successes_backfills_from_failures(tmp_path):
    baseline = {**const_scores(0.0), 18: 1.0}
    runner = FakeRunner({"A": baseline, "B": const_scores(1.0)})
    selector = make_selector(tmp_path, runner, codes=["A", "B"])

    run_select(selector, tmp_path, eval_data_of())

    split_file = json.loads(
        (tmp_path / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
    )
    assert split_file["screen_failure_count"] == 5
    assert split_file["screen_success_count"] == 1
    assert 18 in split_file["screen_indices"]


def test_screening_bypassed_for_small_datasets(tmp_path):
    small_scores = {i: 0.0 for i in range(8)}
    runner = FakeRunner({"A": small_scores, "B": {**small_scores, 0: 1.0}})
    selector = make_selector(tmp_path, runner, codes=["A", "B"])

    _, result = run_select(selector, tmp_path, eval_data_of(8))

    # 8 < 2 * screen_size → legacy path: both candidates run the full set.
    assert runner.calls == [
        ("A", tuple(range(8))),
        ("B", tuple(range(8))),
    ]
    assert result.n_examples == 8
    assert not (tmp_path / "screen_subsets").exists()


def test_screening_bypassed_when_disabled(tmp_path):
    runner = FakeRunner({"A": BASELINE_SCORES, "B": const_scores(1.0)})
    selector = make_selector(tmp_path, runner, codes=["A", "B"], screen_size=0)

    run_select(selector, tmp_path, eval_data_of())

    assert [ids for _, ids in runner.calls] == [tuple(range(20))] * 2


def test_weighted_records_screen_accuracy_and_margin(tmp_path):
    # Mind2Web-style: fractional per-task scores with per-task step weights
    # (score_weight) — the screen metric must stay weighted, and the combined
    # promoted result must equal the direct weighted accuracy over all 20.
    weights = {i: 1 + (i % 3) for i in range(20)}
    baseline = {i: (0.2 if i < 10 else 0.9) for i in range(20)}
    scores_b = {i: 0.75 for i in range(20)}
    runner = FakeRunner({"A": baseline, "B": scores_b}, weights=weights)
    selector = make_selector(tmp_path, runner, codes=["A", "B"])

    compiled, result = run_select(selector, tmp_path, eval_data_of())

    split_file = json.loads(
        (tmp_path / "screen_subsets" / "s1.json").read_text(encoding="utf-8")
    )
    assert split_file["screen_indices"] == [0, 1, 2, 3, 4, 5]

    assert compiled.workflow_code == "B"
    total_weight = sum(weights.values())
    expected = sum(0.75 * weights[i] for i in range(20)) / total_weight
    assert result.accuracy == pytest.approx(expected)
    assert result.n_scored_units == total_weight
