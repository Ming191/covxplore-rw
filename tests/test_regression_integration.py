"""Regression tests for metric safety, CFG-guided execution, and CLI failure signals."""
from types import SimpleNamespace

import pytest

from covxplore.agents.schemas import PathGuidedTestAction
from covxplore.api_client import ExecuteResult
from covxplore.coverage.state import CoverageState
from covxplore.generation.stop_reasons import StopPolicy
from covxplore.prompts.registry import get_reasoning_variants
from covxplore.tools.execute_testcase import ExecuteTestcaseBatchTool, RunContext
from covxplore.types import CoverageDetail, TestResult, TestSuite


def _result(stmt, stotal, branch, btotal):
    return TestResult(
        test_name="seed", test_body="int x = 0;", status="PASSED",
        statement_coverage=CoverageDetail(visited=stmt, total=stotal),
        branch_coverage=CoverageDetail(visited=branch, total=btotal),
    )


def test_missing_unvisited_lists_do_not_invent_coverage():
    state = CoverageState()
    state.seed_totals(10, 8)
    result = _result(0, 10, 0, 8)
    state.add_result(result, prior_results=[])
    metrics = state.metrics([result])
    assert metrics.covered_statements == 0
    assert metrics.covered_branches == 0
    assert metrics.statement_pct == 0
    assert metrics.branch_pct == 0
    suite = TestSuite(function_path="f")
    suite.tests.append(result)
    suite.coverage = state
    suite.batch_count = 1
    assert not StopPolicy(3, 3, 3).coverage_target_reached(suite)


def test_inconsistent_backend_totals_cannot_override_static_cfg_totals():
    state = CoverageState()
    state.seed_totals(10, 8)
    result = _result(5, 5, 4, 4)
    state.add_result(result, prior_results=[])
    metrics = state.metrics([result])
    assert metrics.covered_statements == 5
    assert metrics.covered_branches == 4


def test_confirmed_full_coverage_with_empty_lists_is_complete():
    state = CoverageState()
    state.seed_totals(10, 8)
    result = _result(10, 10, 8, 8)
    state.add_result(result, prior_results=[])
    assert state.metrics([result]).statement_pct == 1.0
    assert state.metrics([result]).branch_pct == 1.0


def _candidate(name, steps):
    return PathGuidedTestAction(
        test_name=name,
        test_body="int x = 0; // AKA_ACTUAL_OUTPUT",
        path_id=name,
        expected_path=[{"node_id": node_id, "outcome": outcome}
                       for node_id, outcome in steps],
    )


class _Executor:
    def __init__(self):
        self.calls = []

    def execute(self, function_path, body, name):
        self.calls.append((function_path, body, name))
        return ExecuteResult(raw={
            "testName": name, "status": "PASSED",
            "statementCoverage": {"visited": 1, "total": 3},
            "branchCoverage": {"visited": 1, "total": 2},
            "unvisitedStatements": [{"nodeId": 12, "statement": "b"}],
            "unvisitedBranches": [{"nodeId": 3, "condition": "x", "trueVisited": True,
                                   "falseVisited": False}],
            "traceSummary": {"targetFunctionConditionSteps": [
                {"nodeId": 3, "branch": "TRUE"}]},
        })


def test_path_metadata_survives_execution_and_scores_trace():
    run = RunContext()
    suite = run.reset_suite("fake.cpp::f()", "run")
    executor = _Executor()
    tool = ExecuteTestcaseBatchTool(run_context=run, executor=executor)
    feedback = tool._run([_candidate("p1", [(3, "TRUE")])])
    assert len(executor.calls) == 1
    assert suite.tests[0].path_prediction.path_id == "p1"
    assert suite.tests[0].path_prediction.full_path_match is True
    assert "Accepted: p1(PASSED" in feedback


def test_path_prefix_is_pruned_before_execution():
    run = RunContext()
    suite = run.reset_suite("fake.cpp::f()", "run")
    executor = _Executor()
    tool = ExecuteTestcaseBatchTool(run_context=run, executor=executor)
    tool._run([
        _candidate("short", [(3, "TRUE")]),
        _candidate("long", [(3, "TRUE"), (6, "FALSE")]),
    ])
    # A proper prefix of a longer expected path adds no distinct trajectory,
    # so only the longest path is executed.
    assert len(executor.calls) == 1
    assert {call[2] for call in executor.calls} == {"long"}


def test_cli_returns_error_exit_status_but_still_exports_failure(monkeypatch, tmp_path):
    from covxplore.main import run_generation
    fake = SimpleNamespace(
        stop_reason="error",
        to_summary_dict=lambda: {"stop_reason": "error", "error": "missing credential"},
    )
    monkeypatch.setattr("covxplore.generator.generate", lambda config: fake)
    monkeypatch.setattr("sys.argv", [
        "covxplore-gen", "--path", "fake.cpp::f()", "--variant", "none",
        "--out", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        run_generation()
    assert exc.value.code == 1
    assert list(tmp_path.glob("gen_*.json"))


def test_ablation_uses_only_three_canonical_variants(monkeypatch):
    from covxplore.ablation import AblationRunner
    calls = []
    def fake_generate(config):
        calls.append(config.prompt_variant)
        return SimpleNamespace(
            config=config, stop_reason="max_batches",
            to_summary_dict=lambda: {"metrics": {
                "statement_coverage_pct": 0.0, "branch_coverage_pct": 0.0,
                "redundancy_rate": 0.0, "total_tokens": 0, "elapsed_sec": 0.0,
            }},
        )
    monkeypatch.setattr("covxplore.ablation.generate", fake_generate)
    AblationRunner().run_matrix("test.cpp::f()", repeat=1)
    assert calls == get_reasoning_variants()
    calls.clear()
    AblationRunner().run_matrix(
        "test.cpp::f()", variants=["path-guided", "path_guided", "none"], repeat=1,
    )
    assert calls == ["path_guided", "none"]


def test_partial_unvisited_id_lists_do_not_inflate_coverage():
    from covxplore.types import UnvisitedStatement, UnvisitedBranch
    state = CoverageState()
    state.seed_totals(10, 8)
    result = _result(1, 10, 1, 8)
    result.unvisited_statements = [UnvisitedStatement(node_id=17, statement="x;")]
    result.unvisited_branches = [
        UnvisitedBranch(node_id=3, condition="x", true_visited=True, false_visited=False)
    ]
    state.add_result(result, prior_results=[])
    metrics = state.metrics([result])
    assert (metrics.covered_statements, metrics.covered_branches) == (1, 1)


def test_akaut_linker_failure_is_classified_as_compile_error():
    from covxplore.tools.execute_testcase import _result_from_execute_result
    raw = ExecuteResult(raw={
        "testName": "linker_case",
        "status": "FAILED",
        "executeLog": "ld.exe: multiple definition of 'main'; ld returned 1 exit status",
        "statementCoverage": {"visited": 0, "total": 5},
        "branchCoverage": {"visited": 0, "total": 4},
    })
    result = _result_from_execute_result(raw, test_body="f();", elapsed_ms=1.0)
    assert result.status == "COMPILE_ERROR"


def test_experiment_metadata_records_reproducibility_fingerprint():
    from covxplore.generator import GenerationConfig, GenerationResult
    cfg = GenerationConfig(function_path="f.cpp::f()", prompt_variant="none")
    result = GenerationResult(cfg, TestSuite(function_path=cfg.function_path), "agent_done")
    info = result.to_summary_dict()["experiment"]
    assert info["akaut_base_url"].startswith("http")
    assert info["prompt_catalog_sha256"] is None or len(info["prompt_catalog_sha256"]) == 64
    assert info["repository_revision"] is None or len(info["repository_revision"]) == 40
