from unittest.mock import Mock

from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled

from covxplore.agents.schemas import GenerateTestBatchAction
from covxplore.api_client import ExecuteResult
from covxplore.config import Settings
from covxplore.generation.graph import run_graph
from covxplore.generation.prompt_context import StaticPromptData
from covxplore.generation.tokens import TokenTotals
from covxplore.generator import GenerationConfig


def _run(*, max_batches=2, full_coverage=False, status="PASSED", **config):
    prompts = []
    fetched = []
    tracing = []

    class Generator:
        usage = TokenTotals(prompt=10, completion=20)
        reasoning_trace = [{"stage": "chain_of_thought", "content": "example"}]

        def generate_batch(self, inputs):
            prompts.append(inputs.task_prompt)
            tracing.append(tracing_is_enabled())
            return GenerateTestBatchAction.model_validate({
                "candidates": [{"test_name": "test", "test_body": "f();"}],
            })

    class Executor:
        def execute(self, function_path, test_body, test_name):
            coverage = {"total": 1 if full_coverage else 3, "visited": 1}
            return ExecuteResult(raw={
                "testName": test_name, "status": status,
                "statementCoverage": coverage, "branchCoverage": coverage,
            })

    def fetch(path, version):
        fetched.append((path, version))
        total = 1 if full_coverage else 3
        return StaticPromptData("context", "source", total_statements=total, total_branches=total)

    with tracing_context(enabled="local", client=Mock()):
        result = run_graph(
            GenerationConfig(
                function_path="/f.cpp::f()", prompt_variant="cot", max_batches=max_batches, **config,
            ),
            strategy_factory=lambda _: Generator(),
            static_fetcher=fetch,
            executor=Executor(),
        )
    assert not any(tracing)
    return result, prompts, fetched


def test_graph_feeds_back_and_stops():
    result, prompts, fetched = _run()
    assert len(fetched) == 1
    assert result.batches_used == len(prompts) == 2
    assert "PRIOR EXECUTION FEEDBACK:" not in prompts[0]
    assert "Accepted: test(PASSED" in prompts[1]
    assert result.stop_reason == "max_batches"
    assert result.suite.coverage.metrics(result.suite.tests).total_statements == 3
    assert (result.total_input_tokens, result.total_output_tokens) == (20, 40)
    assert result.to_summary_dict()["reasoning_trace"] == [
        {"batch": batch, "steps": [{"stage": "chain_of_thought", "content": "example"}]}
        for batch in (1, 2)
    ]


def test_graph_keeps_usage_on_early_coverage_stop():
    result, prompts, _ = _run(max_batches=3, full_coverage=True)
    assert result.stop_reason == "coverage_target"
    assert len(prompts) == 1
    assert (result.total_input_tokens, result.total_output_tokens) == (10, 20)


def test_graph_preserves_process_hard_stop_limit(monkeypatch):
    monkeypatch.setattr("covxplore.config._settings", Settings(_env_file=None, fail_streak_limit=1))
    result, prompts, _ = _run(status="COMPILE_ERROR", fail_streak_limit=2)
    assert result.stop_reason == "fail_streak"
    assert len(prompts) == 1
