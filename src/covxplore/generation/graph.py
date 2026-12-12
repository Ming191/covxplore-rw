from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from rich.console import Console

from covxplore.agents.schemas import GenerateTestBatchAction
from covxplore.config import get_settings
from covxplore.driver import AkaUTExecutor, TestCaseExecutor
from covxplore.generation.prompt_context import StaticPromptData, fetch_static_prompt_data
from covxplore.generation.stop_reasons import StopPolicy, StopReason
from covxplore.generation.tokens import TokenLedger
from covxplore.generator import GenerationConfig, GenerationResult, _print_result_summary
from covxplore.prompts.builder import PromptBuilder
from covxplore.prompts.config import ReasoningTechnique
from covxplore.prompts.registry import get_variant
from covxplore.reasoning.strategies import ReasoningInput, ReasoningStrategy, get_reasoning_strategy
from covxplore.tools import execute_batch
from covxplore.types import TestSuite


class RunState(TypedDict, total=False):
    static: StaticPromptData
    suite: TestSuite
    ledger: TokenLedger
    reasoning_trace: list[dict[str, object]]
    batch: GenerateTestBatchAction | None
    feedback: str
    context_evidence: str
    stop_reason: StopReason
    error_message: str


@dataclass(frozen=True)
class GraphContext:
    config: GenerationConfig
    policy: StopPolicy
    hard_stop_policy: StopPolicy
    technique: ReasoningTechnique
    strategy_factory: Callable[[ReasoningTechnique], ReasoningStrategy]
    static_fetcher: Callable[[str, str], StaticPromptData]
    executor: TestCaseExecutor
    min_suite_size: int


def load_context(state: RunState, runtime: Runtime[GraphContext]) -> RunState:
    ctx = runtime.context
    suite = TestSuite(ctx.config.function_path)
    static = ctx.static_fetcher(ctx.config.function_path, ctx.config.context_version)
    if static.total_statements is not None and static.total_branches is not None:
        suite.coverage.seed_totals(static.total_statements, static.total_branches)
    return {"suite": suite, "static": static, "ledger": TokenLedger(), "reasoning_trace": []}


def generate_batch(state: RunState, runtime: Runtime[GraphContext]) -> RunState:
    ctx = runtime.context
    suite, static, ledger = state["suite"], state["static"], state["ledger"]
    strategy = None
    trace = state["reasoning_trace"]
    try:
        strategy = ctx.strategy_factory(ctx.technique)
        builder = PromptBuilder(ctx.technique)
        feedback = state.get("feedback") or None
        inputs = ReasoningInput(
            system_prompt=builder.system_prompt(),
            task_prompt=builder.task_description(
                function_path=ctx.config.function_path,
                suite=suite,
                remaining_batches=ctx.config.max_batches - suite.batch_count,
                static_context_text=static.context_text,
                static_source_text=static.source_text,
                execution_feedback_text=feedback,
            ),
            function_path=ctx.config.function_path,
            execution_feedback_text=feedback,
            cached_context_evidence=state.get("context_evidence") or None,
            disable_agentic_context=ctx.config.disable_agentic_context,
        )
        update: RunState = {"batch": strategy.generate_batch(inputs)}
        if inputs.cached_context_evidence:
            update["context_evidence"] = inputs.cached_context_evidence
    except Exception as exc:
        update = _error(exc)
    finally:
        if strategy is not None:
            ledger.totals.add(strategy.usage)
            if strategy.reasoning_trace:
                trace = [*trace, {"batch": suite.batch_count + 1, "steps": list(strategy.reasoning_trace)}]
    return {**update, "ledger": ledger, "reasoning_trace": trace}


def execute_generated_batch(state: RunState, runtime: Runtime[GraphContext]) -> RunState:
    ctx = runtime.context
    suite, batch = state["suite"], state["batch"]
    assert batch is not None
    before = suite.batch_count
    try:
        outcome = execute_batch(
            suite, batch.candidates, executor=ctx.executor, min_suite_size=ctx.min_suite_size,
        )
        hard_stop = ctx.hard_stop_policy.hard_stop_reason(suite) if outcome.merged else None
        if hard_stop:
            return {"suite": suite, "batch": None, "stop_reason": hard_stop}
        reason = ctx.policy.terminal_reason(suite)
        if reason == "agent_done" and suite.batch_count == before:
            return {"batch": None, "stop_reason": "error", "error_message": outcome.feedback}
        return {"suite": suite, "batch": None, "feedback": outcome.feedback, "stop_reason": reason}
    except Exception as exc:
        return {"suite": suite, "batch": None, **_error(exc)}


def _error(exc: Exception) -> RunState:
    return {
        "stop_reason": "guardrail_incomplete" if "Task failed guardrail validation" in str(exc) else "error",
        "error_message": f"{type(exc).__name__}: {exc}",
    }


def _after_generate(state: RunState) -> Literal["execute_batch", "__end__"]:
    return "execute_batch" if state.get("batch") is not None else END


def _after_execute(state: RunState) -> Literal["generate_batch", "__end__"]:
    return "generate_batch" if state["stop_reason"] == "agent_done" else END


_graph = (
    StateGraph(RunState, context_schema=GraphContext)
    .add_node(load_context)
    .add_node(generate_batch)
    .add_node("execute_batch", execute_generated_batch)
    .add_edge(START, "load_context")
    .add_edge("load_context", "generate_batch")
    .add_conditional_edges("generate_batch", _after_generate)
    .add_conditional_edges("execute_batch", _after_execute)
    .compile()
)


def run_graph(
    config: GenerationConfig,
    console: Console | None = None,
    *,
    strategy_factory: Callable[[ReasoningTechnique], ReasoningStrategy] = get_reasoning_strategy,
    static_fetcher: Callable[[str, str], StaticPromptData] = fetch_static_prompt_data,
    executor: TestCaseExecutor | None = None,
) -> GenerationResult:
    console = console or Console()
    console.rule(f"[bold cyan]Run {config.run_id} | variant={config.prompt_variant!r}")
    settings = get_settings()
    with tracing_context(enabled=False, parent=False):
        state = _graph.invoke(
            {},
            {"recursion_limit": 2 * config.max_batches + 4},
            context=GraphContext(
                config, StopPolicy.from_config(config), StopPolicy.from_config(settings),
                get_variant(config.prompt_variant), strategy_factory, static_fetcher,
                executor if executor is not None else AkaUTExecutor(), settings.min_suite_size,
            ),
        )
    usage = state["ledger"].finalize_suite(state["suite"])
    result = GenerationResult(
        config=config, suite=state["suite"], stop_reason=state["stop_reason"],
        error_message=state.get("error_message"), crew_prompt_tokens=usage.prompt,
        crew_completion_tokens=usage.completion, reasoning_trace=state["reasoning_trace"],
    )
    if result.error_message:
        console.print(f"Error: {result.error_message}", style="red", markup=False)
    _print_result_summary(result, console)
    return result
