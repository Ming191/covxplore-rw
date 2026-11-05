from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from crewai.tools import BaseTool
from pydantic import BaseModel, PrivateAttr, ValidationError

from covxplore.agents.schemas import GenerateTestAction, GenerateTestBatchAction, PathGuidedTestAction
from covxplore.api_client import AkaUTError, ExecuteResult
from covxplore.config import get_settings
from covxplore.driver import AkaUTExecutor, DriverContractValidator, TestCaseExecutor
from covxplore.driver.contract import ContractViolation
from covxplore.generation.batch import merge_batch_results
from covxplore.generation.path_guidance import PathGuidance, PathRejection
from covxplore.generation.stop_reasons import StopPolicy
from covxplore.status import TestStatus, is_hard_fail, normalize_test_status
from covxplore.types import (
    CoverageDetail,
    TestResult,
    TestSuite,
    TraceSummary,
    UnvisitedBranch,
    UnvisitedStatement,
)

logger = logging.getLogger(__name__)


class HardStop(BaseException):
    """Terminate the generation loop after a deterministic stop condition."""

    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason


@dataclass
class RunContext:
    """Own test suites by explicit generation run ID."""

    _suites: dict[str, TestSuite] = field(default_factory=dict)
    _active_run_id: str | None = None

    def get_suite(self, run_id: str) -> TestSuite | None:
        return self._suites.get(run_id)

    def active_suite(self) -> TestSuite | None:
        if self._active_run_id is None:
            return None
        return self._suites.get(self._active_run_id)

    def reset_suite(self, function_path: str, run_id: str) -> TestSuite:
        suite = TestSuite(function_path=function_path)
        self._suites[run_id] = suite
        self._active_run_id = run_id
        return suite

    def cleanup_suite(self, run_id: str) -> None:
        self._suites.pop(run_id, None)
        if self._active_run_id == run_id:
            self._active_run_id = None


class ExecuteTestcaseBatchTool(BaseTool):
    """Validate, optionally prune path-guided candidates, execute, and merge one batch."""

    name: str = "execute_testcase_batch"
    description: str = (
        "Compile and execute one to four C++ test driver bodies for the active target function. "
        "Path-guided candidates are pruned for duplicate/prefix expected paths, then scored against "
        "execution traces. Returns accepted tests, redundant rejections, path prune/mismatch feedback, "
        "suite coverage, and remaining gap guidance."
    )
    args_schema: type[BaseModel] = GenerateTestBatchAction

    _run_context: RunContext = PrivateAttr(default_factory=RunContext)
    _executor: TestCaseExecutor = PrivateAttr(default_factory=AkaUTExecutor)
    _validator: DriverContractValidator = PrivateAttr(default_factory=DriverContractValidator)

    def __init__(
        self,
        run_context: RunContext | None = None,
        executor: TestCaseExecutor | None = None,
        validator: DriverContractValidator | None = None,
        **data,
    ):
        super().__init__(**data)
        if run_context is not None:
            object.__setattr__(self, "_run_context", run_context)
        if executor is not None:
            object.__setattr__(self, "_executor", executor)
        if validator is not None:
            object.__setattr__(self, "_validator", validator)

    async def _arun(self, candidates: list[dict] | list[GenerateTestAction]) -> str:
        cfg = get_settings()
        suite = self._run_context.active_suite()
        if suite is None:
            return (
                "[ACTION_ERROR] execute_testcase_batch could not resolve target function path. "
                "Start a generation run before executing tests."
            )

        try:
            batch = GenerateTestBatchAction.model_validate({"candidates": candidates})
        except ValidationError as exc:
            return "[ACTION_ERROR] Invalid execute_testcase_batch action:\n" + "\n".join(
                f"- {_format_validation_error(error)}" for error in exc.errors()
            )

        prune_result = PathGuidance.prune(list(batch.candidates))
        results: list[TestResult] = []
        for candidate in prune_result.kept:
            violations = self._validator.validate(candidate.test_body)
            if any(violation.severity == "ERROR" for violation in violations):
                result = _contract_error_result(candidate, violations)
            else:
                result = await self._execute_one(suite.function_path, candidate)
            if isinstance(candidate, PathGuidedTestAction):
                result.path_prediction = (
                    PathGuidance.score(candidate, result.trace_summary)
                    if result.trace_summary is not None
                    else PathGuidance.pending(candidate)
                )
            results.append(result)

        if not results and prune_result.rejected:
            suite.record_batch(False)
            return _format_batch_summary(suite, None, prune_result.rejected, [])

        summary = merge_batch_results(suite, results, cfg.min_suite_size)
        summary.record_redundancy(suite)
        suite.record_batch(bool(results) and all(is_hard_fail(result.status) for result in results))
        _raise_if_hard_stop(suite, cfg)
        return _format_batch_summary(
            suite,
            summary,
            prune_result.rejected,
            results,
        )

    def _run(self, candidates: list[dict] | list[GenerateTestAction]) -> str:
        return asyncio.run(self._arun(candidates))

    async def _execute_one(self, function_path: str, candidate: GenerateTestAction) -> TestResult:
        started = time.monotonic()
        try:
            raw = await asyncio.to_thread(
                self._executor.execute,
                function_path,
                candidate.test_body,
                candidate.test_name,
            )
        except AkaUTError as exc:
            return TestResult(
                test_name=candidate.test_name or "unknown",
                test_body=candidate.test_body,
                status=(
                    TestStatus.COMPILE_ERROR.value
                    if _is_compile_or_test_body_error(exc)
                    else TestStatus.UNKNOWN.value
                ),
                execute_log=str(exc),
                elapsed_ms=(time.monotonic() - started) * 1000,
            )
        result = _result_from_execute_result(
            raw,
            test_body=candidate.test_body,
            elapsed_ms=(time.monotonic() - started) * 1000,
        )
        if result.status == TestStatus.COMPILE_ERROR.value:
            # One deterministic retry for GCC's fully qualified C++ type
            # suggestion. Avoid heuristically rewriting any other source.
            corrected = _qualify_suggested_cpp_type(
                candidate.test_body, result.execute_log
            )
            if corrected != candidate.test_body and not any(
                violation.severity == "ERROR"
                for violation in self._validator.validate(corrected)
            ):
                try:
                    repaired_raw = await asyncio.to_thread(
                        self._executor.execute,
                        function_path,
                        corrected,
                        candidate.test_name,
                    )
                except AkaUTError:
                    return result
                repaired = _result_from_execute_result(
                    repaired_raw,
                    test_body=corrected,
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
                repaired.execute_log = (
                    "AUTO_REPAIR_NAMESPACE_QUALIFICATION: "
                    "compiler-suggested type namespace applied; "
                    "test body preserved in corrected form.\n"
                    + (repaired.execute_log or "")
                )
                return repaired
        return result


def _qualify_suggested_cpp_type(body: str, compile_log: str) -> str:
    """Only fix declarations where GCC suggests the same fully qualified type.

    Example: String value; and GCC suggests jsonxx::String.
    Do not rewrite function calls, comments, string literals, or guess types
    without a concrete compiler diagnostic.
    """
    diagnostic = re.compile(
        r"error:\s*'([A-Za-z_]\w*)' was not declared in this scope;"
        r"\s*did you mean '((?:[A-Za-z_]\w*::)+[A-Za-z_]\w*)'\?"
    )
    from tree_sitter import Parser
    from covxplore.driver.validator import _CPP_LANGUAGE

    replacements = {
        unqualified: qualified
        for unqualified, qualified in diagnostic.findall(compile_log)
        if qualified.split("::")[-1] == unqualified
    }
    if not replacements:
        return body

    source = body.encode("utf-8")
    root = Parser(_CPP_LANGUAGE).parse(source).root_node
    edits: list[tuple[int, int, bytes]] = []

    def visit(node) -> None:
        if (
            node.type == "type_identifier"
            and node.parent is not None
            and node.parent.type == "declaration"
        ):
            name = source[node.start_byte:node.end_byte].decode("utf-8")
            if name in replacements:
                edits.append(
                    (node.start_byte, node.end_byte, replacements[name].encode("utf-8"))
                )
        for child in node.children:
            visit(child)

    visit(root)
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    return source.decode("utf-8")


def _raise_if_hard_stop(suite: TestSuite, cfg: object) -> None:
    policy = StopPolicy.from_config(cfg)
    reason = policy.hard_stop_reason(suite)
    if reason is not None:
        raise HardStop(reason, policy.hard_stop_message(reason))


def _is_compile_or_test_body_error(exc: AkaUTError) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "compile",
            "compilation",
            "syntax error",
            "test body",
            "testbody",
            "missing include",
            "incorrect variable type",
            "cannot find",
            ".cpp.out",
            "ld returned",
            "collect2",
            "file not recognized",
        )
    )


def _format_validation_error(error: Mapping[str, Any]) -> str:
    loc = ".".join(str(part) for part in error.get("loc", ())) or "payload"
    return f"{loc}: {error.get('msg', 'invalid value')}"


def _contract_error_result(
    action: GenerateTestAction,
    violations: list[ContractViolation],
) -> TestResult:
    return TestResult(
        test_name=action.test_name or "contract_error",
        test_body=action.test_body,
        status=TestStatus.COMPILE_ERROR.value,
        execute_log=_format_contract_violations(violations),
    )


def _format_batch_summary(
    suite: TestSuite,
    summary,
    pruned: list[PathRejection] | None = None,
    scored_results: list[TestResult] | None = None,
) -> str:
    lines = ["=== execute_testcase_batch summary ==="]
    accepted = summary.accepted if summary is not None else []
    rejected_redundant = summary.rejected_redundant if summary is not None else []
    lines.append(
        "Accepted: "
        + (
            ", ".join(
                f"{result.test_name}({result.status}, +{result.new_structural_coverage})"
                for result in accepted
            )
            if accepted
            else "none"
        )
    )
    lines.append(
        "Rejected redundant: "
        + (
            ", ".join(result.test_name for result in rejected_redundant)
            if rejected_redundant
            else "none"
        )
    )

    if pruned:
        lines.extend(
            [
                "",
                "PATH PRUNE:",
                *(f"- {item.diagnostic}" for item in pruned),
            ]
        )

    scored = scored_results or accepted
    path_feedback = PathGuidance.mismatch_feedback(scored)
    if path_feedback:
        lines.extend(["", path_feedback])

    failed_logs = [
        _format_execution_log(result)
        for result in scored
        if normalize_test_status(result.status) != TestStatus.PASSED
    ]
    failed_logs = [log for log in failed_logs if log]
    if failed_logs:
        lines.extend(["", "Failed execution logs:", *failed_logs])

    # The prompt builder already includes current coverage guidance.
    # Repeating it in execution feedback consumes tokens and biases treatments.
    mismatches = PathGuidance.mismatch_feedback(summary.accepted)
    if mismatches:
        lines.extend(["", mismatches])
    return "\n".join(lines)


def _format_execution_log(result: TestResult) -> str | None:
    if not result.execute_log or not result.execute_log.strip():
        return None
    log = result.execute_log.strip()
    if len(log) > 2000:
        log = "...<truncated>...\n" + log[-2000:]
    return f"--- {result.test_name} | {result.status} ---\n{log}"


def _result_from_execute_result(
    raw: ExecuteResult,
    *,
    test_body: str,
    elapsed_ms: float,
) -> TestResult:
    status = raw.status
    # AkaUT currently reports some compiler/linker failures simply as FAILED.
    # Identify unambiguous toolchain diagnostics rather than counting them as
    # executable tests with zero coverage.
    if status in {TestStatus.FAILED.value, TestStatus.UNKNOWN.value} and re.search(
        r"(?i)(?:fatal error:|undefined reference to|multiple definition of|"
        r"ld(?:\.exe)?: .*error:|ld returned \d+ exit status|"
        r"collect2(?:\.exe)?: error:)",
        raw.execute_log or "",
    ):
        status = TestStatus.COMPILE_ERROR.value
    return TestResult(
        test_name=raw.test_name,
        test_body=test_body,
        status=status,
        execute_log=raw.execute_log,
        elapsed_ms=elapsed_ms,
        statement_coverage=CoverageDetail(
            visited=raw.statement_coverage.get("visited", 0),
            total=raw.statement_coverage.get("total", 0),
            progress=raw.statement_coverage.get("progress", 0.0),
        ),
        branch_coverage=CoverageDetail(
            visited=raw.branch_coverage.get("visited", 0),
            total=raw.branch_coverage.get("total", 0),
            progress=raw.branch_coverage.get("progress", 0.0),
        ),
        unvisited_statements=[
            UnvisitedStatement(
                node_id=item.get("nodeId"),
                statement=item.get("statement", ""),
                line_in_function=item.get("lineInFunction"),
                start_offset=item.get("startOffsetInFunction"),
                end_offset=item.get("endOffsetInFunction"),
            )
            for item in raw.unvisited_statements
        ],
        unvisited_branches=[
            UnvisitedBranch(
                node_id=item.get("nodeId"),
                condition=item.get("condition", ""),
                true_visited=item.get("trueVisited", False),
                false_visited=item.get("falseVisited", False),
                line_in_function=item.get("lineInFunction"),
                start_offset=item.get("startOffsetInFunction"),
                end_offset=item.get("endOffsetInFunction"),
            )
            for item in raw.unvisited_branches
        ],
        trace_summary=_parse_trace_summary(raw.trace_summary),
    )


def _format_contract_violations(violations: list[ContractViolation]) -> str:
    return "\n".join(
        f"- {violation.severity} {violation.code}: {violation.message}"
        for violation in violations
    )


def _parse_trace_summary(raw: dict | None) -> TraceSummary | None:
    if not raw:
        return None
    try:
        return TraceSummary(**raw)
    except (TypeError, ValidationError) as exc:
        logger.debug("Ignoring invalid traceSummary payload: %s", exc)
        return None
