from __future__ import annotations

from dataclasses import dataclass
import json

from covxplore.agents.schemas import GenerateTestAction, PathGuidedTestAction
from covxplore.status import TestStatus, normalize_test_status
from covxplore.types import (
    PathPrediction,
    RuntimeValue,
    TargetFunctionConditionStep,
    TestResult,
    TraceSummary,
)

PathKey = tuple[int, str]


@dataclass(frozen=True)
class PathRejection:
    candidate: PathGuidedTestAction
    diagnostic: str


@dataclass(frozen=True)
class PathPruneResult:
    kept: list[GenerateTestAction]
    rejected: list[PathRejection]


class PathGuidance:
    @staticmethod
    def prune(
        candidates: list[GenerateTestAction],
        *,
        allowed_node_ids: set[int] | None = None,
    ) -> PathPruneResult:
        path_candidates = [
            candidate for candidate in candidates if isinstance(candidate, PathGuidedTestAction)
        ]
        if not path_candidates:
            return PathPruneResult(list(candidates), [])

        all_paths = [PathGuidance._path(candidate) for candidate in path_candidates]
        seen: set[tuple[PathKey, ...]] = set()
        kept: list[GenerateTestAction] = []
        rejected: list[PathRejection] = []
        for candidate in candidates:
            if not isinstance(candidate, PathGuidedTestAction):
                kept.append(candidate)
                continue
            path = PathGuidance._path(candidate)
            if allowed_node_ids is not None:
                unknown = sorted(
                    {
                        step.node_id
                        for step in candidate.expected_path
                        if step.node_id not in allowed_node_ids
                    }
                )
                if unknown:
                    rejected.append(
                        PathRejection(
                            candidate,
                            f"UNKNOWN_NODE_ID: {candidate.path_id} nodes={unknown}",
                        )
                    )
                    seen.add(path)
                    continue
            if path in seen:
                rejected.append(
                    PathRejection(candidate, f"DUPLICATE_EXPECTED_PATH: {candidate.path_id}")
                )
            elif any(
                len(path) < len(other) and other[: len(path)] == path
                for other in all_paths
            ):
                rejected.append(
                    PathRejection(candidate, f"EXPECTED_PATH_PREFIX: {candidate.path_id}")
                )
            else:
                kept.append(candidate)
            seen.add(path)
        return PathPruneResult(kept, rejected)

    @staticmethod
    def pending(candidate: PathGuidedTestAction) -> PathPrediction:
        return PathPrediction.pending(candidate.path_id, candidate.expected_path)

    @staticmethod
    def score(candidate: PathGuidedTestAction, trace: TraceSummary | None) -> PathPrediction:
        """Score only observable, ordered CFG outcomes.

        Match repetitions across loop iterations in order. Never treat a missing
        instrumentation event as evidence that the opposite branch executed.
        """
        prediction = PathGuidance.pending(candidate)
        if trace is None:
            return prediction

        expected = PathGuidance._path(candidate)
        actual = [
            outcome
            for step in trace.target_function_condition_steps
            if (outcome := PathGuidance._observed_outcome(step)) is not None
        ]
        if not actual:
            return prediction

        matched_indices = PathGuidance._ordered_matching_indices(expected, actual)
        matched = len(matched_indices)
        prediction.supported_hypotheses = matched
        prediction.branch_support_pct = round(matched / len(expected) * 100, 4)
        if matched == len(expected):
            prediction.full_path_match = True
            return prediction

        first_missing = next(i for i in range(len(expected)) if i not in matched_indices)
        prediction.first_unsupported_index = first_missing

        node_id = expected[first_missing][0]
        prediction.full_path_match = (
            False if any(node == node_id for node, _ in actual) else None
        )
        return prediction

    @staticmethod
    def _ordered_matching_indices(
        expected: tuple[PathKey, ...], actual: list[PathKey]
    ) -> set[int]:
        """Find a maximum ordered alignment (LCS), tolerating extra loop events.

        An unordered Counter incorrectly credits backwards events as full path
        support and may leave first_unsupported_index unset on a mismatch.
        """
        n, m = len(expected), len(actual)
        lengths = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            row, following = lengths[i], lengths[i + 1]
            for j in range(m - 1, -1, -1):
                row[j] = (
                    1 + following[j + 1]
                    if expected[i] == actual[j]
                    else max(following[j], row[j + 1])
                )
        aligned: set[int] = set()
        i = j = 0
        while i < n and j < m:
            if expected[i] == actual[j] and lengths[i][j] == 1 + lengths[i + 1][j + 1]:
                aligned.add(i)
                i += 1
                j += 1
            elif lengths[i][j + 1] >= lengths[i + 1][j]:
                j += 1
            else:
                i += 1
        return aligned

    @staticmethod
    def mismatch_feedback(results: list[TestResult], limit: int = 3) -> str:
        """Path-outcome feedback only for executed tests with a usable trace."""
        lines = []
        for result in results:
            if normalize_test_status(result.status) != TestStatus.PASSED:
                continue
            prediction = result.path_prediction
            index = prediction.first_unsupported_index if prediction else None
            if prediction is None or prediction.full_path_match is True or index is None:
                continue
            expected = prediction.expected_path[index]
            observed, values = PathGuidance._diagnostic_at(
                result.trace_summary, expected.node_id, expected.outcome
            )
            match_status = "false" if prediction.full_path_match is False else "unknown"
            line = (
                f"- {result.test_name} [{prediction.path_id}]: "
                f"support={prediction.branch_support_pct}%, full_match={match_status}; "
                f"first_unsupported[{index}]: nodeId={expected.node_id} "
                f"expected={expected.outcome}, observed={observed or 'NOT_OBSERVED'}; "
                f"keep path_id/expected_path and repair inputs so this node outcome matches."
            )
            if values:
                line += "; runtime: " + ", ".join(
                    f"{value.expression}={PathGuidance._compact_value(value)}"
                    for value in values[:5]
                )
            lines.append(line)
            if len(lines) >= limit:
                break
        return "PATH FEEDBACK:\n" + "\n".join(lines) if lines else ""

    @staticmethod
    def _diagnostic_at(
        trace: TraceSummary | None, node_id: int, expected: str | None = None
    ) -> tuple[str | None, list[RuntimeValue]]:
        """Prefer a contradictory observation over a later unrelated loop visit."""
        same_node = [
            step for step in (trace.target_function_condition_steps if trace else [])
            if step.node_id == node_id
        ]
        for step in same_node:
            observed = PathGuidance._observed_outcome(step)
            if observed is not None and expected is not None and observed[1] != expected:
                return observed[1], step.runtime_values
        for step in same_node:
            observed = PathGuidance._observed_outcome(step)
            if observed is not None:
                return ("OUT_OF_ORDER" if expected == observed[1] else observed[1]), step.runtime_values
        if same_node:
            return "UNOBSERVABLE", next(
                (step.runtime_values for step in same_node if step.runtime_values), []
            )
        return None, []

    @staticmethod
    def _compact_value(value: RuntimeValue) -> str:
        rendered = json.dumps(value.value, ensure_ascii=True)
        return rendered if len(rendered) <= 80 else rendered[:77] + "..."

    @staticmethod
    def _path(candidate: PathGuidedTestAction) -> tuple[PathKey, ...]:
        return tuple(step.key for step in candidate.expected_path)

    @staticmethod
    def _observed_outcome(step: TargetFunctionConditionStep) -> PathKey | None:
        if step.node_id is None:
            return None
        # For instrumented compound-decision leaves, conditionValue records
        # the actual short-circuit operand outcome while branch can be absent.
        def normalized(value: str | bool | None) -> str | None:
            if isinstance(value, bool):
                return "TRUE" if value else "FALSE"
            if isinstance(value, str) and value.strip().upper() in {"TRUE", "FALSE"}:
                return value.strip().upper()
            return None

        leaf = normalized(step.condition_value)
        branch = normalized(step.branch)
        if step.decision_role == "condition" and leaf is not None:
            return step.node_id, leaf
        if branch is not None and leaf is not None and branch != leaf:
            return None  # conflicting instrumentation: do not guess
        outcome = branch or leaf
        return (step.node_id, outcome) if outcome is not None else None

    @staticmethod
    def _is_ordered_subsequence(expected: tuple[PathKey, ...], actual: list[PathKey]) -> bool:
        cursor = iter(actual)
        return all(any(observed == hypothesis for observed in cursor) for hypothesis in expected)
