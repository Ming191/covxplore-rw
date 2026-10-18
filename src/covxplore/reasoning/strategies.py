from __future__ import annotations

import json
import logging

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from crewai import LLM
from pydantic import BaseModel

from covxplore.agents.schemas import GenerateTestBatchAction, PathGuidedTestBatchAction
from covxplore.llm import build_llm
from covxplore.prompts.catalog import catalog_text
from covxplore.prompts.config import ReasoningTechnique
from covxplore.reasoning.context_agent import ContextAgent, ContextRequest
from covxplore.reasoning.context_tools import AkaUTContextTools
from covxplore.reasoning.schemas import (
    ChainOfThoughtResult,
    EncodedChainOfThoughtResult,
    EncodedPathGuidedResult,
    EncodedTestBatchResult,
    PathGuidedCandidate,
    PathGuidedResult,
)
from covxplore.api_client import ExecutionPath

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


@dataclass
class ReasoningInput:
    system_prompt: str
    task_prompt: str
    function_path: str = ""
    execution_feedback_text: str | None = None
    cached_context_evidence: str | None = None
    disable_agentic_context: bool = False


class ReasoningStrategy(ABC):
    def __init__(
        self,
        llm: LLM | None = None,
        context_tools: AkaUTContextTools | None = None,
    ):
        self.llm = llm or build_llm()
        self.reasoning_trace: list[dict[str, str]] = []
        self._context_agent = ContextAgent(self._json_call, context_tools)

    @abstractmethod
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        """Generate one test batch without executing it."""

    def _json_call(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str = "Return only the requested JSON object.",
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        error = ""
        raw_response = ""
        for _ in range(2):
            response = self.llm.call(
                messages,
                response_model=(
                    schema if getattr(self.llm, "native_structured_output", False) else None
                ),
            )
            if isinstance(response, schema):
                return response
            raw_response = str(response)
            try:
                return _parse_json_response(raw_response, schema)
            except Exception as exc:
                error = str(exc)
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": f"Invalid output: {error}. Return a corrected JSON object only.",
                        },
                    ]
                )
        diagnostic = raw_response[:4096]
        logger.error("Invalid %s response after retry: %r", schema.__name__, diagnostic)
        raise ValueError(
            f"LLM did not return valid {schema.__name__}: {error}; raw response: {diagnostic!r}"
        )

    def _context_evidence(self, reasoning_input: ReasoningInput) -> str:
        if reasoning_input.disable_agentic_context:
            return ""
        if reasoning_input.cached_context_evidence is not None:
            return reasoning_input.cached_context_evidence
        if not reasoning_input.function_path:
            return ""
        evidence = self._context_agent.resolve(
            ContextRequest(
                function_path=reasoning_input.function_path,
                system_prompt=reasoning_input.system_prompt,
                task_prompt=reasoning_input.task_prompt,
            )
        )
        reasoning_input.cached_context_evidence = evidence
        return evidence

    @staticmethod
    def _prompt_with_context(reasoning_input: ReasoningInput, evidence: str) -> str:
        if not evidence:
            return reasoning_input.task_prompt
        return f"{reasoning_input.task_prompt}\n\n{catalog_text('reasoning', 'context_evidence').format(evidence=evidence)}"

    def _encoded_output(self) -> str:
        return (
            catalog_text("reasoning", "encoded_output")
            if getattr(self.llm, "encode_test_bodies", getattr(self.llm, "native_structured_output", False))
            else ""
        )


class DirectStrategy(ReasoningStrategy):
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        encoded = getattr(self.llm, "encode_test_bodies", getattr(self.llm, "native_structured_output", False))
        prompt = "\n\n".join(
            filter(
                None,
                (
                    self._prompt_with_context(
                        reasoning_input, self._context_evidence(reasoning_input)
                    ),
                    catalog_text("reasoning", "direct"),
                    self._encoded_output(),
                ),
            )
        )
        result = self._json_call(
            prompt,
            EncodedTestBatchResult if encoded else GenerateTestBatchAction,
            reasoning_input.system_prompt,
        )
        return result.decode() if encoded else result


class ChainOfThoughtStrategy(ReasoningStrategy):
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        context = self._context_evidence(reasoning_input)
        encoded = getattr(self.llm, "encode_test_bodies", getattr(self.llm, "native_structured_output", False))
        prompt = "\n\n".join(
            filter(
                None,
                (
                    self._prompt_with_context(reasoning_input, context),
                    catalog_text("reasoning", "cot"),
                    self._encoded_output(),
                ),
            )
        )
        result = self._json_call(
            prompt,
            EncodedChainOfThoughtResult if encoded else ChainOfThoughtResult,
            reasoning_input.system_prompt,
        )
        self.reasoning_trace.append({"stage": "chain_of_thought", "content": result.reasoning})
        return GenerateTestBatchAction(
            candidates=[candidate.decode() for candidate in result.candidates]
            if encoded
            else result.candidates
        )


class MISteeredStrategy(ReasoningStrategy):
    """Disabled placeholder for the unfinished mi_steered (MI steering) variant.

    The MI steering treatment is not implemented and is excluded from the
    default experiment matrix. This class is retained only so that
    ReasoningTechnique.MI_STEERED stays a valid enum value; it is intentionally
    not registered in ``_STRATEGIES``, so ``get_reasoning_strategy`` rejects the
    technique before any LLM call.
    """

    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        raise NotImplementedError(
            "mi_steered is not implemented; the treatment is disabled."
        )


class PathGuidedStrategy(ReasoningStrategy):
    """Use AkaUT CFG-derived execution paths as fixed test-generation targets."""

    def generate_batch(self, reasoning_input: ReasoningInput) -> PathGuidedTestBatchAction:
        context = self._context_evidence(reasoning_input)
        from covxplore.api_client import AkaUTClient
        from covxplore.agents.schemas import PathGuidedTestAction
        from covxplore.types.path_prediction import ExpectedPathStep

        with AkaUTClient() as client:
            paths = client.get_node_conditions(
                reasoning_input.function_path, coverage_type="BRANCH"
            ).execution_paths

        if not paths:
            raise ValueError("AkaUT returned no CFG execution paths; cannot run path_guided treatment")

        uncovered = _uncovered_targets(reasoning_input.task_prompt)
        if uncovered:
            paths = [
                path for path in paths
                if (path.target_node_id, _outcome(path.target_outcome)) in uncovered
            ]
        if not paths:
            raise ValueError("No CFG execution paths match the current uncovered branches")

        paths = _sample_diverse_paths(paths, max_paths=4)
        catalog_lines = []
        targets: dict[str, list[ExpectedPathStep]] = {}
        for index, path in enumerate(paths, start=1):
            path_id = f"p{index}"
            steps = [
                ExpectedPathStep(node_id=step.node_id, outcome=_outcome(step.required_outcome))
                for step in path.execution_sequence
            ]
            target = ExpectedPathStep(
                node_id=path.target_node_id, outcome=_outcome(path.target_outcome)
            )
            if not steps or steps[-1].key != target.key:
                steps.append(target)
            targets[path_id] = steps
            compact_path = " ".join(
                f"{step.node_id}{step.outcome[0]}" for step in steps
            )
            catalog_lines.append(
                f"- {path_id}: "
                + json.dumps(
                    {
                        "path": compact_path,
                        "target": f"{target.node_id}{target.outcome[0]}",
                        "conditions": [step.condition for step in path.execution_sequence],
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            )

        encoded = getattr(self.llm, "encode_test_bodies", getattr(self.llm, "native_structured_output", False))
        prompt = "\n\n".join(filter(None, (
            self._prompt_with_context(reasoning_input, context),
            catalog_text("reasoning", "path_guided").format(
                path_catalog="\n".join(catalog_lines),
                output_contract=self._encoded_output() if encoded else "",
            ),
        )))
        result = self._json_call(
            prompt,
            EncodedPathGuidedResult if encoded else PathGuidedResult,
            reasoning_input.system_prompt,
        )
        decoded = result.decode() if encoded else result
        candidates: list[PathGuidedTestAction] = []
        seen_ids: set[str] = set()
        for candidate in decoded.candidates:
            if candidate.path_id not in targets:
                raise ValueError(f"Unknown CFG path_id: {candidate.path_id}")
            if candidate.path_id in seen_ids:
                raise ValueError(f"Repeated CFG path_id: {candidate.path_id}")
            seen_ids.add(candidate.path_id)
            candidates.append(
                PathGuidedTestAction(
                    test_name=candidate.test_name,
                    test_body=candidate.test_body,
                    path_id=candidate.path_id,
                    expected_path=targets[candidate.path_id],
                )
            )
        return PathGuidedTestBatchAction(candidates=candidates)


def _outcome(value: str) -> str:
    outcome = value.strip().upper()
    if outcome in {"T", "TRUE"}:
        return "TRUE"
    if outcome in {"F", "FALSE"}:
        return "FALSE"
    raise ValueError(f"Unsupported CFG branch outcome: {value!r}")


_STRATEGIES: dict[ReasoningTechnique, type[ReasoningStrategy]] = {
    ReasoningTechnique.NONE: DirectStrategy,
    ReasoningTechnique.COT: ChainOfThoughtStrategy,
    ReasoningTechnique.PATH_GUIDED: PathGuidedStrategy,
}


def get_reasoning_strategy(
    technique: ReasoningTechnique,
    llm: LLM | None = None,
    context_tools: AkaUTContextTools | None = None,
) -> ReasoningStrategy:
    try:
        strategy_cls = _STRATEGIES[technique]
    except KeyError:
        supported = ", ".join(item.value for item in _STRATEGIES)
        raise ValueError(
            f"Reasoning technique {technique.value!r} is not supported. "
            f"Supported techniques: {supported}."
        ) from None
    return strategy_cls(llm, context_tools)


def _uncovered_targets(feedback: str | None) -> set[tuple[int, str]]:
    if not feedback:
        return set()
    import re

    targets: set[tuple[int, str]] = set()
    for node_id, outcomes in re.findall(
        r"node(?:Id=|:)(\d+).*?missing:\s*([A-Z]+(?:\s*,\s*[A-Z]+)*)", feedback
    ):
        targets.update(
            (int(node_id), outcome.strip()) for outcome in outcomes.split(",")
        )
    return targets


def _sample_diverse_paths(paths: list[ExecutionPath], max_paths: int = 4) -> list[ExecutionPath]:
    """Sample diverse execution paths across decision points and outcome polarities."""
    if not paths:
        return []
    if len(paths) <= max_paths:
        return paths

    # Prioritize False / early-exit divergences across different AST nodes
    divergences = [p for p in paths if p.target_outcome.upper().startswith("F")]
    divergences.sort(key=lambda p: (len(p.execution_sequence), p.target_node_id))

    deepest = sorted(paths, key=lambda p: -len(p.execution_sequence))

    selected: list[ExecutionPath] = []
    seen_nodes: set[int] = set()

    for p in divergences:
        if p.target_node_id not in seen_nodes:
            selected.append(p)
            seen_nodes.add(p.target_node_id)
        if len(selected) >= max_paths - 2:
            break

    # Add deep terminal paths (positive/deep executions)
    for p in deepest:
        if p not in selected and len(selected) < max_paths:
            selected.append(p)

    # Fallback to remaining paths if under quota
    for p in paths:
        if len(selected) >= max_paths:
            break
        if p not in selected:
            selected.append(p)

    return selected


def _json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl >= 0:
            stripped = stripped[first_nl + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    # Non-strict gateways sometimes return a JSON array instead of an
    # object with a candidates key. Pydantic still validates every candidate.
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return json.dumps({"candidates": parsed}, ensure_ascii=False)
    if isinstance(parsed, dict):
        return json.dumps(parsed, ensure_ascii=False)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("response contains no JSON object")
    return stripped[start : end + 1]



def _parse_json_response(raw_response: str, schema: type[T]) -> T:
    """Parse strict JSON, normalizing a bare candidate array into a batch object.

    No syntactic repair is attempted: malformed JSON is rejected so the caller's
    corrective retry can request a clean response instead of guessing at corrupt
    C++ bodies. ``_json_object`` still normalizes a top-level array and strips
    markdown fences before validation.
    """
    return schema.model_validate_json(_json_object(raw_response))
