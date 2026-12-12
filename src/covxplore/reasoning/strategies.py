from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from covxplore.agents.schemas import GenerateTestBatchAction, PathGuidedTestAction
from covxplore.generation.path_guidance import PathGuidance
from covxplore.generation.tokens import TokenTotals
from covxplore.llm import build_llm
from covxplore.prompts.catalog import catalog_text
from covxplore.prompts.config import ReasoningTechnique
from covxplore.reasoning.context_agent import ContextAgent, ContextRequest
from covxplore.reasoning.context_tools import AkaUTContextTools
from covxplore.reasoning.schemas import (
    ChainOfThoughtResult,
    GeneratedTestBatchResult,
    PathGuidedPlanningResult,
)
from covxplore.api_client import AkaUTClient

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


@dataclass
class ReasoningInput:
    system_prompt: str
    task_prompt: str
    function_path: str = ""
    execution_feedback_text: str | None = None
    cached_context_evidence: str | None = None
    disable_agentic_context: bool = True


class ReasoningStrategy(ABC):
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        context_tools: AkaUTContextTools | None = None,
    ):
        self.llm = llm if llm is not None else build_llm()
        self.usage = TokenTotals()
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
            response = self.llm.invoke(messages)
            usage = response.usage_metadata or {}
            self.usage.prompt += usage.get("input_tokens", 0)
            self.usage.completion += usage.get("output_tokens", 0)
            raw_response = response.text
            try:
                return schema.model_validate_json(_json_object(raw_response))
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


class DirectStrategy(ReasoningStrategy):
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        prompt = "\n\n".join(
            (
                self._prompt_with_context(
                    reasoning_input, self._context_evidence(reasoning_input)
                ),
                catalog_text("reasoning", "direct"),
            )
        )
        result = self._json_call(
            prompt, GeneratedTestBatchResult, reasoning_input.system_prompt
        )
        return GenerateTestBatchAction(candidates=result.to_actions())


class ChainOfThoughtStrategy(ReasoningStrategy):
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        context = self._context_evidence(reasoning_input)
        prompt = "\n\n".join(
            (
                self._prompt_with_context(reasoning_input, context),
                catalog_text("reasoning", "cot"),
            )
        )
        result = self._json_call(
            prompt, ChainOfThoughtResult, reasoning_input.system_prompt
        )
        self.reasoning_trace.append({"stage": "chain_of_thought", "content": result.reasoning})
        return GenerateTestBatchAction(candidates=result.to_actions())


class PathGuidedStrategy(ReasoningStrategy):
    def generate_batch(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        context = self._context_evidence(reasoning_input)
        with AkaUTClient() as client:
            conditions = client.get_node_conditions(
                reasoning_input.function_path, coverage_type="BRANCH"
            ).conditions

        if not conditions:
            logger.warning("AkaUT returned no conditions, falling back to ChainOfThought")
            return self._fallback_cot(reasoning_input)

        allowed_node_ids = {cond.node_id for cond in conditions if cond.node_id is not None}
        if not allowed_node_ids:
            logger.warning("AkaUT conditions lacked node ids, falling back to ChainOfThought")
            return self._fallback_cot(reasoning_input)

        uncovered_targets = _uncovered_targets(reasoning_input.task_prompt)
        catalog_lines = [
            _format_catalog_line(cond, uncovered_targets)
            for cond in conditions
            if cond.node_id is not None
        ]

        base_prompt = "\n\n".join(
            (
                self._prompt_with_context(reasoning_input, context),
                catalog_text("reasoning", "path_guided").format(
                    node_catalog="\n".join(catalog_lines),
                ),
            )
        )

        planned = self._plan_paths(reasoning_input, base_prompt)
        kept = self._keep_known_nodes(planned.to_actions(), allowed_node_ids)
        if not kept:
            repair_prompt = (
                f"{base_prompt}\n\n"
                "PREVIOUS expected_path values used ids that are NOT in the catalog. "
                f"Allowed nodeId values only: {sorted(allowed_node_ids)}. "
                "Regenerate candidates using only those nodeId values in expected_path."
            )
            planned = self._plan_paths(
                reasoning_input,
                repair_prompt,
                stage="self_proposed_path_planning_repair",
            )
            kept = self._keep_known_nodes(planned.to_actions(), allowed_node_ids)

        if not kept:
            logger.warning(
                "Path-guided candidates used unknown nodeIds after repair; falling back to CoT"
            )
            return self._fallback_cot(reasoning_input)

        return GenerateTestBatchAction(candidates=kept)

    def _plan_paths(
        self,
        reasoning_input: ReasoningInput,
        prompt: str,
        *,
        stage: str = "self_proposed_path_planning",
    ) -> PathGuidedPlanningResult:
        result = self._json_call(
            prompt,
            PathGuidedPlanningResult,
            reasoning_input.system_prompt,
        )
        self.reasoning_trace.append({"stage": stage, "content": result.reasoning})
        return result

    def _keep_known_nodes(
        self,
        candidates: list[PathGuidedTestAction],
        allowed_node_ids: set[int],
    ) -> list[PathGuidedTestAction]:
        pruned = PathGuidance.prune(list(candidates), allowed_node_ids=allowed_node_ids)
        if pruned.rejected:
            detail = "; ".join(item.diagnostic for item in pruned.rejected)
            self.reasoning_trace.append(
                {"stage": "expected_path_node_validation", "content": detail}
            )
            logger.info("Dropped path-guided candidates with unknown nodeIds: %s", detail)
        return [candidate for candidate in pruned.kept if isinstance(candidate, PathGuidedTestAction)]

    def _fallback_cot(self, reasoning_input: ReasoningInput) -> GenerateTestBatchAction:
        cot = ChainOfThoughtStrategy(self.llm)
        try:
            return cot.generate_batch(reasoning_input)
        finally:
            self.usage.add(cot.usage)
            self.reasoning_trace.extend(cot.reasoning_trace)



_STRATEGIES: dict[ReasoningTechnique, type[ReasoningStrategy]] = {
    ReasoningTechnique.NONE: DirectStrategy,
    ReasoningTechnique.COT: ChainOfThoughtStrategy,
    ReasoningTechnique.PATH_GUIDED: PathGuidedStrategy,
}


def get_reasoning_strategy(
    technique: ReasoningTechnique,
    llm: BaseChatModel | None = None,
    context_tools: AkaUTContextTools | None = None,
) -> ReasoningStrategy:
    return _STRATEGIES[technique](llm, context_tools)


def _format_catalog_line(cond, uncovered_targets: set[tuple[int, str]]) -> str:
    node_id = cond.node_id
    t_status = (
        "UNCOVERED"
        if not uncovered_targets or (node_id, "TRUE") in uncovered_targets
        else "COVERED"
    )
    f_status = (
        "UNCOVERED"
        if not uncovered_targets or (node_id, "FALSE") in uncovered_targets
        else "COVERED"
    )
    return (
        f"- nodeId={node_id} | `{cond.condition}` | "
        f"TRUE [{t_status}], FALSE [{f_status}]"
    )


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


def _json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl >= 0:
            stripped = stripped[first_nl + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("response contains no JSON object")
    return stripped[start : end + 1]
