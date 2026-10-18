"""Core test-generation public API."""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
import uuid
from pathlib import Path
from dataclasses import asdict, dataclass, field

from rich.console import Console

from covxplore.config import Settings, get_settings
from covxplore.generation.stop_reasons import StopReason
from covxplore.prompts.registry import VARIANTS
from covxplore.types import TestSuite

__all__ = [
    "GenerationConfig",
    "GenerationResult",
    "ExperimentMetadata",
    "generate",
]


@dataclass(frozen=True)
class ExperimentMetadata:
    reasoning_technique: str
    provider_thinking: bool | None
    llm_provider: str
    model_id: str
    temperature: float
    max_tokens: int
    seed: int | None
    prompt_version: str
    context_version: str
    max_batches: int
    repository_revision: str | None = None
    repository_dirty: bool | None = None
    prompt_catalog_sha256: str | None = None
    akaut_base_url: str = ""

    @classmethod
    def capture(
        cls,
        config: "GenerationConfig",
        settings: "Settings | None" = None,
    ) -> "ExperimentMetadata":
        s = settings or get_settings()
        provider = s.llm_provider.strip().lower()
        model_id = s.local_model if provider == "local" else s.deepseek_model
        revision, dirty = _repo_fingerprint()
        prompt_path = Path(__file__).with_name("prompts") / "prompts.yaml"
        try:
            prompt_hash = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
        except OSError:
            prompt_hash = None
        return cls(
            reasoning_technique=config.prompt_variant,
            provider_thinking=s.llm_thinking,
            llm_provider=provider,
            model_id=model_id,
            temperature=s.llm_temperature,
            max_tokens=s.max_tokens,
            seed=s.llm_seed,
            prompt_version=s.prompt_version,
            context_version=config.context_version,
            max_batches=config.max_batches,
            repository_revision=revision,
            repository_dirty=dirty,
            prompt_catalog_sha256=prompt_hash,
            akaut_base_url=s.akaut_base_url,
        )


def _repo_fingerprint() -> tuple[str | None, bool | None]:
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=3,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=3,
        ).stdout
        return head or None, bool(changes.strip())
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None


@dataclass
class GenerationConfig:
    """Fully specify one generation run."""

    function_path: str
    prompt_variant: str
    context_version: str = field(default_factory=lambda: get_settings().context_version)
    max_batches: int = field(default_factory=lambda: get_settings().max_batches)
    redundant_streak_limit: int = field(
        default_factory=lambda: get_settings().redundant_streak_limit
    )
    fail_streak_limit: int = field(
        default_factory=lambda: get_settings().fail_streak_limit
    )
    disable_agentic_context: bool = False
    run_id: str | None = None

    def __post_init__(self):
        if self.context_version not in {"v1", "v2"}:
            raise ValueError("context_version must be 'v1' or 'v2'")
        from covxplore.prompts.registry import get_variant

        try:
            self.prompt_variant = get_variant(self.prompt_variant).value
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        for field_name in ("max_batches", "redundant_streak_limit", "fail_streak_limit"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be > 0")
        if not self.run_id:
            base = self.function_path.split("::")[-1].split("(")[0] or "func"
            safe_func = re.sub(r"[^a-zA-Z0-9]", "_", base).strip("_") or "func"
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.run_id = f"{timestamp}_{safe_func}_{uuid.uuid4().hex[:8]}"

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "function_path": self.function_path,
            "prompt_variant": self.prompt_variant,
            "context_version": self.context_version,
            "max_batches": self.max_batches,
            "redundant_streak_limit": self.redundant_streak_limit,
            "fail_streak_limit": self.fail_streak_limit,
            "disable_agentic_context": self.disable_agentic_context,
        }


@dataclass
class GenerationResult:
    """Outcome of one completed generation run."""

    config: GenerationConfig
    suite: TestSuite
    stop_reason: StopReason
    error_message: str | None = None
    crew_prompt_tokens: int | None = None
    crew_completion_tokens: int | None = None
    experiment: ExperimentMetadata | None = None
    reasoning_trace: list[dict[str, object]] = field(default_factory=list)
    _elapsed_sec: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._elapsed_sec = self.suite.elapsed_sec
        if self.experiment is None:
            self.experiment = ExperimentMetadata.capture(self.config)

    @property
    def redundancy_rate(self) -> float:
        return round(self.suite.redundancy_rate, 4)

    @property
    def total_input_tokens(self) -> int:
        return (
            self.crew_prompt_tokens
            if self.crew_prompt_tokens is not None
            else self.suite.total_input_tokens
        )

    @property
    def total_output_tokens(self) -> int:
        return (
            self.crew_completion_tokens
            if self.crew_completion_tokens is not None
            else self.suite.total_output_tokens
        )

    @property
    def elapsed_sec(self) -> float:
        return round(self._elapsed_sec, 2)

    @property
    def batches_used(self) -> int:
        return self.suite.batch_count

    @property
    def accepted_test_count(self) -> int:
        return len(self.suite.tests)

    @property
    def rejected_candidate_count(self) -> int:
        return len(self.suite.rejected_tests)

    @property
    def candidate_count(self) -> int:
        return self.accepted_test_count + self.rejected_candidate_count

    @property
    def covered_statements(self) -> int:
        return self.suite.coverage.metrics(self.suite.tests).covered_statements

    @property
    def covered_branches(self) -> int:
        return self.suite.coverage.metrics(self.suite.tests).covered_branches

    def to_summary_dict(self) -> dict:
        metrics = self.suite.coverage.metrics(self.suite.tests)
        total_tokens = self.total_input_tokens + self.total_output_tokens
        return {
            "run_id": self.config.run_id,
            "function_path": self.config.function_path,
            "prompt_variant": self.config.prompt_variant,
            "context_version": self.config.context_version,
            "experiment": asdict(self.experiment),
            "stop_reason": self.stop_reason,
            "error": self.error_message,
            "reasoning_trace": self.reasoning_trace,
            "metrics": {
                "statement_coverage_pct": round(metrics.statement_pct, 4),
                "branch_coverage_pct": round(metrics.branch_pct, 4),
                "covered_statements": self.covered_statements,
                "total_statements": metrics.total_statements,
                "covered_branches": self.covered_branches,
                "total_branches": metrics.total_branches,
                "redundancy_rate": self.redundancy_rate,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_tokens": total_tokens,
                "elapsed_sec": self.elapsed_sec,
                "batches_used": self.batches_used,
                "accepted_test_count": self.accepted_test_count,
                "rejected_candidate_count": self.rejected_candidate_count,
                "candidate_count": self.candidate_count,
                "tokens_per_batch": round(total_tokens / max(self.batches_used, 1), 2),
                "tokens_per_candidate": round(total_tokens / max(self.candidate_count, 1), 2),
            },
            "test_suite": [self._test_summary(test) for test in self.suite.tests],
            "rejected_tests": [self._test_summary(test) for test in self.suite.rejected_tests],
        }

    to_dict = to_summary_dict

    @staticmethod
    def _test_summary(test) -> dict:
        summary = {
            "test_name": test.test_name,
            "status": test.status,
            "is_redundant": test.is_redundant,
            "accepted_order": test.accepted_order,
            "elapsed_ms": round(test.elapsed_ms, 1),
            "token_input": test.token_input,
            "token_output": test.token_output,
            "execute_log": test.execute_log,
            "test_body": test.test_body,
            "new_structural_coverage": test.new_structural_coverage,
            "statement_coverage": test.statement_coverage.model_dump(),
            "branch_coverage": test.branch_coverage.model_dump(),
        }
        if test.trace_summary is not None:
            summary["trace_summary"] = test.trace_summary.model_dump(
                by_alias=True, exclude_none=True
            )
        if test.path_prediction is not None:
            summary["path_prediction"] = test.path_prediction.model_dump(mode="json")
        return summary


def generate(config: GenerationConfig, console: Console | None = None) -> GenerationResult:
    from covxplore.flows.generation_flow import GenerationFlowRunner

    return GenerationFlowRunner(console=console or Console()).run(config)


def _print_result_summary(result: GenerationResult, console: Console | None = None) -> None:
    out = console or Console()
    metrics = result.to_summary_dict()["metrics"]
    out.print(
        f"  Statement: [bold]{metrics['statement_coverage_pct'] * 100:.0f}%[/]  |  "
        f"Branch: [bold]{metrics['branch_coverage_pct'] * 100:.0f}%[/]  |  "
        f"redundancy: {metrics['redundancy_rate'] * 100:.0f}%  |  "
        f"tokens: {metrics['total_tokens']:,}  |  "
        f"time: {metrics['elapsed_sec']:.1f}s  |  stop: {result.stop_reason}"
    )
