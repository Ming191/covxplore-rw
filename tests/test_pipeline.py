"""Focused regression tests for :mod:`covxplore.pipeline`.

They lock in the "write partial results first, then fail loud" contract: when
individual functions or variants fail, every successful row, the per-function
artifacts and the combined ``pipeline_summary.csv`` must still be produced
before a non-zero ``RuntimeError`` is raised.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from rich.console import Console

import covxplore.pipeline as pipeline_mod
from covxplore.generator import GenerationConfig, GenerationResult
from covxplore.pipeline import (
    FunctionRunResult,
    ParallelPipeline,
    _coerce_worker_result,
    _safe_name,
)
from covxplore.types import TestSuite


def _console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False)


def _row(function_name: str, *, variant: str = "none", run_id: str = "run") -> dict:
    # Only the columns used for sorting plus an identifier are required.
    return {
        "function_name": function_name,
        "prompt_variant": variant,
        "run_id": run_id,
    }


def _read_summary(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Worker-level: a failed variant must not discard successful rows.
# ---------------------------------------------------------------------------


class _RecordingRunner:
    """Fake AblationRunner returning one good + one failed result."""

    exported_prefixes: list[str] = []

    def run_matrix(self, *, function_path, variants, repeat):
        good = GenerationResult(
            config=GenerationConfig(
                function_path=function_path, prompt_variant="none", run_id="good"
            ),
            suite=TestSuite(function_path=function_path),
            stop_reason="agent_done",
        )
        bad = GenerationResult(
            config=GenerationConfig(
                function_path=function_path, prompt_variant="none", run_id="bad"
            ),
            suite=TestSuite(function_path=function_path),
            stop_reason="error",
            error_message="kaboom",
        )
        return [good, bad]

    def export_results(self, results, out_dir, *, prefix):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.exported_prefixes.append(prefix)
        (out_dir / f"{prefix}_all.json").write_text("[]", encoding="utf-8")


def test_run_one_preserves_all_rows_and_reports_failure(monkeypatch, tmp_path):
    runner = _RecordingRunner()
    runner.exported_prefixes = []
    monkeypatch.setattr(pipeline_mod, "AblationRunner", lambda: runner)

    result = ParallelPipeline._run_one(
        function_path="/proj/hjson_decode.cpp::Hjson::_readMLString(Parser*)",
        out_dir=str(tmp_path),
        variants=["none"],
        repeat=1,
    )

    assert isinstance(result, FunctionRunResult)
    assert len(result.rows) == 2, "success and failure rows must both be retained"
    assert {row["run_id"] for row in result.rows} == {"good", "bad"}
    expected_name = _safe_name("/proj/hjson_decode.cpp::Hjson::_readMLString(Parser*)")
    assert all(row["function_name"] == expected_name for row in result.rows)
    assert result.failed is True
    assert any("bad" in failure and "kaboom" in failure for failure in result.failures)
    # Per-function artifacts are written even though a variant failed.
    assert runner.exported_prefixes == [expected_name]


def test_coerce_worker_result_accepts_legacy_row_list():
    legacy = [_row("f")]
    coerced = _coerce_worker_result(legacy)
    assert isinstance(coerced, FunctionRunResult)
    assert coerced.rows == legacy
    assert coerced.failed is False

    with pytest.raises(TypeError):
        _coerce_worker_result(object())


# ---------------------------------------------------------------------------
# Pipeline-level: partial failures still write the combined summary first.
# ---------------------------------------------------------------------------


class _ImmediateFuture:
    def __init__(self, *, value=None, exc=None):
        self._value = value
        self._exc = exc

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._value


class _ImmediateExecutor:
    """Synchronous stand-in for ProcessPoolExecutor (keeps tests in-process)."""

    def __init__(self, max_workers=None):
        self._futures = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, fn, **kwargs):
        try:
            return _ImmediateFuture(value=fn(**kwargs))
        except Exception as exc:  # pragma: no cover - exercised via failure test
            return _ImmediateFuture(exc=exc)


@pytest.fixture
def synchronous_pool(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "ProcessPoolExecutor", _ImmediateExecutor)
    monkeypatch.setattr(
        pipeline_mod, "as_completed", lambda futures: list(futures)
    )


def _pipeline(tmp_path: Path) -> ParallelPipeline:
    paths_file = tmp_path / "paths.txt"
    paths_file.write_text("a::f()\nb::g()\n", encoding="utf-8")
    return ParallelPipeline(
        paths_file=paths_file,
        out_dir=tmp_path / "out",
        variants=None,
        repeat=1,
        max_workers=2,
        console=_console(),
    )


def test_run_writes_summary_then_raises_on_partial_function_failure(
    monkeypatch, synchronous_pool, tmp_path
):
    def fake_run_one(*, function_path, out_dir, variants, repeat):
        name = _safe_name(function_path)
        if function_path.startswith("b::"):
            return FunctionRunResult(
                function_path=function_path,
                rows=[_row(name, run_id="failed")],
                failures=["run-failed: boom"],
            )
        return FunctionRunResult(
            function_path=function_path,
            rows=[_row(name, run_id="ok")],
        )

    monkeypatch.setattr(ParallelPipeline, "_run_one", staticmethod(fake_run_one))

    pipeline = _pipeline(tmp_path)
    with pytest.raises(RuntimeError, match="partial results written"):
        pipeline.run()

    summary = pipeline.out_dir / "pipeline_summary.csv"
    assert summary.exists(), "combined summary must be written before failing"
    rows = _read_summary(summary)
    assert len(rows) == 2, "every row (success + failure) must be preserved"
    assert {row["run_id"] for row in rows} == {"ok", "failed"}


def test_run_writes_summary_then_raises_on_partial_treatment_failure(
    monkeypatch, synchronous_pool, tmp_path
):
    def fake_run_one(*, function_path, out_dir, variants, repeat):
        name = _safe_name(function_path)
        # One function fails on a single treatment but keeps its good row.
        if function_path.startswith("a::"):
            return FunctionRunResult(
                function_path=function_path,
                rows=[
                    _row(name, variant="none", run_id="good"),
                    _row(name, variant="reasoning", run_id="bad_variant"),
                ],
                failures=["bad_variant: treatment blew up"],
            )
        return FunctionRunResult(
            function_path=function_path,
            rows=[_row(name, variant="none", run_id="ok")],
        )

    monkeypatch.setattr(ParallelPipeline, "_run_one", staticmethod(fake_run_one))

    pipeline = _pipeline(tmp_path)
    with pytest.raises(RuntimeError, match="partial results written"):
        pipeline.run()

    rows = _read_summary(pipeline.out_dir / "pipeline_summary.csv")
    assert {row["run_id"] for row in rows} == {"good", "bad_variant", "ok"}


def test_run_returns_summary_path_when_all_succeed(
    monkeypatch, synchronous_pool, tmp_path
):
    def fake_run_one(*, function_path, out_dir, variants, repeat):
        return FunctionRunResult(
            function_path=function_path,
            rows=[_row(_safe_name(function_path), run_id="ok")],
        )

    monkeypatch.setattr(ParallelPipeline, "_run_one", staticmethod(fake_run_one))

    pipeline = _pipeline(tmp_path)
    summary = pipeline.run()
    assert summary == pipeline.out_dir / "pipeline_summary.csv"
    assert summary.exists()


def test_run_records_worker_exceptions_and_still_writes_summary(
    monkeypatch, synchronous_pool, tmp_path
):
    def fake_run_one(*, function_path, out_dir, variants, repeat):
        if function_path.startswith("b::"):
            raise ValueError("worker exploded")
        return FunctionRunResult(
            function_path=function_path,
            rows=[_row(_safe_name(function_path), run_id="ok")],
        )

    monkeypatch.setattr(ParallelPipeline, "_run_one", staticmethod(fake_run_one))

    pipeline = _pipeline(tmp_path)
    with pytest.raises(RuntimeError, match="worker exploded"):
        pipeline.run()

    rows = _read_summary(pipeline.out_dir / "pipeline_summary.csv")
    assert {row["run_id"] for row in rows} == {"ok"}
