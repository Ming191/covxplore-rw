from __future__ import annotations

import csv
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console

from covxplore.ablation import AblationRunner
from covxplore.experiment import flat_row

# Stop reasons that mark a run as failed while still producing a usable row.
_FAILED_STOP_REASONS = frozenset({"error", "guardrail_incomplete"})


@dataclass
class FunctionRunResult:
    """Compact, picklable outcome of one worker (one function's ablation matrix).

    ``rows`` always contains every flat row produced for the function, including
    rows for runs that stopped in error, so the parent process can persist a
    complete ``pipeline_summary.csv`` before surfacing failures. ``failures``
    lists a human-readable identifier per failed run; ``failed`` is True when it
    is non-empty.
    """

    function_path: str
    rows: list[dict] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return bool(self.failures)


def parse_function_paths(paths_file: Path) -> list[str]:
    """
    Read a paths file and return non-comment, non-empty lines.

    Lines starting with ``#`` and blank lines are ignored.
    Raises ``FileNotFoundError`` if the file does not exist, and
    ``ValueError`` if no valid paths are found.
    """
    lines = paths_file.read_text(encoding="utf-8").splitlines()
    paths = [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#")
    ]
    if not paths:
        raise ValueError(f"No function paths found in {paths_file}")
    return paths


def _safe_name(function_path: str) -> str:
    """
    Derive a filesystem-safe subdirectory name from a function path.

    Takes the last two ``/``-delimited segments (e.g. ``hjson_decode.cpp``
    and ``Hjson::_readMLString(Parser*)``), sanitizes each, and joins with
    ``__``.  Truncated to 80 characters.
    """
    parts = function_path.rstrip("/").split("/")
    segments = parts[-2:] if len(parts) >= 2 else parts[-1:]
    sanitized = [re.sub(r"[^A-Za-z0-9_-]+", "_", seg).strip("_") for seg in segments]
    name = "__".join(sanitized)
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:80]


class ParallelPipeline:
    """
    Runs ablation for every function in ``paths_file`` using a thread pool.

    Each function is processed in its own process to isolate run state.
    Results are written to per-function
    subdirectories under ``out_dir``, and a combined ``pipeline_summary.csv``
    is written to ``out_dir`` when all threads finish.
    """

    def __init__(
        self,
        paths_file: Path,
        out_dir: Path,
        variants: list[str] | None = None,
        repeat: int | None = None,
        max_workers: int = 3,
        console: Console | None = None,
    ):
        self.paths_file = paths_file
        self.out_dir = out_dir
        self.variants = variants
        self.repeat = repeat
        self.max_workers = max_workers
        self._console = console or Console()

    def run(self) -> Path:
        """Execute the parallel pipeline and return the path to the combined CSV."""
        function_paths = parse_function_paths(self.paths_file)

        self._console.rule(
            f"[bold]Pipeline: {len(function_paths)} functions, "
            f"max_workers={self.max_workers}[/]"
        )
        for fp in function_paths:
            self._console.print(f"  • {fp}")

        self.out_dir.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict] = []
        failures: list[str] = []

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_path = {
                executor.submit(
                    ParallelPipeline._run_one,
                    function_path=fp,
                    out_dir=str(self.out_dir),
                    variants=self.variants,
                    repeat=self.repeat,
                ): fp
                for fp in function_paths
            }
            for future in as_completed(future_to_path):
                fp = future_to_path[future]
                try:
                    result = _coerce_worker_result(future.result())
                except Exception as exc:
                    failures.append(f"{fp}: {exc}")
                    self._console.print(f"[red][error][/] {fp}: {exc}")
                    continue
                # Keep every row (success and failure) so the combined summary
                # is complete even when some runs fail.
                all_rows.extend(result.rows)
                if result.failed:
                    failures.extend(f"{fp}: {failure}" for failure in result.failures)
                    self._console.print(
                        f"[red][error][/] {fp}: {'; '.join(result.failures)}"
                    )
                else:
                    self._console.print(f"[green][done][/] {fp}")

        # Always persist detailed artifacts + the combined summary before
        # reporting the failure, so a non-zero exit never discards results.
        summary_path = _write_pipeline_summary_rows(all_rows, self.out_dir)
        self._console.rule(f"[bold green]Pipeline complete[/]")
        self._console.print(f"Combined summary: {summary_path}")

        if failures:
            raise RuntimeError(
                f"Pipeline failed for {len(failures)} run(s); "
                f"partial results written to {summary_path}. Failures: {failures}"
            )
        return summary_path

    @staticmethod
    def _run_one(
        *,
        function_path: str,
        out_dir: str,
        variants: list[str] | None,
        repeat: int | None,
    ) -> FunctionRunResult:
        """Process worker: run ablation for one function and return its rows.

        Failures are reported through :class:`FunctionRunResult` rather than
        raised, so the parent can still write every successful row to the
        combined summary before surfacing the error.
        """
        out_root = Path(out_dir)
        func_name = _safe_name(function_path)
        func_out = out_root / func_name
        func_out.mkdir(parents=True, exist_ok=True)

        runner = AblationRunner()
        results = runner.run_matrix(
            function_path=function_path,
            variants=variants,
            repeat=repeat,
        )
        runner.export_results(results, func_out, prefix=func_name)

        rows: list[dict] = []
        failures: list[str] = []
        for r in results:
            row = flat_row(r)
            row["function_name"] = _safe_name(r.config.function_path)
            rows.append(row)
            if r.stop_reason in _FAILED_STOP_REASONS:
                failures.append(f"{r.config.run_id}: {r.error_message or r.stop_reason}")
        return FunctionRunResult(
            function_path=function_path, rows=rows, failures=failures
        )


def _coerce_worker_result(value: object) -> FunctionRunResult:
    """Normalise a worker return value.

    Accepts a :class:`FunctionRunResult`, and tolerates a legacy ``list[dict]``
    of rows from a monkeypatched ``_run_one`` (treated as an all-success run).
    """
    if isinstance(value, FunctionRunResult):
        return value
    if isinstance(value, list):
        return FunctionRunResult(function_path="", rows=value)
    raise TypeError(f"Unexpected worker result type: {type(value)!r}")


def _write_pipeline_summary_rows(
    rows: list[dict],
    out_dir: Path,
) -> Path:
    """Write a combined flat CSV for all function/variant runs."""

    rows.sort(key=lambda r: (r["function_name"], r["prompt_variant"], r["run_id"]))

    csv_path = out_dir / "pipeline_summary.csv"

    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        if not df.empty and "function_name" in df.columns:
            cols = ["function_name"] + [c for c in df.columns if c != "function_name"]
            df = df[cols]
        df.to_csv(csv_path, index=False)
    except ImportError:
        # Derive headers from actual data rather than a brittle hardcoded list.
        fieldnames = list(rows[0].keys()) if rows else []
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return csv_path
