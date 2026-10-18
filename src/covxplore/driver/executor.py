from __future__ import annotations

from typing import Protocol, runtime_checkable
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir

from filelock import FileLock
from covxplore.config import get_settings

from covxplore.api_client import AkaUTClient, ExecuteResult


@runtime_checkable
class TestCaseExecutor(Protocol):
    """Backend that compiles/runs a generated test body."""

    def execute(
        self,
        absolute_path: str,
        test_body: str,
        test_name: str | None = None,
    ) -> ExecuteResult:
        ...


class AkaUTExecutor:
    """Current executor: delegate execution to AkaUT REST API."""

    def execute(
        self,
        absolute_path: str,
        test_body: str,
        test_name: str | None = None,
    ) -> ExecuteResult:
        # AkaUT is a stateful singleton. Multiple Covxplore worker processes
        # must not instrument/compile/execute through this server concurrently.
        cfg = get_settings()
        url = cfg.akaut_base_url.rstrip("/").lower()
        digest = sha256(url.encode("utf-8")).hexdigest()[:16]
        lock_path = Path(gettempdir()) / f"covxplore-akaut-{digest}.lock"
        with FileLock(str(lock_path), timeout=1800):
            with AkaUTClient() as client:
                return client.execute_testcase(absolute_path, test_body, test_name)
