from __future__ import annotations

from dataclasses import dataclass, field

from covxplore.status import TestStatus
from covxplore.types import TestSuite


@dataclass
class TokenTotals:
    prompt: int = 0
    completion: int = 0

    @property
    def total(self) -> int:
        return self.prompt + self.completion

    def add(self, other: TokenTotals) -> None:
        self.prompt += other.prompt
        self.completion += other.completion


@dataclass
class TokenLedger:
    totals: TokenTotals = field(default_factory=TokenTotals)

    def finalize_suite(self, suite: TestSuite) -> TokenTotals:
        reconcile_suite_tokens(suite, self.totals)
        return self.totals


def reconcile_suite_tokens(suite: TestSuite, totals: TokenTotals) -> None:
    if suite.total_input_tokens > 0 or suite.total_output_tokens > 0 or totals.total == 0:
        return
    eligible = [
        test
        for test in suite.tests
        if test.status in {TestStatus.PASSED.value, TestStatus.RUNTIME_ERROR.value}
    ]
    if not eligible:
        return

    base_in, rem_in = divmod(totals.prompt, len(eligible))
    base_out, rem_out = divmod(totals.completion, len(eligible))
    for index, test in enumerate(eligible):
        test.token_input = base_in + (rem_in if index == len(eligible) - 1 else 0)
        test.token_output = base_out + (rem_out if index == len(eligible) - 1 else 0)
