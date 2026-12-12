from covxplore.generation.tokens import TokenLedger, TokenTotals, reconcile_suite_tokens
from covxplore.types import TestResult, TestSuite


def _result(name, status="PASSED", in_tokens=0, out_tokens=0):
    return TestResult(
        test_name=name,
        test_body="void test() {}",
        status=status,
        token_input=in_tokens,
        token_output=out_tokens,
    )


def test_finalize_uses_model_usage():
    suite = TestSuite(function_path="f")
    suite.tests = [_result("pass")]
    ledger = TokenLedger()
    ledger.totals.add(TokenTotals(1, 2))
    ledger.totals.add(TokenTotals(3, 4))
    assert ledger.finalize_suite(suite) == TokenTotals(prompt=4, completion=6)
    assert (suite.tests[0].token_input, suite.tests[0].token_output) == (4, 6)


def test_reconcile_suite_tokens_distributes_to_eligible_statuses_with_remainder():
    suite = TestSuite(function_path="f")
    suite.tests = [
        _result("pass", "PASSED"),
        _result("compile", "COMPILE_ERROR"),
        _result("runtime", "RUNTIME_ERROR"),
    ]
    reconcile_suite_tokens(suite, TokenTotals(prompt=5, completion=7))
    assert [(test.token_input, test.token_output) for test in suite.tests] == [
        (2, 3),
        (0, 0),
        (3, 4),
    ]


def test_reconcile_does_not_overwrite_existing_totals():
    suite = TestSuite(function_path="f")
    suite.tests = [_result("pass", in_tokens=1)]
    reconcile_suite_tokens(suite, TokenTotals(prompt=10, completion=20))
    assert suite.tests[0].token_input == 1
