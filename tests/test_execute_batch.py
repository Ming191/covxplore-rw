from covxplore.api_client import AkaUTError, ExecuteResult
from covxplore.status import TestStatus
from covxplore.tools import execute_batch
from covxplore.types import TestSuite


class _FakeExecutor:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def execute(self, absolute_path, test_body, test_name=None):
        self.calls.append((absolute_path, test_body, test_name))
        if self.error is not None:
            raise self.error
        return self.response or ExecuteResult(raw={"testName": test_name, "status": "PASSED"})


def test_batch_executes_and_keeps_contract_errors():
    suite = TestSuite("/x.cpp::f()")
    executor = _FakeExecutor()
    outcome = execute_batch(suite, [
        {"test_body": "f(1);", "test_name": "good"},
        {"test_body": "```cpp\nf();\n```", "test_name": "bad"},
    ], executor=executor, min_suite_size=1)
    assert executor.calls == [("/x.cpp::f()", "f(1);", "good")]
    assert "Accepted:" in outcome.feedback
    assert [test.status for test in suite.tests] == [
        TestStatus.PASSED.value, TestStatus.COMPILE_ERROR.value,
    ]


def test_batch_reports_failed_logs():
    executor = _FakeExecutor(response=ExecuteResult(
        raw={"testName": "bad", "status": "FAILED", "executeLog": "stderr"},
    ))
    outcome = execute_batch(
        TestSuite("/x.cpp::f()"), [{"test_body": "bad();", "test_name": "bad"}],
        executor=executor, min_suite_size=1,
    )
    assert "--- bad | FAILED ---" in outcome.feedback
    assert "stderr" in outcome.feedback


def test_batch_classifies_compile_error():
    suite = TestSuite("/x.cpp::f()")
    outcome = execute_batch(
        suite, [{"test_body": "bad();", "test_name": "bad"}],
        executor=_FakeExecutor(error=AkaUTError("ld: cannot find ./test.cpp.out")),
        min_suite_size=1,
    )
    assert suite.tests[0].status == TestStatus.COMPILE_ERROR.value
    assert "--- bad | COMPILE_ERROR ---" in outcome.feedback
