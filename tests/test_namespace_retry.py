"""Deterministic namespace recovery from compiler diagnostics, not LLM guesses."""

from covxplore.agents.schemas import GenerateTestAction
from covxplore.api_client import ExecuteResult
from covxplore.tools.execute_testcase import _qualify_suggested_cpp_type, execute_batch
from covxplore.types import TestSuite


DIAGNOSTIC = (
    "test_driver.cpp:243:1: error: 'String' was not declared in this scope; "
    "did you mean 'jsonxx::String'?"
)


def test_qualify_only_unqualified_type_declaration():
    source = (
        'String value; std::stringstream input("String value;"); '
        'jsonxx::String existing; jsonxx::parse_identifier(input,value);'
    )
    fixed = _qualify_suggested_cpp_type(source, DIAGNOSTIC)
    assert fixed.startswith("jsonxx::String value;")
    assert '"String value;"' in fixed
    assert "jsonxx::String existing;" in fixed
    assert "jsonxx::jsonxx::String" not in fixed


def test_does_not_guess_type_without_compiler_suggestion():
    source = 'String value; std::stringstream input("key:");'
    assert _qualify_suggested_cpp_type(source, "") == source
    assert _qualify_suggested_cpp_type(
        source, "error: 'String' was not declared; no suggestion"
    ) == source
    assert _qualify_suggested_cpp_type(
        source, "error: 'String' was not declared in this scope; did you mean 'std::string'?"
    ) == source


def test_recompile_once_after_namespace_repair_records_corrected_body():
    class FakeExecutor:
        def __init__(self):
            self.calls = []

        def execute(self, function_path, test_body, test_name=None):
            self.calls.append((function_path, test_body, test_name))
            if len(self.calls) == 1:
                return ExecuteResult(raw={
                    "testName": test_name,
                    "status": "COMPILE_ERROR",
                    "executeLog": DIAGNOSTIC,
                })
            return ExecuteResult(raw={
                "testName": test_name,
                "status": "PASSED",
                "executeLog": None,
                "statementCoverage": {"visited": 1, "total": 1},
                "branchCoverage": {"visited": 1, "total": 2},
            })

    fake = FakeExecutor()
    suite = TestSuite("function")
    candidate = GenerateTestAction(
        test_name="ns_retry",
        test_body='String value; std::stringstream input("key:"); jsonxx::parse_identifier(input,value);',
    )
    execute_batch(suite, [candidate], executor=fake, min_suite_size=1)
    (result,) = suite.tests
    assert len(fake.calls) == 2
    assert result.status == "PASSED"
    assert result.test_body.startswith("jsonxx::String value;")
    assert "AUTO_REPAIR_NAMESPACE_QUALIFICATION" in result.execute_log


def test_namespace_repair_is_bounded_to_single_retry():
    class AlwaysFails:
        calls = 0
        def execute(self, path, body, name=None):
            self.calls += 1
            return ExecuteResult(raw={
                "testName": name, "status": "COMPILE_ERROR", "executeLog": DIAGNOSTIC
            })

    fake = AlwaysFails()
    suite = TestSuite("function")
    candidate = GenerateTestAction(test_name='retry_bounded', test_body='String value;')
    execute_batch(suite, [candidate], executor=fake, min_suite_size=1)
    (result,) = suite.tests
    assert fake.calls == 2
    assert result.status == "COMPILE_ERROR"
