"""OpenAI-compatible endpoints that ignore strict JSON Schema."""

import pytest

from covxplore.reasoning.strategies import _json_object, DirectStrategy, ReasoningInput
from covxplore.llm import LocalProvider
from covxplore.config import Settings
from covxplore.structured_llm import OpenAICompatibleStructuredLLM


def test_markdown_fenced_candidate_array_is_validated_as_batch():
    class Gateway:
        native_structured_output = False

        def call(self, messages, response_model=None):
            assert response_model is None
            return chr(96) * 3 + 'json' + chr(10) + '[{"test_name":"a","test_body":"f();"}]' + chr(10) + '' + chr(96) * 3

    batch = DirectStrategy(Gateway()).generate_batch(
        ReasoningInput(system_prompt="system", task_prompt="task", disable_agentic_context=True)
    )
    assert [candidate.test_name for candidate in batch.candidates] == ["a"]


def test_gateway_defaults_to_non_strict_json_schema():
    config = Settings(_env_file=None, llm_provider="local", local_base_url="http://localhost:8000/v1")
    client = LocalProvider().build(config)
    try:
        assert isinstance(client, OpenAICompatibleStructuredLLM)
        assert client.native_structured_output is False
    finally:
        client._http.close()


def test_fenced_candidate_array_cannot_bypass_validation():
    from covxplore.agents.schemas import GenerateTestBatchAction

    payload = _json_object(chr(96) * 3 + 'json' + chr(10) + '[{"test_body":""}]' + chr(10) + '' + chr(96) * 3)
    with pytest.raises(ValueError):
        GenerateTestBatchAction.model_validate_json(payload)


def test_malformed_json_and_cpp_escape_are_rejected_without_rewriting():
    from covxplore.reasoning.schemas import PathGuidedResult
    from covxplore.reasoning.strategies import _parse_json_response

    # The invalid JSON escape must be rejected, not silently transformed into
    # different C++ source by a permissive repair library.
    malformed = r'{"candidates":[{"path_id":"p1","test_name":"x","test_body":"R"(a\q)";"}]}'
    with pytest.raises((ValueError, TypeError)):
        _parse_json_response(malformed, PathGuidedResult)


def test_recovery_preserves_strict_schema_validation():
    from pydantic import ValidationError
    from covxplore.reasoning.schemas import PathGuidedResult
    from covxplore.reasoning.strategies import _parse_json_response

    invalid_but_well_formed = (
        '{"candidates":[{"path_id":"p1","test_name":"foo",'
        '"unexpected":"not allowed"}]}'
    )
    with pytest.raises(ValidationError):
        _parse_json_response(invalid_but_well_formed, PathGuidedResult)

    invalid_and_malformed = (
        '{"candidates":[{"path_id":"p1","unexpected":"not allowed",}]}'
    )
    with pytest.raises(ValidationError):
        _parse_json_response(invalid_and_malformed, PathGuidedResult)


def test_strategy_retries_after_malformed_json():
    from covxplore.reasoning.schemas import PathGuidedResult
    valid = '{"candidates":[{"path_id":"p1","test_name":"ok","test_body":"int x = 1;"}]}'
    class Gateway:
        native_structured_output = False
        calls = 0

        def call(self, messages, response_model=None):
            self.calls += 1
            assert response_model is None
            return "{bad json" if self.calls == 1 else valid

    gateway = Gateway()
    strategy = DirectStrategy(gateway)
    # First request fails; second supplies strict valid JSON.
    result = strategy._json_call("test prompt", PathGuidedResult)
    assert gateway.calls == 2
    assert result.candidates[0].test_name == "ok"


def test_non_json_gibberish_is_not_treated_as_valid_candidates():
    from covxplore.reasoning.schemas import PathGuidedResult
    from covxplore.reasoning.strategies import _parse_json_response

    with pytest.raises((ValueError, TypeError)):
        _parse_json_response("not a JSON object, just text", PathGuidedResult)



def test_native_json_schema_uses_plain_cpp_not_encoded_placeholders():
    from covxplore.agents.schemas import GenerateTestBatchAction
    from covxplore.reasoning.schemas import EncodedTestBatchResult

    class Gateway:
        native_structured_output = True
        encode_test_bodies = False
        def call(self, messages, response_model=None):
            assert response_model is GenerateTestBatchAction
            assert "__DQ__" not in messages[1]["content"]
            return response_model.model_validate({
                "candidates": [{
                    "test_name": "valid_identifier",
                    "test_body": 'std::stringstream input("key:"); jsonxx::String v; jsonxx::parse_identifier(input,v);'
                }]
            })

    batch = DirectStrategy(Gateway()).generate_batch(
        ReasoningInput(system_prompt="system", task_prompt="task", disable_agentic_context=True)
    )
    assert len(batch.candidates) == 1
    assert 'std::stringstream input("key:");' in batch.candidates[0].test_body
    assert "__DQ__" not in batch.candidates[0].test_body


def test_legacy_encoded_cpp_remains_explicit_opt_in():
    from covxplore.reasoning.schemas import EncodedTestBatchResult

    class Gateway:
        native_structured_output = True
        encode_test_bodies = True
        def call(self, messages, response_model=None):
            assert response_model is EncodedTestBatchResult
            return response_model.model_validate({
                "candidates": [{
                    "test_name": "legacy",
                    "test_body_encoded": "std::stringstream input(__DQ__key:__DQ__);"
                }]
            })

    batch = DirectStrategy(Gateway()).generate_batch(
        ReasoningInput(system_prompt="system", task_prompt="task", disable_agentic_context=True)
    )
    assert batch.candidates[0].test_body == 'std::stringstream input("key:");'


def test_local_provider_plain_cpp_native_schema_default():
    config = Settings(
        _env_file=None,
        llm_provider="local",
        local_base_url="http://127.0.0.1:18000/v1",
        local_native_structured_output=True,
    )
    client = LocalProvider().build(config)
    try:
        assert client.native_structured_output is True
        assert client.encode_test_bodies is False
    finally:
        client._http.close()
