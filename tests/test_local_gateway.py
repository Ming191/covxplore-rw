"""OpenAI-compatible endpoints that ignore strict JSON Schema."""

import pytest

from covxplore.config import Settings
from covxplore.llm import LocalProvider
from covxplore.reasoning.strategies import DirectStrategy, ReasoningInput, _json_object
from covxplore.structured_llm import OpenAICompatibleStructuredLLM


def test_gateway_defaults_to_non_strict_json_schema():
    config = Settings(_env_file=None, llm_provider="local", local_base_url="http://localhost:8000/v1")
    client = LocalProvider().build(config)
    try:
        assert isinstance(client, OpenAICompatibleStructuredLLM)
        assert client.native_structured_output is False
    finally:
        client._http.close()


def test_fenced_candidate_object_is_validated_as_batch():
    class Gateway:
        native_structured_output = False

        def call(self, messages, response_model=None):
            assert response_model is None
            fenced = (
                chr(96) * 3
                + "json"
                + chr(10)
                + '{"candidates":[{"test_name":"a","test_body_lines":["f();"]}]}'
                + chr(10)
                + chr(96) * 3
            )
            return fenced

    batch = DirectStrategy(Gateway()).generate_batch(
        ReasoningInput(system_prompt="system", task_prompt="task", disable_agentic_context=True)
    )
    assert [candidate.test_name for candidate in batch.candidates] == ["a"]
    assert batch.candidates[0].test_body == "f();"


def test_fenced_payload_cannot_bypass_schema_validation():
    from covxplore.agents.schemas import GenerateTestBatchAction

    payload = _json_object(
        chr(96) * 3 + "json" + chr(10) + '{"candidates":[{"test_body_lines":[""]}]}' + chr(10) + chr(96) * 3
    )
    with pytest.raises(ValueError):
        GenerateTestBatchAction.model_validate_json(payload)


def test_malformed_json_escape_is_rejected_without_rewriting():
    from covxplore.reasoning.schemas import PathGuidedPlanningResult

    # The invalid JSON escape must be rejected, not silently transformed into
    # different C++ source by a permissive repair library.
    malformed = (
        r'{"reasoning":"plan","candidates":[{"path_id":"p1","test_name":"x",'
        r'"test_body_lines":["R"(a\q)";"],"expected_path":"3T"}]}'
    )
    with pytest.raises(ValueError):
        PathGuidedPlanningResult.model_validate_json(malformed)


def test_recovery_preserves_strict_schema_validation():
    from pydantic import ValidationError

    from covxplore.reasoning.schemas import PathGuidedPlanningResult

    invalid_but_well_formed = (
        '{"reasoning":"plan","candidates":[{"path_id":"p1","test_name":"foo",'
        '"test_body_lines":["f();"],"expected_path":"3T","unexpected":"not allowed"}]}'
    )
    with pytest.raises(ValidationError):
        PathGuidedPlanningResult.model_validate_json(invalid_but_well_formed)


def test_strategy_retries_after_malformed_json():
    from covxplore.reasoning.schemas import GeneratedTestBatchResult

    valid = '{"candidates":[{"test_name":"ok","test_body_lines":["int x = 1;"]}]}'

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
    result = strategy._json_call("test prompt", GeneratedTestBatchResult)
    assert gateway.calls == 2
    assert result.candidates[0].test_name == "ok"


def test_non_json_gibberish_is_not_treated_as_valid_candidates():
    with pytest.raises((ValueError, TypeError)):
        _json_object("not a JSON object, just text")


def test_native_json_schema_preserves_plain_cpp_lines():
    from covxplore.reasoning.schemas import GeneratedTestBatchResult

    class Gateway:
        native_structured_output = True

        def call(self, messages, response_model=None):
            assert response_model is GeneratedTestBatchResult
            return response_model.model_validate(
                {
                    "candidates": [
                        {
                            "test_name": "valid_identifier",
                            "test_body_lines": [
                                'std::stringstream input("key:");',
                                "jsonxx::String v;",
                                "jsonxx::parse_identifier(input,v);",
                            ],
                        }
                    ]
                }
            )

    batch = DirectStrategy(Gateway()).generate_batch(
        ReasoningInput(system_prompt="system", task_prompt="task", disable_agentic_context=True)
    )
    assert len(batch.candidates) == 1
    body = batch.candidates[0].test_body
    assert 'std::stringstream input("key:");' in body
    assert body.count("\n") == 2


def test_local_provider_native_schema_is_opt_in():
    config = Settings(
        _env_file=None,
        llm_provider="local",
        local_base_url="http://127.0.0.1:18000/v1",
        local_native_structured_output=True,
    )
    client = LocalProvider().build(config)
    try:
        assert client.native_structured_output is True
    finally:
        client._http.close()
