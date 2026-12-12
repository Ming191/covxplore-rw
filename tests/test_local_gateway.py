"""OpenAI-compatible endpoints that ignore strict JSON Schema."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from covxplore.config import Settings
from covxplore.llm import build_llm
from covxplore.reasoning.strategies import DirectStrategy, ReasoningInput, _json_object


def test_fenced_candidate_object_is_validated_as_batch():
    class Gateway:
        def invoke(self, messages, **kwargs):
            assert "response_format" not in kwargs
            fenced = (
                chr(96) * 3
                + "json"
                + chr(10)
                + '{"candidates":[{"test_name":"a","test_body_lines":["f();"]}]}'
                + chr(10)
                + chr(96) * 3
            )
            return AIMessage(content=fenced)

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
        calls = 0

        def invoke(self, messages, **kwargs):
            self.calls += 1
            assert "response_format" not in kwargs
            return AIMessage(
                content="{bad json" if self.calls == 1 else valid,
                usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            )

    gateway = Gateway()
    strategy = DirectStrategy(gateway)
    # First request fails; second supplies strict valid JSON.
    result = strategy._json_call("test prompt", GeneratedTestBatchResult)
    assert gateway.calls == 2
    assert result.candidates[0].test_name == "ok"
    assert (strategy.usage.prompt, strategy.usage.completion) == (20, 10)


def test_non_json_gibberish_is_not_treated_as_valid_candidates():
    with pytest.raises((ValueError, TypeError)):
        _json_object("not a JSON object, just text")


def test_local_gateway_uses_provider_defaults(monkeypatch):
    settings = Settings(
        _env_file=None, llm_provider="local", local_api_key="", local_base_url="http://local.test/v1",
    )
    monkeypatch.setattr("covxplore.config._settings", settings)
    llm = build_llm()

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert "Authorization" not in request.headers
        assert not {"max_tokens", "max_completion_tokens", "thinking_budget", "response_format"} & body.keys()
        content = json.dumps({"candidates": [{
            "test_name": "valid_identifier",
            "test_body_lines": ['std::stringstream input("key:");', "jsonxx::String v;"],
        }]})
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 0, "model": "local-model",
            "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(llm.root_client, "_client", http)
        strategy = DirectStrategy(llm)
        batch = strategy.generate_batch(ReasoningInput(system_prompt="system", task_prompt="task"))
    assert (strategy.usage.prompt, strategy.usage.completion) == (10, 20)
    assert batch.candidates[0].test_body == 'std::stringstream input("key:");\njsonxx::String v;'


def test_deepseek_uses_gateway_model_id_without_routing_prefix(monkeypatch):
    settings = Settings(
        _env_file=None, llm_provider="deepseek", deepseek_api_key="test-key",
        deepseek_base_url="https://openrouter.ai/api/v1",
        deepseek_model="openrouter/deepseek/deepseek-v4-pro",
    )
    monkeypatch.setattr("covxplore.config._settings", settings)
    llm = build_llm()

    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "deepseek/deepseek-v4-pro"
        assert not {"max_tokens", "max_completion_tokens", "seed", "thinking"} & body.keys()
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 0,
            "model": "deepseek/deepseek-v4-pro",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(llm.root_client, "_client", http)
        assert llm.invoke("test").content == "ok"
