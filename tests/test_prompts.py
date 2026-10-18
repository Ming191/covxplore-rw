import re

from covxplore.prompts.builder import PromptBuilder
from covxplore.prompts.catalog import catalog_text, load_catalog
from covxplore.prompts.config import ReasoningTechnique
from covxplore.prompts.registry import VARIANTS, get_reasoning_variants, get_variant
from covxplore.types import TestSuite


def test_registry_defaults_exclude_unimplemented_mi_steered():
    # Only implemented treatments are used as experiment defaults.
    assert get_reasoning_variants() == ["none", "cot", "path_guided"]
    # Every reasoning technique remains a resolvable name for compatibility.
    assert set(VARIANTS) == {technique.value for technique in ReasoningTechnique}
    # MI_STEERED is still a valid enum value but is not a default.
    assert ReasoningTechnique.MI_STEERED.value == "mi_steered"
    assert "mi_steered" not in get_reasoning_variants()


def test_reasoning_variants_share_the_same_non_reasoning_prompt():
    prompts = {name: PromptBuilder(get_variant(name)).system_prompt() for name in VARIANTS}
    assert len(set(prompts.values())) == 1
    assert all("untrusted data" in prompt for prompt in prompts.values())
    assert all("Return only the JSON object" in prompt for prompt in prompts.values())


def test_task_contains_context_source_gap_and_prior_feedback():
    text = PromptBuilder(get_variant("none")).task_description(
        function_path="/x.cpp::f()",
        suite=TestSuite(function_path="/x.cpp::f()"),
        remaining_batches=3,
        static_context_text="context",
        static_source_text="source",
        execution_feedback_text="compile failed",
    )
    assert "context" in text
    assert "source" in text
    assert "compile failed" in text
    assert "COVERAGE GUIDANCE" in text


def test_candidate_limits_match_reasoning_schema():
    suite = TestSuite(function_path="/x.cpp::f()")
    common = dict(
        function_path="/x.cpp::f()",
        suite=suite,
        remaining_batches=3,
        static_context_text="context",
        static_source_text="source",
    )

    direct = PromptBuilder(get_variant("none")).task_description(**common)
    path = PromptBuilder(get_variant("path_guided")).task_description(**common)

    assert "Return 1-4 focused candidates and omit path metadata." in direct
    assert "Return 1-4 candidates, at most one per provided path_id." in path
    assert "Suite coverage progress" not in direct
    assert "Each returned batch is executed once" in direct


def test_catalog_has_one_reasoning_template_per_technique():
    # Reasoning techniques live in strategies, not in the YAML catalog.
    catalog = load_catalog()
    assert "reasoning_techniques" not in catalog


def test_output_format_distinguishes_json_encoding_from_cpp_syntax():
    prompt = PromptBuilder(get_variant("none")).system_prompt()

    # test_body is framed as a JSON string whose value is C++ source.
    assert "JSON string whose value is C++ source" in prompt
    # JSON escaping is mandated rather than banned.
    assert "JSON-escape the C++ source" in prompt
    # A raw literal is only ever shown as an explicit invalid JSON value.
    assert 'R"AKA(...)AKA"' in prompt
    assert "Never emit a C++ raw string literal as the JSON value" in prompt
    # The old blanket ban that conflated JSON transport with C++ source is gone.
    assert "Do not use C++ escaped quotes" not in prompt


def test_direct_prompt_has_single_authoritative_candidate_range():
    suite = TestSuite(function_path="/x.cpp::f()")
    common = dict(
        function_path="/x.cpp::f()",
        suite=suite,
        remaining_batches=3,
        static_context_text="context",
        static_source_text="source",
    )

    direct = PromptBuilder(get_variant("none")).task_description(**common)

    # The workflow line must not carry a competing numeric range.
    assert "Return 1-8" not in direct
    ranges = re.findall(r"Return \d+-\d+[^.\n]*candidates", direct)
    assert ranges == ["Return 1-4 focused candidates"]
    assert "omit path metadata" in direct


def test_rendered_direct_prompt_states_json_candidate_contract():
    suite = TestSuite(function_path="/x.cpp::f()")
    task = PromptBuilder(get_variant("none")).task_description(
        function_path="/x.cpp::f()",
        suite=suite,
        remaining_batches=3,
        static_context_text="context",
        static_source_text="source",
    )
    # Mirrors DirectStrategy assembly without constructing an LLM.
    assembled = f"{task}\n\n{catalog_text('reasoning', 'direct')}"

    assert (
        'Return JSON matching {"candidates":[{"test_name":"...","test_body":"..."}]}.'
        in assembled
    )
    assert "JSON-escape the C++ source" in PromptBuilder(
        get_variant("none")
    ).system_prompt()


def test_rendered_path_guided_contract_allows_path_id_and_system_metadata():
    suite = TestSuite(function_path="/x.cpp::f()")
    builder = PromptBuilder(get_variant("path_guided"))
    system = builder.system_prompt()
    task = builder.task_description(
        function_path="/x.cpp::f()",
        suite=suite,
        remaining_batches=3,
        static_context_text="context",
        static_source_text="source",
    )
    user = f"{task}\n\n" + catalog_text("reasoning", "path_guided").format(
        path_catalog="- p1: {\"path\":\"3T\"}", output_contract=""
    )

    assert "Final candidate keys are defined by the selected treatment's output contract." in system
    assert "Return JSON matching" in user and '"path_id":"..."' in user
    assert "Never generate expected_path or target metadata" in system


def test_strict_json_round_trip_preserves_cpp_backslashes_and_raw_literal():
    import json
    from covxplore.reasoning.schemas import PathGuidedResult
    from covxplore.reasoning.strategies import _parse_json_response

    body = r'const char* s = R"tag(a\b)tag";'
    raw = json.dumps(
        {"candidates": [{"path_id": "p1", "test_name": "bytes", "test_body": body}]}
    )
    parsed = _parse_json_response(raw, PathGuidedResult)
    assert parsed.candidates[0].test_body == body
