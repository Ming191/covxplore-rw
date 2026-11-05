import pytest
from pydantic import ValidationError

from covxplore.agents.schemas import (
    GenerateTestAction,
    GenerateTestBatchAction,
    PathGuidedTestAction,
    PathGuidedTestBatchAction,
)


def test_generate_test_action_accepts_strict_no_path_payload():
    action = GenerateTestAction.model_validate(
        {"test_name": "t1", "test_body": "int AKA_AI_x = 1;\nf(AKA_AI_x);"}
    )
    assert action.test_name == "t1"


@pytest.mark.parametrize("field", ["test_body", "test_name"])
def test_generate_test_action_rejects_blank_strings(field):
    payload = {"test_name": "t1", "test_body": "f();", field: "  "}
    with pytest.raises(ValidationError):
        GenerateTestAction.model_validate(payload)


def test_generate_test_action_rejects_path_metadata():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GenerateTestAction.model_validate(
            {
                "test_name": "t1",
                "test_body": "f();",
                "expected_path": [{"node_id": 1, "outcome": "TRUE"}],
            }
        )


def test_path_guided_action_requires_compact_path_metadata():
    action = PathGuidedTestAction.model_validate(
        {
            "test_name": "p1",
            "test_body": "f();",
            "path_id": "p1",
            "expected_path": "6F",
        }
    )
    assert action.path_id == "p1"
    assert action.expected_path[0].outcome == "FALSE"
    action_list = PathGuidedTestAction.model_validate(
        {
            "test_name": "p1",
            "test_body": "f();",
            "path_id": "p1",
            "expected_path": [{"node_id": 6, "outcome": "FALSE"}],
        }
    )
    assert action_list.expected_path[0].node_id == 6
    with pytest.raises(ValidationError):
        PathGuidedTestAction.model_validate(
            {
                "test_body": "f();",
                "path_id": "p1",
                "expected_path": [{"node_id": 6, "outcome": "MAYBE"}],
            }
        )


def test_generate_test_batch_accepts_at_most_four_candidates():
    GenerateTestBatchAction.model_validate(
        {"candidates": [{"test_name": f"t{i}", "test_body": "f();"} for i in range(4)]}
    )
    with pytest.raises(ValidationError):
        GenerateTestBatchAction.model_validate(
            {"candidates": [{"test_name": f"t{i}", "test_body": "f();"} for i in range(5)]}
        )


def _path_candidates(count):
    return {
        "candidates": [
            {
                "test_name": f"p{i}",
                "test_body": "f();",
                "path_id": f"p{i}",
                "expected_path": [{"node_id": 1, "outcome": "TRUE"}],
            }
            for i in range(count)
        ]
    }


def test_path_guided_batch_accepts_at_most_four_candidates():
    PathGuidedTestBatchAction.model_validate(_path_candidates(4))
    with pytest.raises(ValidationError):
        PathGuidedTestBatchAction.model_validate(_path_candidates(5))
