from covxplore.agents.schemas import PathGuidedTestAction
from covxplore.generation.path_guidance import PathGuidance
from covxplore.types import TraceSummary


def _candidate(name, path):
    return PathGuidedTestAction(
        test_name=name,
        test_body="f();",
        path_id=name,
        expected_path=[{"node_id": node, "outcome": outcome} for node, outcome in path],
    )


def test_prunes_unknown_node_ids_before_execution():
    valid = _candidate("valid", [(6, "FALSE")])
    invalid = _candidate("invalid", [(4, "TRUE")])

    result = PathGuidance.prune([valid, invalid], allowed_node_ids={6, 10})

    assert result.kept == [valid]
    assert result.rejected[0].diagnostic.startswith("UNKNOWN_NODE_ID: invalid")


def test_prunes_duplicate_and_proper_prefix_before_execution():
    short = _candidate("short", [(6, "FALSE"), (55, "FALSE")])
    duplicate = _candidate("duplicate", [(6, "FALSE"), (55, "FALSE")])
    long = _candidate("long", [(6, "FALSE"), (55, "FALSE"), (61, "TRUE")])

    result = PathGuidance.prune([short, duplicate, long])

    assert result.kept == [long]
    assert {item.diagnostic.split(":")[0] for item in result.rejected} == {
        "EXPECTED_PATH_PREFIX",
        "DUPLICATE_EXPECTED_PATH",
    }


def test_scores_branch_support_without_prefix_penalty():
    candidate = _candidate("p1", [(6, "FALSE"), (55, "FALSE"), (61, "TRUE")])
    trace = TraceSummary(
        targetFunctionConditionSteps=[
            {"nodeId": 6, "branch": "FALSE"},
            {"nodeId": 55, "branch": "TRUE"},
            {"nodeId": 61, "branch": "TRUE"},
        ]
    )

    result = PathGuidance.score(candidate, trace)

    assert result.hypotheses == 3
    assert result.supported_hypotheses == 2
    assert result.branch_support_pct == 66.6667
    assert result.full_path_match is False
    assert result.first_unsupported_index == 1


def test_scores_compound_decision_leaves_from_condition_values():
    candidate = _candidate("p1", [(29, "TRUE"), (30, "FALSE")])
    trace = TraceSummary(
        targetFunctionConditionSteps=[
            {"nodeId": 29, "conditionValue": True},
            {"nodeId": 30, "conditionValue": False},
        ]
    )

    result = PathGuidance.score(candidate, trace)

    assert result.branch_support_pct == 100.0
    assert result.full_path_match is True


def test_full_path_match_allows_extra_loop_events_but_preserves_order():
    candidate = _candidate("p1", [(6, "TRUE"), (6, "FALSE"), (9, "TRUE")])
    trace = TraceSummary(
        targetFunctionConditionSteps=[
            {"nodeId": 6, "branch": "TRUE"},
            {"nodeId": 3, "branch": "FALSE"},
            {"nodeId": 6, "branch": "TRUE"},
            {"nodeId": 6, "branch": "FALSE"},
            {"nodeId": 9, "branch": "TRUE"},
        ]
    )

    result = PathGuidance.score(candidate, trace)

    assert result.supported_hypotheses == 3
    assert result.branch_support_pct == 100.0
    assert result.full_path_match is True
    assert result.first_unsupported_index is None


def test_mismatch_feedback_includes_first_node_runtime_values():
    candidate = _candidate("p1", [(33, "FALSE"), (34, "FALSE")])
    trace = TraceSummary(
        targetFunctionConditionSteps=[
            {"nodeId": 33, "conditionValue": False},
            {
                "nodeId": 34,
                "conditionValue": True,
                "runtimeValues": [
                    {"expression": "ch", "value": " ", "type": "char"}
                ],
            },
        ]
    )
    result = type("Result", (), {})()
    result.test_name = "space_eof"
    result.status = "PASSED"
    result.trace_summary = trace
    result.path_prediction = PathGuidance.score(candidate, trace)

    feedback = PathGuidance.mismatch_feedback([result])

    assert "space_eof [p1]: support=50.0%, full_match=false" in feedback
    assert "first_unsupported[1]: nodeId=34 expected=FALSE, observed=TRUE" in feedback
    assert 'runtime: ch=" "' in feedback


def test_mismatch_feedback_is_limited_and_omits_full_matches():
    mismatch = _candidate("bad", [(3, "TRUE")])
    matched = _candidate("good", [(3, "FALSE")])

    def result(name, candidate, branch):
        trace = TraceSummary(
            targetFunctionConditionSteps=[{"nodeId": 3, "branch": branch}]
        )
        value = type("Result", (), {})()
        value.test_name = name
        value.status = "PASSED"
        value.trace_summary = trace
        value.path_prediction = PathGuidance.score(candidate, trace)
        return value

    feedback = PathGuidance.mismatch_feedback(
        [result("matched", matched, "FALSE")]
        + [result(f"bad-{index}", mismatch, "FALSE") for index in range(4)]
    )

    assert "matched" not in feedback
    assert feedback.count("\n- ") == 3
    assert "bad-3" not in feedback


def test_out_of_order_events_cannot_be_counted_as_full_path():
    candidate = _candidate("order", [(1, "TRUE"), (2, "FALSE"), (3, "TRUE")])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 3, "branch": "TRUE"},
        {"nodeId": 1, "branch": "TRUE"},
        {"nodeId": 2, "branch": "FALSE"},
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.supported_hypotheses == 2
    assert prediction.branch_support_pct == 66.6667
    assert prediction.full_path_match is False
    assert prediction.first_unsupported_index == 2


def test_compound_leaves_and_cfg_branches_match_real_akaut_trace_layout():
    candidate = _candidate("loop", [
        (29, "TRUE"), (30, "TRUE"), (7, "FALSE"), (16, "FALSE")
    ])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 29, "decisionRole": "condition", "conditionValue": True},
        {"nodeId": 30, "decisionRole": "condition", "conditionValue": True},
        {"nodeId": 7},  # no branch yet: preliminary instrumentation marker
        {"nodeId": 7, "branch": "FALSE"},
        {"nodeId": 16},
        {"nodeId": 16, "branch": "TRUE"},
        {"nodeId": 29, "decisionRole": "condition", "conditionValue": True},
        {"nodeId": 30, "decisionRole": "condition", "conditionValue": True},
        {"nodeId": 7, "branch": "FALSE"},
        {"nodeId": 16, "branch": "FALSE"},
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.full_path_match is True
    assert prediction.supported_hypotheses == 4
    assert prediction.first_unsupported_index is None


def test_conflicting_instrumentation_must_not_be_guessed():
    candidate = _candidate("conflict", [(3, "FALSE")])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 3, "branch": "TRUE", "conditionValue": False}
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.full_path_match is None
    assert prediction.branch_support_pct is None
    assert prediction.first_unsupported_index is None


def test_no_trace_data_is_unknown_not_zero_percent_mismatch():
    candidate = _candidate("missing", [(29, "TRUE"), (30, "FALSE")])
    for trace in (
        None,
        TraceSummary(targetFunctionConditionSteps=[]),
        TraceSummary(targetFunctionConditionSteps=[{"nodeId": 29}, {"nodeId": 30}]),
    ):
        prediction = PathGuidance.score(candidate, trace)
        assert prediction.full_path_match is None
        assert prediction.branch_support_pct is None
        assert prediction.first_unsupported_index is None


def test_unseen_target_is_unverified_and_feedback_makes_it_explicit():
    candidate = _candidate("unseen", [(29, "TRUE"), (30, "TRUE"), (45, "FALSE")])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 29, "decisionRole": "condition", "conditionValue": True},
        {"nodeId": 30, "decisionRole": "condition", "conditionValue": True},
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.full_path_match is None
    assert prediction.supported_hypotheses == 2
    assert prediction.first_unsupported_index == 2
    result = type("Result", (), {})()
    result.test_name = "unseen"
    result.path_prediction = prediction
    result.trace_summary = trace
    result.status = "PASSED"
    feedback = PathGuidance.mismatch_feedback([result])
    assert "full_match=unknown" in feedback
    assert "nodeId=45 expected=FALSE, observed=NOT_OBSERVED" in feedback


def test_contradictory_branch_is_not_hidden_by_later_loop_events():
    candidate = _candidate("contradiction", [(3, "FALSE")])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 3, "branch": "TRUE",
         "runtimeValues": [{"expression": "ch", "value": "x"}]},
        {"nodeId": 3, "branch": "TRUE"},
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.full_path_match is False
    assert prediction.first_unsupported_index == 0
    result = type("Result", (), {})()
    result.test_name = "contradiction"
    result.path_prediction = prediction
    result.trace_summary = trace
    result.status = "PASSED"
    feedback = PathGuidance.mismatch_feedback([result])
    assert "observed=TRUE" in feedback
    assert 'runtime: ch="x"' in feedback


def test_unordered_support_cannot_inflate_repeated_loop_events():
    candidate = _candidate("repeated", [(6, "TRUE"), (6, "FALSE"), (9, "TRUE")])
    trace = TraceSummary(targetFunctionConditionSteps=[
        {"nodeId": 6, "branch": "FALSE"},
        {"nodeId": 9, "branch": "TRUE"},
        {"nodeId": 6, "branch": "TRUE"},
    ])
    prediction = PathGuidance.score(candidate, trace)
    assert prediction.full_path_match is False
    assert prediction.supported_hypotheses == 2
    assert prediction.first_unsupported_index is not None
