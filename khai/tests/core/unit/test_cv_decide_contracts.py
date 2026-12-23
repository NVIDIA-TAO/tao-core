# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decide call's contract (``khai.core.cv.schema.decisions``): the request of a ``decide`` Job,
its result — exactly the ``decision`` form or the ``pending`` form — and the helpers a gear's
decisions and the host's rules share."""
import pytest

from khai.core.cv import document, errors, validation
from khai.core.cv.schema import SCHEMAS, DecideRequest, DecideResult, PackJob, PendingDecision
from khai.core.cv.schema.decisions import Question, decided, pending
from khai.core.cv.vocab import Operation
from khai.core.errors import CapabilityError, ValidationError

PENDING = {"point": "routing", "question": "Which path?", "answer_schema": {"type": "object"},
           "recommendation": {"routes": {}}, "context": {"gaps": []}}


def test_decide_is_an_operation_a_job_may_carry():
    assert Operation("decide") is Operation.DECIDE
    PackJob.check({"contract_version": 1, "operation": "decide", "model": "", "pack": "", "checkpoint": "",
                   "config": {}, "output": ".", "options": {"component": "route.failures", "input": {},
                                                            "ask": True}})


def test_a_request_names_the_component_its_input_and_whether_it_may_ask():
    full = {"point": "routing", "component": "route.failures", "input": {"rules": {}}, "answer": None,
            "ask": True}
    assert DecideRequest.parse(full).answer is None
    bare = DecideRequest.parse({"component": "hpo.propose", "input": {}, "ask": False})
    assert (bare.point, bare.answer) == (None, None)
    for wrong in ({"component": "c", "input": {}},                      # ask is never implied
                  {"component": "", "input": {}, "ask": True},
                  {"component": "c", "input": [], "ask": True},
                  {"component": "c", "input": {}, "ask": 1},
                  {**full, "extra": 1}):
        with pytest.raises(ValueError):
            DecideRequest.check(wrong)


def test_a_result_is_exactly_the_decision_form_or_the_pending_form():
    DecideResult.check({"decision": {"status": "proposed"}, "reason": "by the rules"})
    DecideResult.check({"decision": None, "reason": "nothing to decide"})     # a rule may decide null
    assert DecideResult.parse({"pending": PENDING}).pending == PendingDecision.parse(PENDING)
    for wrong in ({}, {"decision": {}}, {"reason": "why"}, {"decision": {}, "reason": ""},
                  {"decision": {}, "reason": None}, {"pending": None},
                  {"decision": {}, "reason": "why", "pending": PENDING},
                  {"pending": {key: value for key, value in PENDING.items() if key != "question"}}):
        with pytest.raises(ValueError):
            DecideResult.check(wrong)


def test_the_decide_contract_is_published():
    assert SCHEMAS["decide-request.v1"] is DecideRequest
    assert SCHEMAS["decide-result.v1"] is DecideResult


def test_pending_and_decided_build_the_two_decide_result_forms():
    """``pending`` returns the ``{"pending": PendingDecision}`` form with copies of the question's
    maps; ``decided`` the ``{"decision", "reason"}`` form."""
    question = Question(
        point="routing",
        text="Which path?",
        answer_schema={"type": "object", "required": ["routes"]},
        recommendation={"routes": {"a": 1}},
        context={"gaps": ["g1"]},
    )
    asked = pending(question)
    assert set(asked) == {"pending"}
    assert asked["pending"] == {
        "point": "routing",
        "question": "Which path?",
        "answer_schema": {"type": "object", "required": ["routes"]},
        "recommendation": {"routes": {"a": 1}},
        "context": {"gaps": ["g1"]},
    }
    assert DecideResult.check(asked)  # the pending form validates
    question.answer_schema["required"].append("mutated")
    assert asked["pending"]["answer_schema"]["required"] == ["routes"]  # pending copied its inputs
    assert decided({"status": "proposed"}, "by the rules") == {
        "decision": {"status": "proposed"},
        "reason": "by the rules",
    }


def test_the_shared_helpers_live_in_core():
    assert document.SCHEMA_VERSION == 1
    with pytest.raises(ValidationError) as raised:
        errors.fail("invalid_space", "no candidate", remediation="name one", path=("space",))
    assert raised.value.code == "invalid_space"
    assert dict(raised.value.detail) == {"remediation": "name one", "path": ("space",)}
    with pytest.raises(CapabilityError):
        errors.fail("not_implemented", "not built", kind=CapabilityError)
    with pytest.raises(TypeError):
        errors.fail("code", "message", unknown=1)
    validation.check_json({"a": 1}, {"type": "object", "required": ["a"]}, "value")
    with pytest.raises(ValidationError, match="Invalid value: "):
        validation.check_json({}, {"type": "object", "required": ["a"]}, "value")
