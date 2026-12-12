# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compaction checkpoint round trips, isolation, provenance and limit validation."""

from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import Message, ModelRef, ProviderContinuation, Role
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.core.errors import SchemaVersionError, ValidationError
from khai.harness.context.summaries import (
    CompactionPolicy,
    ContextSummary,
    SummaryKind,
    completed_history_boundaries,
    digest_history,
    digest_messages,
)

SESSION = SessionKey(scope=AccessScope(user_id="u", workspace_id="w"), session_id="s")
AGENT = AgentRef(name="intake", version="1")
MODEL = ModelRef(provider="test", name="test-model")
INVOCATION = InvocationKey(session=SESSION, invocation_id="i")
HISTORY = (
    ConversationMessage(
        message_id="m1", request_id="r", task_id="t", role=Role.USER, content="Keep the dataset private."
    ),
    ConversationMessage(
        message_id="m2", request_id="r", task_id="t", role=Role.ASSISTANT,
        content="I will use local storage.", source_agent=AGENT, source_invocation=INVOCATION,
    ),
)
EXCHANGE = (
    Message(role=Role.ASSISTANT, tool_calls=(ToolCall(call_id="c", name="lookup", arguments={}),)),
    Message.from_tool_result(ToolResult(call_id="c", output={"value": 1})),
)


def summary(**changes):
    return ContextSummary(
        **{
            "session": SESSION, "agent": AGENT, "model": MODEL, "config_fingerprint": "fp",
            "source_count": 2, "source_digest": digest_history(HISTORY),
            "source_message_ids": ("m1", "m2"), "text": "Keep the dataset private; local storage.",
            **changes,
        }
    )


def private_summary(**changes):
    return summary(
        **{
            "source_kind": SummaryKind.EXCHANGE, "invocation_id": "i", "source_message_ids": (),
            "source_digest": digest_messages(EXCHANGE), **changes,
        }
    )


def test_policy_is_frozen_and_normalizes_numeric_ratios_and_timeout():
    policy = CompactionPolicy(trigger_ratio=1, timeout_seconds=2)
    assert type(policy.trigger_ratio) is float and policy.timeout_seconds == 2.0
    with pytest.raises(FrozenInstanceError):
        policy.target_ratio = 0.5


@pytest.mark.parametrize(
    "changes",
    [
        {"trigger_ratio": 0}, {"trigger_ratio": 1.01}, {"target_ratio": 0},
        {"target_ratio": 0.8}, {"trigger_ratio": True}, {"target_ratio": float("nan")},
        {"timeout_seconds": float("inf")}, {"timeout_seconds": False}, {"timeout_seconds": -1},
        {"keep_recent_exchanges": 0}, {"keep_recent_exchanges": 1.5},
        {"max_output_tokens": True}, {"max_summary_calls": 0},
    ],
)
def test_invalid_policy_is_rejected(changes):
    with pytest.raises(ValidationError, match="Compaction|Require") as caught:
        CompactionPolicy(**changes)
    assert caught.value.code == "invalid_compaction_policy"


@pytest.mark.parametrize(
    "record",
    [summary(), private_summary(), private_summary(session=None), private_summary(skills=("run-code",))],
)
def test_summary_checkpoint_round_trip_is_exact_and_detached(record):
    encoded = record.to_dict()
    assert ContextSummary.from_dict(encoded) == record
    assert record.text not in repr(record)
    assert encoded["text"] == record.text  # Persistence explicitly includes protected text.
    encoded["source_message_ids"].append("other")
    assert "other" not in record.source_message_ids
    with pytest.raises(FrozenInstanceError):
        record.text = "changed"


@pytest.mark.parametrize(
    "changes",
    [
        {"session": "s"}, {"session": None}, {"agent": "intake"}, {"model": "test"},
        {"config_fingerprint": " "}, {"source_count": True}, {"source_count": 0},
        {"source_digest": "bad"}, {"source_digest": "A" * 64}, {"text": ""},
        {"source_message_ids": ["m1", "m2"]}, {"source_message_ids": ("m1", "m1")},
        {"source_message_ids": ("m1",)}, {"source_kind": "history"}, {"invocation_id": "i"},
        {"skills": ("run-code",)},  # a conversation summary names no skills
    ],
)
def test_malformed_summary_is_rejected(changes):
    with pytest.raises(ValidationError) as caught:
        summary(**changes)
    assert caught.value.code == "invalid_context_summary"


@pytest.mark.parametrize("version", [2, 0, True, "1", None])
def test_summary_rejects_unknown_or_malformed_schema(version):
    with pytest.raises(SchemaVersionError):
        summary(schema_version=version)
    encoded = summary().to_dict()
    encoded["schema_version"] = version
    with pytest.raises(SchemaVersionError):
        ContextSummary.from_dict(encoded)


@pytest.mark.parametrize("skills", [["run-code"], ("run-code", "run-code"), ("",), (" ",), (1,)])
def test_an_exchange_summary_names_unique_skills_in_a_tuple(skills):
    with pytest.raises(ValidationError) as caught:
        private_summary(skills=skills)
    assert caught.value.code == "invalid_context_summary"


def test_a_summary_saved_without_skills_restores_with_none_and_saves_none():
    encoded = private_summary().to_dict()

    assert "skills" not in encoded  # what an older gateway saved and still reads
    assert ContextSummary.from_dict(encoded).skills == ()
    assert private_summary(skills=("run-code",)).to_dict()["skills"] == ["run-code"]


def test_restore_rejects_unknown_missing_and_malformed_fields():
    encoded = summary().to_dict()
    for candidate in (
        {**encoded, "unexpected": True},
        {key: value for key, value in encoded.items() if key != "text"},
        {**encoded, "source_message_ids": "m1"},
        {**encoded, "source_kind": "other"},
        {**encoded, "skills": "run-code"},
        [],
    ):
        with pytest.raises(ValidationError):
            ContextSummary.from_dict(candidate)


def test_digest_covers_text_ids_and_source_provenance():
    digest = digest_history(HISTORY)
    assert digest == digest_messages(HISTORY)
    assert digest == digest_history(list(HISTORY))
    for changed in (
        replace(HISTORY[1], content="changed"),
        replace(HISTORY[1], message_id="other"),
        replace(HISTORY[1], source_invocation=replace(INVOCATION, invocation_id="other")),
    ):
        assert digest_history((HISTORY[0], changed)) != digest
    with pytest.raises(ValidationError):
        digest_history(EXCHANGE)
    with pytest.raises(ValidationError):
        digest_messages([{"content": "untyped"}])


def test_summary_validates_original_prefix_and_accepts_appended_history():
    record = summary()
    record.validate_source(HISTORY, SESSION, AGENT, "fp", model=MODEL)
    record.validate_source((*HISTORY, replace(HISTORY[0], message_id="m3")), SESSION, AGENT, "fp")
    for changed in (
        HISTORY[:1],
        (HISTORY[0], replace(HISTORY[1], content="changed")),
        (HISTORY[0], replace(HISTORY[1], message_id="other")),
    ):
        with pytest.raises(ValidationError):
            record.validate_source(changed, SESSION, AGENT, "fp")


@pytest.mark.parametrize(
    "changes",
    [
        {"session": replace(SESSION, session_id="other")},
        {"session": replace(SESSION, scope=replace(SESSION.scope, user_id="other"))},
        {"session": replace(SESSION, scope=replace(SESSION.scope, workspace_id="other"))},
        {"agent": replace(AGENT, version="2")}, {"fingerprint": "new"},
        {"invocation_id": "i"}, {"model": replace(MODEL, name="other")},
    ],
)
def test_summary_cannot_cross_scope_agent_config_or_model(changes):
    args = {"session": SESSION, "agent": AGENT, "fingerprint": "fp", "model": MODEL, **changes}
    with pytest.raises(ValidationError):
        summary().validate_source(HISTORY, **args)


def test_public_summary_cannot_end_on_pending_user_turn_or_start_with_reply():
    for prefix in (HISTORY[:1], HISTORY[1:]):
        record = summary(
            source_count=1,
            source_message_ids=(prefix[0].message_id,),
            source_digest=digest_history(prefix),
        )
        with pytest.raises(ValidationError):
            record.validate_source(prefix, SESSION, AGENT, "fp")


def test_history_boundaries_keep_whole_correlated_exchanges_and_pending_tail():
    second = (
        replace(HISTORY[0], message_id="m3", request_id="r2"),
        replace(HISTORY[1], message_id="m4", request_id="r2"),
    )
    assert completed_history_boundaries(()) == ()
    assert completed_history_boundaries(HISTORY) == (2,)
    assert completed_history_boundaries((*HISTORY, *second)) == (2, 4)
    assert completed_history_boundaries((*HISTORY, second[0])) == (2,)
    # All replies belonging to a user turn are one exchange, never a split prefix.
    extra_reply = replace(HISTORY[1], message_id="m3")
    assert completed_history_boundaries((*HISTORY, extra_reply)) == (3,)
    with pytest.raises(ValidationError):
        summary().validate_source((*HISTORY, extra_reply), SESSION, AGENT, "fp")


@pytest.mark.parametrize("correlation", [{"request_id": "other"}, {"task_id": "other"}])
def test_mismatched_reply_is_a_barrier_and_invalidates_saved_summary(correlation):
    mismatched = (HISTORY[0], replace(HISTORY[1], **correlation))
    assert completed_history_boundaries(mismatched) == ()
    record = summary(source_digest=digest_history(mismatched))
    with pytest.raises(ValidationError):
        record.validate_source(mismatched, SESSION, AGENT, "fp")


def test_later_answer_never_absorbs_an_earlier_unanswered_user():
    pending = replace(HISTORY[0], message_id="pending", request_id="pending")
    later = (
        replace(HISTORY[0], message_id="later-user", request_id="later"),
        replace(HISTORY[1], message_id="later-reply", request_id="later"),
    )
    history = (*HISTORY, pending, *later)
    assert completed_history_boundaries(history) == (2,)
    assert completed_history_boundaries((pending, *later)) == ()
    invalid = summary(
        source_count=len(history), source_digest=digest_history(history),
        source_message_ids=tuple(message.message_id for message in history),
    )
    with pytest.raises(ValidationError):
        invalid.validate_source(history, SESSION, AGENT, "fp")
    summary().validate_source(history, SESSION, AGENT, "fp")


def test_public_summary_rejects_foreign_source_even_with_a_matching_digest():
    prefix = (
        HISTORY[0],
        replace(
            HISTORY[1],
            source_invocation=replace(INVOCATION, session=replace(SESSION, session_id="other")),
        ),
    )
    record = summary(source_digest=digest_history(prefix))
    with pytest.raises(ValidationError):
        record.validate_source(prefix, SESSION, AGENT, "fp")


def test_private_summary_is_bound_to_exact_invocation_and_complete_tool_exchange():
    record = private_summary()
    record.validate_source(EXCHANGE, SESSION, AGENT, "fp", invocation_id="i")
    with pytest.raises(ValidationError):
        record.validate_source(EXCHANGE, SESSION, AGENT, "fp", invocation_id="other")
    pending = private_summary(source_count=1, source_digest=digest_messages(EXCHANGE[:1]))
    with pytest.raises(ValidationError):
        pending.validate_source(EXCHANGE, SESSION, AGENT, "fp", invocation_id="i")
    for changes in ({"invocation_id": None}, {"invocation_id": ""}, {"source_message_ids": ("x",)}):
        with pytest.raises(ValidationError):
            private_summary(**changes)


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.DEVELOPER, Role.USER])
def test_private_summary_cannot_remove_instructions_or_task_input(role):
    prefix = (Message(role=role, content="Keep this intact"),)
    record = private_summary(source_count=1, source_digest=digest_messages(prefix))
    with pytest.raises(ValidationError):
        record.validate_source(prefix, SESSION, AGENT, "fp", invocation_id="i")


def test_provider_replay_cannot_be_accepted_as_a_compacted_private_prefix():
    prefix = (
        replace(EXCHANGE[0], continuation=ProviderContinuation(model=MODEL, payload={"signature": "s"})),
        EXCHANGE[1],
    )
    record = private_summary(source_digest=digest_messages(prefix))
    with pytest.raises(ValidationError):
        record.validate_source(prefix, SESSION, AGENT, "fp", invocation_id="i")
