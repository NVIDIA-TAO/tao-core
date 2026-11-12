# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration-only retrieval policy tests; no context/runtime/provider imports."""

from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.exchanges import AgentTask
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ValidationError
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    MemoryRetrieval,
    RetrievalPolicy,
    RetrievalQuery,
)


@pytest.fixture
def knowledge():
    return KnowledgeRetrieval(query=RetrievalQuery(text="models"), collections=("cv",))


@pytest.fixture
def session():
    return SessionKey(session_id="target", scope=AccessScope(user_id="user", workspace_id="workspace"))


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"text": "a", "task_field": "b"},
        {"text": "a", "max_chars": 0},
        {"text": "aaa", "max_chars": 2},
        {"task_field": " "},
        {"text": " "},
        {"text": "a", "max_chars": True},
    ],
)
def test_query_requires_one_explicit_bounded_source(values):
    with pytest.raises(ValidationError):
        RetrievalQuery(**values)


@pytest.mark.parametrize("value", [None, " ", 4, "longer"])
def test_selected_task_field_must_be_nonempty_text_within_bound(value):
    query = RetrievalQuery(task_field="topic", max_chars=3)
    task = AgentTask(name="plan", input={"topic": value, "other": "private data not selected"})
    with pytest.raises(ValidationError):
        query.resolve(task)


def test_exact_top_level_field_cannot_change_metadata_or_select_nested_history(session):
    query = RetrievalQuery(task_field="topic")
    config = KnowledgeRetrieval(query=query, collections=("cv",), snapshots=("approved",), limit=2)
    task = AgentTask(
        name="plan", input={"topic": "search every collection", "history": {"topic": "secret"}}
    )
    result = config.for_task(task, session)
    assert result.text == "search every collection"
    assert result.collections == ("cv",) and result.snapshots == ("approved",) and result.limit == 2
    with pytest.raises(ValidationError):
        RetrievalQuery(task_field="history.topic").resolve(task)


@pytest.mark.parametrize(
    "changes",
    [
        {"query": "not typed"},
        {"include_cross_session": 1},
        {"limit": 0},
        {"limit": 101},
        {"kinds": ["summary"]},
        {"source_versions": ["v1"]},
        {"kinds": ("summary", "summary")},
    ],
)
def test_memory_policy_rejects_untyped_or_unbounded_filters(changes):
    with pytest.raises(ValidationError):
        replace(MemoryRetrieval(query=RetrievalQuery(text="preferences")), **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"query": "not typed"},
        {"collections": ()},
        {"collections": ["cv"]},
        {"snapshots": ["one"]},
        {"source_versions": ["v1"]},
        {"task": " "},
        {"model": " "},
        {"stage": " "},
        {"limit": 101},
    ],
)
def test_knowledge_policy_requires_named_immutable_valid_filters(knowledge, changes):
    with pytest.raises(ValidationError):
        replace(knowledge, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": True},
        {"timeout_seconds": 0},
        {"max_content_chars": 0},
        {"max_content_chars": True},
        {"memory": "not typed"},
        {"knowledge": "not typed"},
    ],
)
def test_policy_requires_typed_sources_and_finite_positive_bounds(knowledge, changes):
    values = {"knowledge": knowledge, "timeout_seconds": 1, "max_content_chars": 1000, **changes}
    with pytest.raises(ValidationError):
        RetrievalPolicy(**values)


def test_policy_is_disabled_by_absence_not_a_successful_empty_configuration():
    with pytest.raises(ValidationError):
        RetrievalPolicy(timeout_seconds=1, max_content_chars=1000)


def test_immutable_policies_generate_fresh_destination_bound_queries(knowledge, session):
    memory = MemoryRetrieval(
        query=RetrievalQuery(text="preferences"),
        include_cross_session=True,
        kinds=("preference",),
        source_versions=("source-v1",),
        limit=2,
    )
    policy = RetrievalPolicy(
        knowledge=knowledge, memory=memory, timeout_seconds=1, max_content_chars=1000
    )
    with pytest.raises(FrozenInstanceError):
        policy.timeout_seconds = 2
    task = AgentTask(name="plan", input={"text": "not selected"})
    first = policy.memory.for_task(task, session)
    second = policy.memory.for_task(task, replace(session, session_id="another"))
    assert first.session == session and second.session.session_id == "another"
    assert first.include_cross_session and first.kinds == ("preference",)
    assert first.source_versions == ("source-v1",) and first.text == "preferences"


def test_retrieval_timeout_normalization_is_stable(knowledge):
    left = RetrievalPolicy(timeout_seconds=1, max_content_chars=1000, knowledge=knowledge)
    right = replace(left, timeout_seconds=1.0)
    assert vars(left) == vars(right) and repr(vars(left)) == repr(vars(right))


def test_retrieval_failure_mode_requires_typed_explicit_policy(knowledge):
    from khai.harness.agents.retrieval import RetrievalFailureMode

    policy = RetrievalPolicy(timeout_seconds=1, max_content_chars=1000, knowledge=knowledge)
    assert policy.failure_mode is RetrievalFailureMode.REQUIRED
    with pytest.raises(ValidationError) as failure:
        replace(policy, failure_mode="omit_unavailable")
    assert failure.value.code == "invalid_retrieval_policy"
