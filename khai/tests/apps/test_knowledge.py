# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional RAG application wiring and explicit local publication commands."""

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ProviderError, ValidationError
from khai.harness.agents.cv_agent import DELEGATE_TOOL
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT, FEEDBACK_TOOL
from khai.harness.agents.plan_observations import PLAN_OBSERVATIONS_TOOL
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    RetrievalFailureMode,
    RetrievalPolicy,
    RetrievalQuery,
)
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.registry import ToolEffect
from khai.harness.cv.knowledge import CATALOG_COLLECTION, catalog_policy

from khai.apps.bootstrap.factory import ApplicationFactory, _AgentSettings, _build_agents
from khai.apps.bootstrap.knowledge import agent_knowledge_policy, open_knowledge
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.config.database import DatabaseConfig
from khai.apps.config.knowledge import DEFAULT_MODEL_DIRECTORY, KnowledgeSettings
from khai.apps.config.llm import LLMSettings
from apps_support import ScriptedLLM, drain, made_up_plans


class Embeddings:
    """Controlled vectors for composition tests, not a retrieval-quality benchmark."""

    space = EmbeddingSpace(
        provider="test",
        model="test",
        revision="1",
        dimensions=3,
        configuration_sha256="a" * 64,
    )

    def fits_document(self, text):
        return len(text) <= 1000

    async def embed(self, request):
        return EmbeddingResult(
            space=self.space, vectors=tuple((1.0, 0.0, 0.0) for _ in request.texts)
        )


def environment(directory):
    return {
        "KHAI_ENV_FILE": str(directory / "absent.env"),
        "KHAI_RAG_ENABLED": "true",
        "KHAI_RAG_COLLECTIONS": "cv-docs",
        "KHAI_RAG_DATABASE_PATH": str(directory / "knowledge.db"),
        "KHAI_WORKSPACE_ID": "test-workspace",
    }


def command(tmp_path, *args):
    out, err = io.StringIO(), io.StringIO()
    with patch(
        "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
        new=AsyncMock(return_value=Embeddings()),
    ):
        code = main(
            ["knowledge", *args],
            environment=environment(tmp_path),
            stdout=out,
            stderr=err,
        )
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


def test_rag_disabled_by_default_and_local_cpu_model_files_explicit_when_enabled(
    tmp_path,
):
    assert KnowledgeSettings.from_environment({}) is None
    configured = KnowledgeSettings.from_environment(environment(tmp_path))
    assert (
        configured.backend == "local"
        and configured.model_directory == DEFAULT_MODEL_DIRECTORY
    )
    assert (
        configured.collections == ("cv-docs",) and configured.failure_mode == "required"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"KHAI_RAG_ENABLED": "maybe"},
        {"KHAI_RAG_COLLECTIONS": ""},
        {"KHAI_RAG_COLLECTIONS": "cv-catalog"},
        {"KHAI_RAG_COLLECTIONS": "docs,docs"},
        {"KHAI_RAG_DATABASE_PATH": "relative.db"},
        {"KHAI_RAG_LIMIT": "96"},
        {"KHAI_RAG_LIMIT": "a lot"},
        {"KHAI_RAG_TIMEOUT_SECONDS": "nan"},
        {"KHAI_RAG_MIN_COSINE_SIMILARITY": "nan"},
        {"KHAI_RAG_MIN_COSINE_SIMILARITY": "1.1"},
        {"KHAI_RAG_MIN_COSINE_SIMILARITY": "not-a-number"},
        {"KHAI_RAG_EMBEDDING_BACKEND": "endpoint"},
        {"KHAI_RAG_EMBEDDING_BACKEND": "unknown"},
        {"KHAI_RAG_EMBEDDING_ALLOW_HTTP": "true"},
    ],
)
def test_invalid_rag_configuration_fails_before_model_initialization(tmp_path, changes):
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment({**environment(tmp_path), **changes})


def test_endpoint_configuration_requires_explicit_model_revision_dimensions(tmp_path):
    settings = KnowledgeSettings.from_environment(
        {
            **environment(tmp_path),
            "KHAI_RAG_EMBEDDING_BACKEND": "endpoint",
            "KHAI_RAG_EMBEDDING_MODEL": "my-embedder",
            "KHAI_RAG_EMBEDDING_BASE_URL": "https://example.invalid/v1",
            "KHAI_RAG_EMBEDDING_REVISION": "deployment-2",
            "KHAI_RAG_EMBEDDING_DIMENSIONS": "384",
            "KHAI_RAG_EMBEDDING_API_KEY_ENV_VAR": "RAG_KEY",
        }
    )
    assert settings.model == "my-embedder" and settings.dimensions == 384
    assert settings.api_key_env_var == "RAG_KEY"


def test_catalog_and_docs_have_independent_queries_and_failure_policy():
    catalog = RetrievalPolicy(
        timeout_seconds=2,
        max_content_chars=1000,
        knowledge=KnowledgeRetrieval(
            query=RetrievalQuery(text="task profile"),
            collections=("cv-catalog",),
            snapshots=("catalog-v1",),
        ),
        failure_mode=RetrievalFailureMode.OMIT_UNAVAILABLE,
    )
    settings = KnowledgeSettings(collections=("docs",), snapshots=("docs-v2",))
    combined = agent_knowledge_policy(settings, catalog, "intent")
    first, second = combined.knowledge_sources
    assert first.query.text == "task profile" and first.snapshots == ("catalog-v1",)
    assert first.failure_mode is RetrievalFailureMode.OMIT_UNAVAILABLE
    assert second.query.task_field == "intent" and second.snapshots == ("docs-v2",)
    assert second.failure_mode is RetrievalFailureMode.REQUIRED
    assert agent_knowledge_policy(None, catalog, "text") is catalog
    assert (
        agent_knowledge_policy(settings, None, "text")
        .knowledge_sources[0]
        .query.task_field
        == "text"
    )


class CompositionKnowledge:
    """A knowledge port for agents that are composed and never run."""

    async def ingest(self, record):
        raise AssertionError("composition ingests nothing")

    async def retrieve(self, query):
        raise AssertionError("composition retrieves nothing")


@pytest.mark.parametrize(
    "documents", [None, KnowledgeSettings(collections=("docs",), snapshots=("docs-v2",))]
)
def test_intake_lists_the_catalog_with_its_tool_and_only_the_cv_agent_retrieves_it(documents):
    """Intake's `catalog` tool has every model, where the retrieved catalog records can be a
    subset; the CV agent keeps them. Both retrieve the configured documents."""
    agents = _build_agents(
        _AgentSettings(
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
            cv=KhaiCvToolSettings(work_dir=Path("/work")),
            plans=made_up_plans(),
            gateway=AgentRef(name="intake", version="1"),
            knowledge=catalog_policy("catalog-v1"),
            rag=documents,
        ),
        RetrievalPorts(knowledge=CompositionKnowledge()),
    )

    docs = [] if documents is None else [("docs",)]
    intake = agents.intake.definition
    sources = () if intake.retrieval is None else intake.retrieval.knowledge_sources
    assert [source.collections for source in sources] == docs
    assert "catalog" in [tool.name for tool in intake.allowed_tools]
    binding = agents.intake._builder.dispatcher.registry.resolve(DELEGATE_TOOL)
    cv_agent = binding.handler._agent._agent.definition
    assert [source.collections for source in cv_agent.retrieval.knowledge_sources] == [
        (CATALOG_COLLECTION,),
        *docs,
    ]


def test_intake_hands_failures_to_the_feedback_agent_which_only_reads_the_evidence():
    agents = _build_agents(
        _AgentSettings(
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
            cv=KhaiCvToolSettings(work_dir=Path("/work")),
            plans=made_up_plans(),
            gateway=AgentRef(name="intake", version="1"),
            knowledge=catalog_policy("catalog-v1"),
            rag=None,
        ),
        RetrievalPorts(knowledge=CompositionKnowledge()),
    )

    intake = [tool.name for tool in agents.intake.definition.allowed_tools]
    assert {"cv_agent", "feedback_agent"} <= set(intake)
    assert not {"diagnose", "plan_history", "read_file", "search_logs"} & set(intake)
    binding = agents.intake._builder.dispatcher.registry.resolve(FEEDBACK_TOOL)
    assert binding.effect is ToolEffect.READ_ONLY
    feedback = binding.handler._agent._agent.definition
    assert feedback.ref == FEEDBACK_AGENT and feedback.retrieval is None
    assert {"diagnose", "plan_history", "read_file", "search_logs"} <= {tool.name for tool in feedback.allowed_tools}
    # past plans: the search and the observations, which only the Feedback agent has
    assert {"plan_search", "plan_observations"} <= {tool.name for tool in feedback.allowed_tools}
    assert not {"plan_search", "plan_observations"} & set(intake)
    registry = agents.intake._builder.dispatcher.registry
    assert registry.resolve(PLAN_OBSERVATIONS_TOOL).effect is ToolEffect.READ_ONLY


def test_stage_publish_query_and_retire_use_explicit_generation_and_preserve_citations(
    tmp_path,
):
    source = tmp_path / "guide.md"
    source.write_text(
        "# Detection\n\nDetection improves when labelled training examples cover the target environment.\n"
    )
    code, _staged, error = command(
        tmp_path,
        "build",
        "--source",
        str(source),
        "--collection",
        "cv-docs",
        "--snapshot",
        "one",
        "--approved-by",
        "test-reviewer",
    )
    assert code == 0, error
    code, head, error = command(tmp_path, "head", "--collection", "cv-docs")
    assert code == 0 and head["generation"] == 0 and head["current_snapshot"] is None
    code, receipt, error = command(
        tmp_path,
        "publish",
        "--collection",
        "cv-docs",
        "--snapshot",
        "one",
        "--operation-id",
        "publish-one",
        "--expected-generation",
        "0",
    )
    assert code == 0, error
    assert receipt["head"]["current_snapshot"] == "one"
    repeated = command(
        tmp_path,
        "publish",
        "--collection",
        "cv-docs",
        "--snapshot",
        "one",
        "--operation-id",
        "publish-one",
        "--expected-generation",
        "0",
    )
    assert repeated[1] == receipt
    code, results, error = command(
        tmp_path, "query", "--text", "Detection", "--session-id", "cli-check"
    )
    assert code == 0, error
    evidence = results["evidence"][0]["record"]
    assert evidence["ref"]["snapshot"] == "one"
    assert evidence["provenance"]["source_id"] == source.resolve().as_uri()
    assert evidence["citation"]["heading_path"] == ["Detection"]
    assert (
        command(
            tmp_path, "rebuild-index", "--collection", "cv-docs", "--snapshot", "one"
        )[0]
        == 0
    )
    code, retired, error = command(
        tmp_path,
        "retire",
        "--collection",
        "cv-docs",
        "--snapshot",
        "one",
        "--operation-id",
        "retire-one",
        "--expected-generation",
        "1",
    )
    assert code == 0, error
    assert retired["head"]["current_snapshot"] is None
    code, _, error = command(
        tmp_path,
        "query",
        "--text",
        "Detection",
        "--session-id",
        "cli-check",
        "--snapshot",
        "one",
    )
    assert code == 1 and "retrieval_version_unavailable" in error


def test_build_publish_requires_identity_before_opening_model(tmp_path):
    with patch("khai.apps.cli.knowledge.open_knowledge", new=AsyncMock()) as opened:
        out, err = io.StringIO(), io.StringIO()
        code = main(
            [
                "knowledge",
                "build",
                "--source",
                str(tmp_path / "a.md"),
                "--collection",
                "cv-docs",
                "--snapshot",
                "one",
                "--approved-by",
                "reviewer",
                "--publish",
            ],
            environment=environment(tmp_path),
            stdout=out,
            stderr=err,
        )
    assert code == 1 and "missing_publication_identity" in err.getvalue()
    opened.assert_not_called()


def test_unknown_collection_cannot_select_an_unconfigured_provider(tmp_path):
    code, _, error = command(tmp_path, "head", "--collection", "other")
    assert code == 1 and "knowledge_collection_disabled" in error


def test_application_factory_connects_documents_without_enabling_cv_or_loading_user_memory(
    tmp_path,
):
    async def exercise():
        settings = KnowledgeSettings.from_environment(environment(tmp_path))
        config = AppConfig(
            scope=AccessScope(user_id="dummy-user", workspace_id="test-workspace"),
            gateway_agent=AgentRef(name="intake", version="1"),
            database=DatabaseConfig(path=tmp_path / "chat.db"),
            knowledge=settings,
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
        )
        model = ScriptedLLM()
        with (
            patch(
                "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
                new=AsyncMock(return_value=Embeddings()),
            ),
            patch(
                "khai.integrations.llm.openai.OpenAICompatibleProvider",
                return_value=model,
            ),
        ):
            application = await ApplicationFactory(config).open()
        try:
            await application.sessions.create("chat")
            events = await drain(await application.chat.start_turn("chat", "Detection"))
            assert events[-1][0] == "done"
            request = model.requests[0]
            evidence = [
                json.loads(message.content)
                for message in request.messages
                if '"retrieved_evidence"' in message.content
            ]
            assert (
                evidence
                and evidence[0]["retrieval"]["record"]["ref"]["collection"] == "cv-docs"
            )
            assert request.tools == ()
        finally:
            await application.chat.close()
            await application.close_resources()
        assert application.knowledge.store._closed

    source = tmp_path / "guide.md"
    source.write_text("# Detection\n\nDetection requires representative examples.\n")
    code, _, error = command(
        tmp_path,
        "build",
        "--source",
        str(source),
        "--collection",
        "cv-docs",
        "--snapshot",
        "one",
        "--approved-by",
        "reviewer",
        "--publish",
        "--operation-id",
        "pub",
        "--expected-generation",
        "0",
    )
    assert code == 0, error
    asyncio.run(exercise())


def test_factory_closes_new_rag_store_when_later_composition_fails(tmp_path):
    async def exercise():
        resources = AsyncMock()
        resources.store.knowledge = SimpleNamespace(
            ingest=AsyncMock(), retrieve=AsyncMock()
        )
        config = AppConfig(
            scope=AccessScope(user_id="u", workspace_id="w"),
            gateway_agent=AgentRef(name="intake", version="1"),
            database=DatabaseConfig(path=tmp_path / "chat.db"),
            knowledge=KnowledgeSettings(collections=("docs",)),
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
        )
        with (
            patch(
                "khai.apps.bootstrap.factory.open_knowledge",
                new=AsyncMock(return_value=resources),
            ),
            patch(
                "khai.apps.bootstrap.factory._build_agents",
                side_effect=ProviderError("test", "failure"),
            ),
            pytest.raises(ProviderError),
        ):
            await ApplicationFactory(config).open()
        resources.close.assert_awaited_once()

    asyncio.run(exercise())


def test_configured_snapshot_pins_cannot_be_broadened_by_query_flags(tmp_path):
    settings = {**environment(tmp_path), "KHAI_RAG_SNAPSHOTS": "approved"}
    error = io.StringIO()
    with patch("khai.apps.cli.knowledge.open_knowledge", new=AsyncMock()) as opener:
        code = main(
            [
                "knowledge",
                "query",
                "--text",
                "query",
                "--session-id",
                "chat",
                "--snapshot",
                "other",
            ],
            environment=settings,
            stderr=error,
        )
    assert code != 0 and "knowledge_snapshot_disabled" in error.getvalue()
    opener.assert_not_awaited()


@pytest.mark.parametrize("startup_fails", [False, True])
def test_gateway_closes_rag_resources_on_shutdown_and_startup_failure(startup_fails):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from khai.apps.gateway.app import create_app

    resources, chat, plans = AsyncMock(), AsyncMock(), Mock()
    if startup_fails:
        plans.start.side_effect = RuntimeError("startup failed")
    app = create_app(Mock(), chat, plans, close_resources=resources.close)
    if startup_fails:
        with pytest.raises(RuntimeError, match="startup failed"), TestClient(app):
            pass
    else:
        with TestClient(app):
            resources.close.assert_not_awaited()
    plans.stop.assert_called_once()
    chat.close.assert_awaited_once()
    resources.close.assert_awaited_once()


def test_gateway_stops_chat_before_closing_rag_even_when_plan_shutdown_fails():
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from khai.apps.gateway.app import create_app

    closed = []
    plans = Mock()

    def fail_stop():
        closed.append("plans")
        raise RuntimeError("plan shutdown failed")

    async def close_chat():
        closed.append("chat")

    async def close_rag():
        closed.append("rag")

    plans.stop.side_effect = fail_stop
    chat = AsyncMock()
    chat.close.side_effect = close_chat
    app = create_app(Mock(), chat, plans, close_resources=close_rag)
    with pytest.raises(RuntimeError, match="plan shutdown failed"), TestClient(app):
        pass
    assert closed == ["plans", "chat", "rag"]


def test_local_default_uses_explicit_cpu_provider_without_network_fallback(tmp_path):
    async def exercise():
        settings = KnowledgeSettings(
            collections=("docs",), path=tmp_path / "knowledge.db"
        )
        with patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(return_value=Embeddings()),
        ) as local:
            resources = await open_knowledge(
                settings, AccessScope(user_id="u", workspace_id="w")
            )
        try:
            assert local.await_args.args[0].model_directory == DEFAULT_MODEL_DIRECTORY
        finally:
            await resources.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "bind",
        "plan_start",
        "plan_stop",
        "smoke_close",
        "listener_close",
        "chat_close",
    ],
)
def test_gateway_rag_and_worker_resources_close_together_even_on_failure(failure):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from khai.apps.gateway.app import create_app

    events = []

    def action(name):
        def call(*args):
            events.append(name)
            if failure == name:
                raise RuntimeError(name)

        return call

    def async_action(name):
        async def call():
            action(name)()

        return call

    listener = SimpleNamespace(
        bind_host="127.0.0.1",
        bound_port=2333,
        start=async_action("bind"),
        close=async_action("listener_close"),
    )
    chat = SimpleNamespace(close=async_action("chat_close"))
    plans = SimpleNamespace(start=action("plan_start"), stop=action("plan_stop"))
    smoke = SimpleNamespace(close=async_action("smoke_close"))
    app = create_app(
        Mock(),
        chat,
        plans,
        worker_listener=listener,
        gpu_smoke=smoke,
        close_resources=async_action("rag_close"),
    )
    if failure:
        with pytest.raises(RuntimeError, match=failure), TestClient(app):
            pass
    else:
        with TestClient(app):
            events.append("serving")
    if failure == "bind":
        assert events == ["bind", "chat_close", "rag_close"]
    else:
        assert events[-5:] == [
            "plan_stop",
            "smoke_close",
            "chat_close",  # release standalone sandboxes while workers are still connected
            "listener_close",
            "rag_close",
        ]


def test_factory_closes_rag_when_worker_composition_fails_before_chat(tmp_path):
    # The worker listener is composed before the agents, whose plans run on its workers.
    from khai.apps.config.worker_listener import WorkerListenerConfig

    async def exercise():
        resources, chat = AsyncMock(), AsyncMock()
        resources.store.knowledge = SimpleNamespace(
            ingest=AsyncMock(), retrieve=AsyncMock()
        )
        config = AppConfig(
            scope=AccessScope(user_id="u", workspace_id="w"),
            gateway_agent=AgentRef(name="intake", version="1"),
            database=DatabaseConfig(path=tmp_path / "chat.db"),
            knowledge=KnowledgeSettings(collections=("docs",)),
            worker_listener=WorkerListenerConfig(),
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
            ),
        )
        with (
            patch(
                "khai.apps.bootstrap.factory.open_knowledge",
                AsyncMock(return_value=resources),
            ),
            patch("khai.apps.bootstrap.factory._build_agents"),
            patch("khai.apps.bootstrap.factory.ChatService", return_value=chat),
            patch(
                "khai.apps.bootstrap.factory._build_worker_listener",
                side_effect=RuntimeError("worker failed"),
            ),
            pytest.raises(RuntimeError, match="worker failed"),
        ):
            await ApplicationFactory(config).open()
        chat.close.assert_not_awaited()
        resources.close.assert_awaited_once()

    asyncio.run(exercise())


def test_gateway_construction_failure_closes_rag_resources(tmp_path):
    application = SimpleNamespace(
        sessions=SimpleNamespace(),
        chat=None,
        plans=None,
        worker_listener=None,
        gpu_smoke=None,
        storage_endpoints=None,
        cv_compute=None,
        telemetry_store=None,
        close_resources=AsyncMock(),
    )
    with (
        patch(
            "khai.apps.bootstrap.factory.ApplicationFactory.open",
            AsyncMock(return_value=application),
        ),
        patch(
            "khai.apps.gateway.app.create_app",
            side_effect=RuntimeError("construction failed"),
        ),
        pytest.raises(RuntimeError, match="construction failed"),
    ):
        main(
            ["gateway", "serve"],
            environment={
                "HOME": str(tmp_path),
                "KHAI_ENV_FILE": str(tmp_path / "missing.env"),
            },
            stderr=io.StringIO(),
        )
    application.close_resources.assert_awaited_once()
