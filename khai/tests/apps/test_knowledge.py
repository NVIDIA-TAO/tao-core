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
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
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
from khai.apps.bootstrap.knowledge import (
    PLAN_QUERY_LIMIT,
    agent_knowledge_policy,
    open_knowledge,
    plan_knowledge_policy,
)
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.config.database import DatabaseConfig
from khai.apps.config.knowledge import DEFAULT_MODEL_DIRECTORY, KnowledgeSettings
from khai.apps.config.llm import LLMSettings
from apps_support import ScriptedLLM, drain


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


def test_the_cv_agent_reads_every_plan_base_card_and_the_closest_plan_cards_of_each_plan_collection():
    """A model's cards and the workflow's are ranked apart, so neither crowds the other out; collections
    that hold no plan cards (the gears') are not searched before the agent asks."""
    catalog = RetrievalPolicy(
        timeout_seconds=2,
        max_content_chars=1000,
        knowledge=KnowledgeRetrieval(query=RetrievalQuery(text="task profile"), collections=("cv-catalog",)),
    )
    settings = KnowledgeSettings(collections=("khai-gears", "khai-deft", "khai-models"), limit=4)
    _, base, models, deft = plan_knowledge_policy(settings, catalog, "intent").knowledge_sources
    assert (base.stage, base.collections) == ("plan-base", ("khai-models", "khai-deft"))
    assert [(query.stage, query.collections) for query in (models, deft)] == [
        ("plan", ("khai-models",)),
        ("plan", ("khai-deft",)),
    ]
    assert all(query.query.task_field == "intent" for query in (base, models, deft))
    assert [query.limit for query in (base, models, deft)] == [4, PLAN_QUERY_LIMIT, PLAN_QUERY_LIMIT]
    small = KnowledgeSettings(collections=("khai-deft",), limit=2)
    assert [query.limit for query in plan_knowledge_policy(small, None, "intent").knowledge_sources] == [2, 2]
    assert plan_knowledge_policy(None, catalog, "intent") is catalog
    assert plan_knowledge_policy(KnowledgeSettings(collections=("docs",)), catalog, "intent") is catalog


class CompositionKnowledge:
    """A knowledge port for agents that are composed and never run."""

    async def ingest(self, record):
        raise AssertionError("composition ingests nothing")

    async def retrieve(self, query):
        raise AssertionError("composition retrieves nothing")


@pytest.mark.parametrize(
    "documents",
    [
        None,
        KnowledgeSettings(collections=("docs",), snapshots=("docs-v2",)),
        KnowledgeSettings(collections=("docs", "khai-deft")),
    ],
)
def test_intake_lists_the_catalog_with_its_tool_and_only_the_cv_agent_retrieves_it(documents):
    """Intake's `catalog` tool has every model, where the retrieved catalog records can be a
    subset; the CV agent keeps them. Intake retrieves the configured documents, the CV agent only the
    plan cards. With a knowledge base the CV agent's planning facts are knowledge: no `catalog` and
    `model` actions."""
    agents = _build_agents(
        _AgentSettings(
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
            cv=KhaiCvToolSettings(config_path=Path("/configured/cv.json")),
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
    plan = [] if documents is None or "khai-deft" not in documents.collections else [("khai-deft",)] * 2
    assert [source.collections for source in cv_agent.retrieval.knowledge_sources] == [
        (CATALOG_COLLECTION,),
        *plan,
    ]
    tools = {tool.name for tool in cv_agent.allowed_tools}
    assert {"task_draft", "plan_propose", "knowledge_search", "model_facts"} <= tools
    assert bool({"catalog", "model"} & tools) == (documents is None)
    assert ("## Planning facts\n\nRead them with `catalog` and `model`" in cv_agent.instructions) == (
        documents is None
    )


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
            cv=KhaiCvToolSettings(config_path=Path("/configured/cv.json")),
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
            knowledge=KnowledgeSettings(collections=("docs",), pack_directory=None),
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
            "listener_close",
            "chat_close",
            "rag_close",
        ]


def test_factory_closes_rag_when_worker_composition_fails_before_chat(tmp_path):
    # The worker listener is composed before the agents, whose khai-cv tools may run on its workers.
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
            knowledge=KnowledgeSettings(collections=("docs",), pack_directory=None),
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


def _endpoint_environment(tmp_path, **changes):
    return {
        **environment(tmp_path),
        "KHAI_RAG_EMBEDDING_BACKEND": "endpoint",
        "KHAI_RAG_EMBEDDING_MODEL": "nvidia/llama-nemotron-embed-1b-v2",
        "KHAI_RAG_EMBEDDING_BASE_URL": "https://inference.example/v1",
        "KHAI_RAG_EMBEDDING_REVISION": "hosted-2026-12",
        "KHAI_RAG_EMBEDDING_DIMENSIONS": "2048",
        **changes,
    }


def test_endpoint_input_types_truncate_and_timeout_reach_the_embedding_client(tmp_path):
    settings = KnowledgeSettings.from_environment(
        _endpoint_environment(
            tmp_path,
            KHAI_RAG_EMBEDDING_DOCUMENT_INPUT_TYPE="passage",
            KHAI_RAG_EMBEDDING_QUERY_INPUT_TYPE="query",
            KHAI_RAG_EMBEDDING_TRUNCATE="END",
            KHAI_RAG_TIMEOUT_SECONDS="45",
        )
    )

    async def exercise():
        resources = await open_knowledge(settings, AccessScope(user_id="u", workspace_id="w"))
        try:
            config = resources.embedder.config
            assert (config.document_input_type, config.query_input_type, config.truncate) == (
                "passage",
                "query",
                "END",
            )
            assert config.timeout_seconds == 45
        finally:
            await resources.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "changes",
    [
        {"KHAI_RAG_EMBEDDING_DOCUMENT_INPUT_TYPE": "passage"},
        {"KHAI_RAG_EMBEDDING_TRUNCATE": "END"},
    ],
)
def test_input_types_and_truncate_are_endpoint_only_settings(tmp_path, changes):
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment({**environment(tmp_path), **changes})


@pytest.mark.parametrize(
    "changes",
    [{"KHAI_RAG_EMBEDDING_QUERY_INPUT_TYPE": "query"}, {"KHAI_RAG_EMBEDDING_TRUNCATE": "MIDDLE"}],
)
def test_endpoint_input_types_come_in_pairs_and_truncate_is_known(tmp_path, changes):
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment(_endpoint_environment(tmp_path, **changes))


def _build(tmp_path, snapshot, *publish):
    source = tmp_path / f"{snapshot}.md"
    source.write_text(f"# Detection {snapshot}\n\nDetection improves with labelled examples ({snapshot}).\n")
    return command(
        tmp_path,
        "build",
        "--source",
        str(source),
        "--collection",
        "cv-docs",
        "--snapshot",
        snapshot,
        "--approved-by",
        "test-reviewer",
        *publish,
    )


def test_rollback_makes_an_earlier_published_snapshot_current_with_a_generation_check(tmp_path):
    assert _build(tmp_path, "one", "--publish", "--operation-id", "p1", "--expected-generation", "0")[0] == 0
    assert _build(tmp_path, "two", "--publish", "--operation-id", "p2", "--expected-generation", "1")[0] == 0
    arguments = ("rollback", "--collection", "cv-docs", "--snapshot", "one", "--operation-id", "r1")
    code, receipt, error = command(tmp_path, *arguments, "--expected-generation", "2")
    assert code == 0, error
    assert receipt["head"]["current_snapshot"] == "one" and receipt["head"]["generation"] == 3
    code, results, error = command(tmp_path, "query", "--text", "Detection", "--session-id", "cli")
    assert {item["record"]["ref"]["snapshot"] for item in results["evidence"]} == {"one"}
    with pytest.raises(SystemExit):  # argparse: --expected-generation is required
        command(tmp_path, *arguments)


def _knowledge_command(tmp_path, collections, *args):
    out, err = io.StringIO(), io.StringIO()
    with patch(
        "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
        new=AsyncMock(return_value=Embeddings()),
    ):
        code = main(
            ["knowledge", *args],
            environment={**environment(tmp_path), "KHAI_RAG_COLLECTIONS": collections},
            stdout=out,
            stderr=err,
        )
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


def test_generate_writes_the_khai_cards_by_collection(tmp_path):
    code, result, error = _knowledge_command(
        tmp_path, "khai-gears", "generate", "--out", str(tmp_path / "cards")
    )
    assert code == 0, error
    card = tmp_path / "cards" / "khai-gears" / "gears" / "data" / "gap_analysis" / "astra_attribute.md"
    assert card.is_file() and "max_calls" in card.read_text()
    assert result["collections"]["khai-gears"] >= 1 and result["written"] == sum(
        result["collections"].values()
    )


def test_build_from_the_generated_cards_fills_one_collection_with_filters_and_provenance(tmp_path):
    code, report, error = _knowledge_command(
        tmp_path,
        "khai-gears",
        "build",
        "--generated",
        "--collection",
        "khai-gears",
        "--snapshot",
        "g1",
        "--approved-by",
        "generator",
        "--publish",
        "--operation-id",
        "g1",
        "--expected-generation",
        "0",
    )
    assert code == 0, error
    assert report["record_count"] >= 22 and report["receipt"]["head"]["current_snapshot"] == "g1"
    code, results, error = _knowledge_command(
        tmp_path, "khai-gears", "query", "--text", "max_calls", "--session-id", "cli"
    )
    record = results["evidence"][0]["record"]
    assert record["ref"]["collection"] == "khai-gears" and record["provenance"]["source_id"].startswith(
        "khai:gears/"
    )
    assert record["stage"] and record["provenance"]["source_url"].startswith("khai/core/cv/")


def test_generated_build_refuses_a_collection_with_no_generated_cards(tmp_path):
    code, _, error = _knowledge_command(
        tmp_path,
        "cv-docs",
        "build",
        "--generated",
        "--collection",
        "cv-docs",
        "--snapshot",
        "g1",
        "--approved-by",
        "generator",
    )
    assert code != 0 and "no_generated_knowledge" in error


def _questions(tmp_path, rows):
    import yaml

    path = tmp_path / "questions.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "questions": rows}))
    return path


QUESTIONS = [
    {
        "id": "astra",
        "kind": "method",
        "question": "astra_attribute max_calls",
        "collections": ["khai-gears"],
        "expected_sources": ["khai:gears/data/astra"],
    },
    {
        "id": "none",
        "kind": "unanswerable",
        "question": "sourdough bread",
        "collections": ["khai-gears"],
        "expected_sources": [],
    },
    {
        "id": "other",
        "kind": "workflow",
        "question": "deft steps",
        "collections": ["khai-deft"],
        "expected_sources": ["khai:deft/workflows/deft"],
    },
]


def test_evaluate_a_staged_snapshot_before_publishing_it_and_report_the_gate(tmp_path):
    collections = "khai-gears"
    build = (
        "build",
        "--generated",
        "--collection",
        "khai-gears",
        "--snapshot",
        "g1",
        "--approved-by",
        "gen",
    )
    assert _knowledge_command(tmp_path, collections, *build)[0] == 0
    questions = _questions(tmp_path, QUESTIONS)
    arguments = (
        "evaluate",
        "--questions",
        str(questions),
        "--collection",
        "khai-gears",
        "--snapshot",
        "g1",
        "--staged",
        "--min-recall",
        "0",
        "--min-no-answer",
        "0",
    )
    code, result, error = _knowledge_command(tmp_path, collections, *arguments)
    assert code == 0, error
    assert result["case_count"] == 2 and result["skipped"] == ["other"] and result["passed"] is True
    assert result["snapshots"] == {"khai-gears": "g1"}  # the snapshot the report scores
    assert "sourdough" not in json.dumps(result)
    code, result, _ = _knowledge_command(tmp_path, collections, *arguments[:-4], "--min-recall", "1.1")
    assert code != 0


def test_evaluate_names_the_published_snapshot_it_read(tmp_path):
    collections = "khai-gears"
    build = ("build", "--generated", "--collection", "khai-gears", "--snapshot", "g1", "--approved-by", "gen")
    assert _knowledge_command(tmp_path, collections, *build)[0] == 0
    publish = ("publish", "--collection", "khai-gears", "--snapshot", "g1", "--operation-id", "p1",
               "--expected-generation", "0")
    assert _knowledge_command(tmp_path, collections, *publish)[0] == 0
    code, result, error = _knowledge_command(
        tmp_path, collections, "evaluate", "--questions", str(_questions(tmp_path, QUESTIONS))
    )
    assert code == 0, error
    assert result["snapshots"] == {"khai-gears": "g1"}


def test_evaluate_refuses_a_staged_run_without_a_snapshot(tmp_path):
    questions = _questions(tmp_path, QUESTIONS)
    code, _, error = _knowledge_command(
        tmp_path, "khai-gears", "evaluate", "--questions", str(questions), "--staged"
    )
    assert code != 0 and "staged" in error


def _agents_with(rag):
    return _build_agents(
        _AgentSettings(
            llm=LLMSettings(
                model_name="fake",
                max_context_tokens=8000,
                max_output_tokens=100,
                base_url="https://example.invalid/v1",
                api_key_env_var="FAKE_KEY",
            ),
            cv=KhaiCvToolSettings(config_path=Path("/configured/cv.json")),
            gateway=AgentRef(name="intake", version="1"),
            knowledge=catalog_policy("catalog-v1"),
            rag=rag,
        ),
        RetrievalPorts(knowledge=CompositionKnowledge()),
    )


def test_the_cv_and_feedback_agents_get_the_knowledge_tools_and_intake_does_not():
    agents = _agents_with(KnowledgeSettings(collections=("cv-docs", "khai-gears", "tao-models")))
    registry = agents.intake._builder.dispatcher.registry
    intake = {tool.name for tool in agents.intake.definition.allowed_tools}
    cv_agent = registry.resolve(DELEGATE_TOOL).handler._agent._agent.definition
    feedback = registry.resolve(FEEDBACK_TOOL).handler._agent._agent.definition
    for definition in (cv_agent, feedback):
        assert {"knowledge_search", "model_facts"} <= {tool.name for tool in definition.allowed_tools}
        assert "cite" in definition.instructions
    assert not {"knowledge_search", "model_facts"} & intake
    # Intake pre-retrieves only the general documents, not the CV knowledge collections
    assert [source.collections for source in agents.intake.definition.retrieval.knowledge_sources] == [
        ("cv-docs",)
    ]


def test_without_rag_model_facts_still_answers_and_knowledge_search_says_it_is_not_configured():
    agents = _agents_with(None)
    registry = agents.intake._builder.dispatcher.registry
    feedback = registry.resolve(FEEDBACK_TOOL).handler._agent._agent.definition
    assert {"knowledge_search", "model_facts"} <= {tool.name for tool in feedback.allowed_tools}
    from khai.harness.agents.knowledge_tools import KNOWLEDGE_SEARCH_TOOL
    from khai.harness.tools.registry import ToolContext

    result = asyncio.run(
        registry.resolve(KNOWLEDGE_SEARCH_TOOL).handler({"query": "x"}, ToolContext(owner="u"))
    )
    assert "not configured" in result.message


def test_intake_collections_can_be_set_explicitly(tmp_path):
    settings = KnowledgeSettings.from_environment(
        {
            **environment(tmp_path),
            "KHAI_RAG_COLLECTIONS": "cv-docs,khai-gears",
            "KHAI_RAG_INTAKE_COLLECTIONS": "khai-gears",
        }
    )
    assert settings.intake_collections == ("khai-gears",)
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment(
            {**environment(tmp_path), "KHAI_RAG_INTAKE_COLLECTIONS": "not-configured"}
        )


def test_the_tool_similarity_floor_is_a_cosine(tmp_path):
    assert (
        KnowledgeSettings.from_environment(
            {**environment(tmp_path), "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY": "0.35"}
        ).tool_min_similarity
        == 0.35
    )
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment(
            {**environment(tmp_path), "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY": "2"}
        )


def test_a_bad_setting_is_named_in_its_error(tmp_path):
    with pytest.raises(ValidationError) as raised:
        KnowledgeSettings.from_environment({**environment(tmp_path), "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY": "x"})
    assert "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY" in raised.value.info.message
    with pytest.raises(ValidationError) as raised:
        KnowledgeSettings.from_environment({**environment(tmp_path), "KHAI_RAG_EMBEDDING_REVISION": "abc"})
    assert "KHAI_RAG_EMBEDDING_REVISION" in raised.value.info.message


def test_a_telemetry_database_that_cannot_be_opened_is_named(tmp_path):
    """A knowledge database path in a folder that cannot be created put telemetry there too, with no path in
    the error (a mistyped home folder). The folder's parent is a file, so it cannot be created by any user,
    root included (CI)."""
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    missing = blocker / "no-such-folder"
    out, err = io.StringIO(), io.StringIO()
    with patch(
        "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
        new=AsyncMock(return_value=Embeddings()),
    ):
        code = main(
            ["knowledge", "head", "--collection", "cv-docs"],
            environment={
                **environment(tmp_path),
                "KHAI_RAG_DATABASE_PATH": str(missing / "knowledge.db"),
                "KHAI_TELEMETRY_ENABLED": "true",
            },
            stdout=out,
            stderr=err,
        )
    assert code == 1 and str(missing / "telemetry.sqlite") in err.getvalue()


def test_requests_lists_the_questions_the_knowledge_base_could_not_answer(tmp_path):
    async def record():
        from khai.apps.bootstrap.knowledge import open_knowledge

        settings = KnowledgeSettings.from_environment(environment(tmp_path))
        with patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(return_value=Embeddings()),
        ):
            resources = await open_knowledge(
                settings, AccessScope(user_id="dummy-user", workspace_id="test-workspace")
            )
        await resources.store.record_request(
            question="INT8 on Orin?", collections=("cv-docs",), model=None, task=None, stage=None
        )
        await resources.close()

    asyncio.run(record())
    code, result, error = command(tmp_path, "requests", "--limit", "5")
    assert code == 0, error
    assert [item["question"] for item in result["requests"]] == ["INT8 on Orin?"]


def _local(*args):
    out, err = io.StringIO(), io.StringIO()
    code = main(["knowledge", *args], environment={"KHAI_ENV_FILE": "/absent.env"}, stdout=out, stderr=err)
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


def test_stale_lists_facts_and_findings_not_verified_within_the_window_and_fails_ci():
    code, result, error = _local("stale", "--as-of", "2026-12-01", "--days", "0")
    assert code == 3, error
    ids = {item["id"] for item in result["stale"]}
    assert "siglip2_pas_no_augmentation" in ids  # verified 2026-11-24
    assert "khai:gears/data/findings/astra-knn-mining-queries" in ids  # verified 2026-11-23
    assert "siglip2_pas_lora_pas_v31" not in ids  # verified 2026-12-09
    code, result, error = _local("stale", "--as-of", "2026-12-09", "--days", "365")
    assert code == 0 and result["stale"] == []


def test_generate_and_stale_need_no_rag_configuration(tmp_path):
    assert _local("generate", "--out", str(tmp_path / "cards"))[0] == 0


SKILL_BANK = Path(__file__).parents[1] / "integrations" / "fixtures" / "skillbank"


def test_skillbank_writes_a_site_registry_layer_and_cards(tmp_path):
    from khai.core.cv.knowledge import FactKind, load_registry

    code, result, error = _local(
        "skillbank",
        "--path",
        str(SKILL_BANK),
        "--ref",
        "7.3.1",
        "--registry-out",
        str(tmp_path / "registry"),
        "--cards-out",
        str(tmp_path / "cards"),
    )
    assert code == 0, error
    registry = load_registry(tmp_path / "registry")
    assert (
        registry.facts(FactKind.DEPLOY_SUPPORT, model="grounding_dino", precision="int8")[0].layer == "site"
    )
    assert (tmp_path / "cards" / "tao-models" / "models" / "tao-train-rtdetr.md").is_file()
    assert result["facts"] > 0 and result["collections"]["tao-models"] == 2


def test_build_from_the_skill_bank_fills_a_tao_collection_pinned_to_its_tag(tmp_path):
    code, report, error = _knowledge_command(
        tmp_path,
        "tao-models",
        "build",
        "--skillbank",
        str(SKILL_BANK),
        "--skillbank-ref",
        "7.3.1",
        "--collection",
        "tao-models",
        "--snapshot",
        "t1",
        "--approved-by",
        "converter",
    )
    assert code == 0, error
    assert report["record_count"] > 0 and report["source_count"] == 2


def _refresh(tmp_path, snapshot, generation, *sources, extra=()):
    questions = _questions(tmp_path, QUESTIONS[:2])
    arguments = [
        "refresh",
        "--collection",
        "khai-gears",
        "--snapshot",
        snapshot,
        "--approved-by",
        "admin",
        "--operation-id",
        f"refresh-{snapshot}",
        "--expected-generation",
        str(generation),
        "--questions",
        str(questions),
    ]
    for source in sources:
        arguments += ["--from", source]
    return _knowledge_command(tmp_path, "khai-gears", *arguments, *extra)


def test_refresh_publishes_a_new_snapshot_only_when_its_evaluation_holds(tmp_path):
    code, result, error = _refresh(tmp_path, "r1", 0, "khai")
    assert code == 0, error
    assert result["published"] is True and result["receipt"]["head"]["current_snapshot"] == "r1"
    assert (
        result["evaluation"]["staged"]["mean_recall_at_k"] == 1.0 and result["evaluation"]["current"] is None
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "other.md").write_text("# Unrelated\n\nNothing about the gap analysis methods.\n")
    code, result, error = _refresh(tmp_path, "r2", 1, f"docs:{docs}")
    assert code == 1 and result["published"] is False and "worse" in result["reason"]
    code, head, _ = _knowledge_command(tmp_path, "khai-gears", "head", "--collection", "khai-gears")
    assert head["current_snapshot"] == "r1"


def test_refresh_refuses_to_publish_below_the_floors(tmp_path):
    code, result, _ = _refresh(tmp_path, "r1", 0, "khai", extra=("--min-no-answer", "1"))
    assert code == 1 and result["published"] is False and "floor" in result["reason"]


@pytest.mark.parametrize(
    "source", ["unknown:x", "hf:not-a-repo", "skillbank:/missing@7.3.1", "docs:/missing"]
)
def test_refresh_refuses_an_invalid_source(tmp_path, source):
    code, _, error = _refresh(tmp_path, "r1", 0, source)
    assert code != 0 and error


def test_gateway_start_installs_the_pack_and_survives_one_it_cannot_install(tmp_path, caplog):
    from khai.apps.bootstrap.factory import _install_knowledge_pack
    from khai.core.errors import CapabilityError

    settings = KnowledgeSettings(collections=("docs",), pack_directory=tmp_path)
    store = object()
    pack = SimpleNamespace()
    with (
        patch("khai.integrations.knowledge.pack.KnowledgePack.load", return_value=pack) as load,
        patch(
            "khai.integrations.knowledge.pack.install_pack",
            new=AsyncMock(return_value=SimpleNamespace(installed=("docs",), kept=())),
        ) as install,
    ):
        assert asyncio.run(_install_knowledge_pack(store, settings)) == ["docs"]
    load.assert_called_once_with(tmp_path)
    install.assert_awaited_once_with(store, pack, ("docs",))
    failure = CapabilityError("embedding_space_mismatch", "another model")
    with (
        patch("khai.integrations.knowledge.pack.KnowledgePack.load", return_value=pack),
        patch("khai.integrations.knowledge.pack.install_pack", new=AsyncMock(side_effect=failure)),
    ):
        assert asyncio.run(_install_knowledge_pack(store, settings)) == []
    assert "embedding_space_mismatch: another model" in caplog.text
    no_pack = KnowledgeSettings(collections=("docs",), pack_directory=None)
    assert asyncio.run(_install_knowledge_pack(store, no_pack)) == []
