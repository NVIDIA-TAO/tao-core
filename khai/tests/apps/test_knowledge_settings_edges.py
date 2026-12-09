# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: RAG settings for the knowledge tools, Intake pre-retrieval and endpoint embeddings."""

import pytest

from khai.apps.bootstrap.knowledge import agent_knowledge_policy
from khai.apps.config.knowledge import KnowledgeSettings
from khai.core.errors import ValidationError
from khai.integrations.knowledge.embeddings import EndpointEmbeddingConfig


def _env(tmp_path, **values):
    return {
        "KHAI_RAG_ENABLED": "true",
        "KHAI_RAG_COLLECTIONS": "cv-docs,khai-methods,tao-models,khaimodels",
        "KHAI_RAG_DATABASE_PATH": str(tmp_path / "k.db"),
        **values,
    }


def test_intake_skips_only_the_prefixed_cv_collections(tmp_path):
    settings = KnowledgeSettings.from_environment(_env(tmp_path))
    assert settings.intake == ("cv-docs", "khaimodels")


def test_an_empty_intake_list_means_no_intake_pre_retrieval(tmp_path):
    settings = KnowledgeSettings.from_environment(_env(tmp_path, KHAI_RAG_INTAKE_COLLECTIONS=""))
    assert settings.intake == ()
    assert agent_knowledge_policy(settings, None, "text", settings.intake) is None


def test_intake_collections_must_be_configured(tmp_path):
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment(_env(tmp_path, KHAI_RAG_INTAKE_COLLECTIONS="other"))


@pytest.mark.parametrize("value", ["abc", "1.5", "nan", "inf", "0.3,0.4", "=0.5", "0.3,tao-*=2", "0.3,nope-*=0.5"])
def test_the_tool_floor_must_be_a_cosine(tmp_path, value):
    with pytest.raises(ValidationError):
        KnowledgeSettings.from_environment(_env(tmp_path, KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY=value))


def test_an_empty_tool_floor_means_none(tmp_path):
    assert (
        KnowledgeSettings.from_environment(
            _env(tmp_path, KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY="")
        ).tool_min_similarity
        is None
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"document_input_type": "passage"},
        {"document_input_type": " ", "query_input_type": "query"},
        {"truncate": "end"},
    ],
)
def test_endpoint_input_type_and_truncate_validation(changes):
    base = {"base_url": "https://example.invalid/v1", "model": "m", "revision": "r", "dimensions": 3}
    with pytest.raises(ValidationError):
        EndpointEmbeddingConfig(**base, **changes)


def test_a_collection_pattern_sets_its_own_tool_floor(tmp_path):
    from khai.apps.config.knowledge import tool_floors

    settings = KnowledgeSettings.from_environment(
        _env(tmp_path, KHAI_RAG_COLLECTIONS="khai-methods,tao-models,tao-data",
             KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY="0.35, tao-models=0.55, tao-*=0.5")
    )
    assert settings.tool_min_similarity == 0.35
    assert tool_floors(settings) == {"khai-methods": 0.35, "tao-models": 0.55, "tao-data": 0.5}


def test_the_gateway_warns_about_configured_collections_with_nothing_published(caplog):
    """QA: a misspelt name in KHAI_RAG_COLLECTIONS returned empty evidence with no warning anywhere."""
    import asyncio

    from khai.apps.bootstrap.factory import _warn_unpublished
    from khai.core.contracts.knowledge_collections import CollectionHead
    from khai.core.contracts.scope import AccessScope

    class Heads:
        async def get_head(self, key):
            published = key.collection == "khai-methods"
            return CollectionHead(key=key, generation=int(published), current_snapshot="a" if published else None)

    scope = AccessScope(user_id="u", workspace_id="w")
    with caplog.at_level("WARNING"):
        empty = asyncio.run(_warn_unpublished(Heads(), scope, ("khai-methods", "khai-metods")))
    assert empty == ["khai-metods"] and "khai-metods" in caplog.text and "khai-methods," not in caplog.text
