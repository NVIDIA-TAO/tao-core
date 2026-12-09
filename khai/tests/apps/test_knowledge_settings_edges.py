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


@pytest.mark.parametrize("value", ["abc", "1.5", "nan", "inf"])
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
