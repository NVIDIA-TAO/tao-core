# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knowledge pack shipped in apps/knowledge_pack and every place that must agree with it."""

import json
import re
from pathlib import Path

import pytest

from khai.apps.config.dotenv import parse_dotenv
from khai.apps.config.knowledge import (
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_MODEL,
    DEFAULT_MODEL_DIRECTORY,
    DEFAULT_PACK_DIRECTORY,
    KnowledgeSettings,
)
from khai.core.errors import ValidationError
from khai.integrations.knowledge.pack import KnowledgePack

ROOT = Path(__file__).resolve().parents[2]  # khai/
# Licences that let this public Apache-2.0 repository redistribute a source's text
# (scripts/build_knowledge_pack.py, REDISTRIBUTABLE).
REDISTRIBUTABLE = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0"}


@pytest.fixture(scope="module")
def pack():
    loaded = KnowledgePack.load(DEFAULT_PACK_DIRECTORY)  # also checks the database's SHA-256
    assert loaded is not None
    return loaded


def test_the_shipped_pack_is_complete_and_redistributable(pack):
    manifest = pack.manifest
    assert manifest["model"]["id"] == DEFAULT_MODEL
    assert manifest["model"]["license"] in REDISTRIBUTABLE
    assert manifest["embedding_space"]["model"] == DEFAULT_MODEL
    assert manifest["retrieval"]["lexical_weight"] == DEFAULT_LEXICAL_WEIGHT
    for entry in pack.collections:
        # A rebuilt pack is a new snapshot, so a gateway holding the previous build installs it too.
        assert entry.snapshot.endswith(f".b{manifest['build_id']}"), entry
        assert entry.license in REDISTRIBUTABLE, entry
        assert entry.records > 0
        scores = manifest["evaluation"][entry.name]
        assert scores["mean_recall_at_k"] >= 0.8 and scores["no_answer_accuracy"] >= 0.8, entry.name
    counts = dict(
        pack.read(
            "SELECT json_extract(payload,'$.spec.key.collection.collection'), "
            "json_extract(payload,'$.record_count') FROM rag_snapshots"
        )
    )
    assert counts == {entry.name: entry.records for entry in pack.collections}
    assert pack.read("SELECT count(*) FROM rag_receipts")[0][0] == 0
    assert pack.read("SELECT count(*) FROM rag_requests")[0][0] == 0


def test_onboarding_and_the_env_template_name_the_packs_values(pack):
    summary = parse_dotenv((pack.directory / "pack.env").read_text())
    assert summary == {
        "COLLECTIONS": ",".join(entry.name for entry in pack.collections),
        "TOOL_MIN_SIMILARITY": pack.manifest["retrieval"]["tool_min_similarity"],
        "MODEL_ID": pack.manifest["model"]["id"],
        "MODEL_REVISION": pack.manifest["model"]["revision"],
    }
    template = parse_dotenv((ROOT / ".env.example").read_text())
    assert template["KHAI_RAG_COLLECTIONS"] == summary["COLLECTIONS"]
    assert template["KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY"] == summary["TOOL_MIN_SIMILARITY"]
    assert template["KHAI_RAG_MODEL_DIRECTORY"] == str(DEFAULT_MODEL_DIRECTORY)
    # The template's settings are valid as they stand.
    assert KnowledgeSettings.from_environment(template).collections == tuple(
        summary["COLLECTIONS"].split(",")
    )


def test_the_image_bundles_the_packs_model_where_the_settings_look(pack):
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert re.search(rf"^ARG RAG_MODEL_ID={re.escape(pack.manifest['model']['id'])}$", dockerfile, re.M)
    assert re.search(rf"^ARG RAG_MODEL_REVISION={pack.manifest['model']['revision']}$", dockerfile, re.M)
    assert f"COPY --from=embedding-model / {DEFAULT_MODEL_DIRECTORY}/" in dockerfile
    common = (ROOT / "scripts/lib/common.sh").read_text()
    assert f"IMAGE_KNOWLEDGE_MODEL_DIR={DEFAULT_MODEL_DIRECTORY}\n" in common
    build_image = (ROOT / "scripts/build_image.sh").read_text()
    assert f'model_id="{pack.manifest["model"]["id"]}"' in build_image


def test_settings_choose_dense_or_weighted_hybrid_retrieval(tmp_path):
    environment = {"KHAI_RAG_ENABLED": "true", "KHAI_RAG_COLLECTIONS": "docs"}
    default = KnowledgeSettings.from_environment(environment)
    assert (default.retrieval_mode, default.fusion_lexical_weight) == ("hybrid", DEFAULT_LEXICAL_WEIGHT)
    assert default.pack_directory == DEFAULT_PACK_DIRECTORY
    dense = KnowledgeSettings.from_environment({**environment, "KHAI_RAG_RETRIEVAL_MODE": "Dense"})
    assert dense.fusion_lexical_weight == 0.0
    equal = KnowledgeSettings.from_environment({**environment, "KHAI_RAG_LEXICAL_WEIGHT": "1"})
    assert equal.fusion_lexical_weight == 1.0
    assert (
        KnowledgeSettings.from_environment({**environment, "KHAI_RAG_PACK_DIRECTORY": ""}).pack_directory
        is None
    )
    other = KnowledgeSettings.from_environment({**environment, "KHAI_RAG_PACK_DIRECTORY": str(tmp_path)})
    assert other.pack_directory == tmp_path
    assert default.max_passages_per_source == 2
    uncapped = KnowledgeSettings.from_environment({**environment, "KHAI_RAG_MAX_PASSAGES_PER_SOURCE": "0"})
    assert uncapped.max_passages_per_source == 0


@pytest.mark.parametrize(
    "values",
    (
        {"KHAI_RAG_RETRIEVAL_MODE": "sparse"},
        {"KHAI_RAG_LEXICAL_WEIGHT": "2"},
        {"KHAI_RAG_LEXICAL_WEIGHT": "-0.5"},
        {"KHAI_RAG_LEXICAL_WEIGHT": "high"},
        {"KHAI_RAG_MAX_PASSAGES_PER_SOURCE": "-1"},
        {"KHAI_RAG_MAX_PASSAGES_PER_SOURCE": "two"},
    ),
)
def test_a_wrong_retrieval_setting_is_refused(values):
    with pytest.raises(ValidationError) as caught:
        KnowledgeSettings.from_environment(
            {"KHAI_RAG_ENABLED": "true", "KHAI_RAG_COLLECTIONS": "docs", **values}
        )
    assert caught.value.info.code == "invalid_rag_setting"


def test_the_pack_manifest_is_valid_json_with_its_format():
    manifest = json.loads((DEFAULT_PACK_DIRECTORY / "pack.json").read_text())
    assert manifest["format"] == 1


def test_the_pack_was_built_with_the_configuration_this_release_runs_the_model_with(pack):
    from khai.integrations.knowledge.embeddings import LocalCPUEmbeddingConfig, local_configuration_sha256

    settings = KnowledgeSettings.from_environment(
        {"KHAI_RAG_ENABLED": "true", "KHAI_RAG_COLLECTIONS": "docs"}
    )
    config = LocalCPUEmbeddingConfig(
        model_directory=settings.model_directory,
        model=settings.model,
        document_prefix=settings.document_prefix,
        query_prefix=settings.query_prefix,
        max_input_tokens=settings.max_input_tokens,
    )
    space = pack.manifest["embedding_space"]
    assert space["configuration_sha256"] == local_configuration_sha256(config)
    assert (space["model"], space["dimensions"]) == (settings.model, 768)
