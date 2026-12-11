# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tao-skill-bank (a release tag) as TAO knowledge: fact cards and site registry facts, no run
instructions."""

from pathlib import Path

import pytest

from khai.core.cv.knowledge import COLLECTIONS, FactKind, Registry
from khai.core.cv.knowledge.schema import RegistryDocument
from khai.integrations.knowledge.skillbank import convert_skill_bank
from khai.integrations.knowledge.sources import SourceInput, parse_source

ROOT = Path(__file__).parents[1] / "fixtures" / "skillbank"


def converted():
    return convert_skill_bank(ROOT, revision="7.3.1", verified_at="2026-12-09")


def docs():
    return {doc.source_id: doc for doc in converted().documents}


def text(doc):
    parsed = parse_source(
        SourceInput(source_id=doc.source_id, source_version="v", name=doc.name, data=doc.markdown.encode())
    )
    return parsed.metadata, parsed.pages[0].text


def test_each_model_skill_is_a_tao_models_card_pinned_to_the_release():
    generated = docs()
    assert {"skillbank:models/tao-train-rtdetr", "skillbank:models/tao-train-grounding-dino"} <= set(
        generated
    )
    metadata, body = text(generated["skillbank:models/tao-train-rtdetr"])
    assert metadata["model"] == "rtdetr" and metadata["source_revision"] == "7.3.1"
    assert metadata["source_url"] == "tao-skill-bank/skills/models/tao-train-rtdetr/SKILL.md"
    assert all(
        doc.collection in COLLECTIONS and doc.collection.startswith("tao-") for doc in generated.values()
    )


def test_a_model_card_lists_actions_formats_and_the_tuned_parameters_with_defaults_and_ranges():
    _, body = text(docs()["skillbank:models/tao-train-rtdetr"])
    assert "gen_trt_engine" in body or "export" in body
    assert "coco" in body.lower()
    assert "`train.optim.lr`" in body and "`model.backbone`" in body
    assert "## Important Parameters" in body


def test_run_instructions_and_code_blocks_are_left_out():
    for doc in docs().values():
        _, body = text(doc)
        assert "```" not in body
        lowered = body.lower()
        assert "docker" not in lowered and "sbatch" not in lowered and "tao deploy" not in lowered
        assert "launcher" not in lowered and "kubectl" not in lowered
        assert "## Dataclass Schemas" not in body and "## Train Action Policy" not in body


def test_deploy_facts_go_to_tao_deploy_and_the_registry_marks_int8_per_model():
    generated = docs()
    assert generated["skillbank:deploy/tao-train-rtdetr"].collection == "tao-deploy"
    registry = Registry(_facts(converted().registry))
    gdino_int8 = registry.facts(FactKind.DEPLOY_SUPPORT, model="grounding_dino", precision="int8")
    rtdetr_int8 = registry.facts(FactKind.DEPLOY_SUPPORT, model="rtdetr", precision="int8")
    assert [fact.entry["supported"] for fact in gdino_int8] == [False]
    assert [fact.entry["supported"] for fact in rtdetr_int8] == [True]
    assert all(fact.entry["source"]["kind"] == "tao_skill_bank" for fact in registry.facts())


def test_the_registry_layer_is_a_valid_document_with_automl_parameter_ranges():
    document = converted().registry
    RegistryDocument.check(document)
    lr = [
        entry
        for entry in document["hparam_findings"]
        if entry["parameter"] == "train.optim.lr" and entry["model"] == "rtdetr"
    ]
    assert lr and "0.0001" in lr[0]["conditions"]


def test_data_skills_are_tao_data_cards():
    generated = docs()
    assert generated["skillbank:data/tao-validate-dataset-format"].collection == "tao-data"


def test_a_directory_that_is_not_a_skill_bank_is_refused(tmp_path):
    with pytest.raises(ValueError, match="skills/models"):
        convert_skill_bank(tmp_path, revision="x")


def _facts(document):
    from types import MappingProxyType

    from khai.core.cv.knowledge import Fact

    return [
        Fact(kind=kind, layer="site", entry=MappingProxyType(entry))
        for kind in FactKind
        for entry in document.get(kind.value, ())
    ]


def test_the_shipped_tao_questions_name_cards_the_conversion_makes():
    """Every TAO question searches the collection its expected card is in; the cards of the skills in the
    fixture (trimmed tao-skill-bank 7.3.1) are made by the conversion; the shipped set holds questions the
    knowledge base must not answer."""
    from khai.core.cv.knowledge.questions import load_questions

    questions = [question for question in load_questions() if question.id.startswith("t")]
    assert len(questions) >= 30
    folders = {"models": "tao-models", "deploy": "tao-deploy", "data": "tao-data"}
    made = docs()
    skills = {path.name for path in (ROOT / "skills").glob("*/*") if path.is_dir()}
    for question in questions:
        assert set(question.collections) <= set(folders.values()) <= set(COLLECTIONS)
        for source in question.expected_sources:
            folder, _, skill = source.removeprefix("skillbank:").partition("/")
            assert folders[folder] in question.collections, question.id
            if skill in skills:
                assert made[source].collection == folders[folder], question.id
    assert sum(not question.expected_sources for question in questions) >= 3
    assert any(source in made for question in questions for source in question.expected_sources)
