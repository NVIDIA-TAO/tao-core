# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KHAI's own knowledge: the cards generated from code (gear methods, Astra, workflows, the plan request and
intent, the data layout, model packs) and the hand-written Markdown, in the khai-models, khai-deft and
khai-gears collections."""

import pytest

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.knowledge import PLAN_BASE_STAGE, PLAN_STAGE, load_registry, written_docs
from khai.core.cv.schema.methods import PARAMS
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.harness.cv.knowledge_docs import COLLECTIONS, generate
from khai.integrations.knowledge.sources import SourceInput, parse_source


def docs():
    return {doc.source_id: doc for doc in generate(load_cv_defaults(), load_registry())}


def body(doc):
    parsed = parse_source(
        SourceInput(source_id=doc.source_id, source_version="v", name=doc.name, data=doc.markdown.encode())
    )
    return parsed.metadata, parsed.pages[0].text


def test_every_khai_collection_is_filled_and_every_doc_names_a_known_collection():
    generated = docs().values()
    assert {doc.collection for doc in generated} == set(COLLECTIONS)
    assert all(doc.collection in COLLECTIONS for doc in generated)
    assert all(doc.name.endswith(".md") and doc.source_id.startswith("khai:") for doc in generated)


def test_one_card_per_method_of_each_module_keyed_by_module_and_method():
    generated = docs()
    for module, methods in PARAMS.items():
        for method in methods:
            gear = "model" if module in ("nas", "distill", "quantize", "compile", "measure") else "data"
            assert f"khai:gears/{gear}/{module}/{method}" in generated
    # deterministic_v2 is both a gap analysis and a mining method: two cards
    assert {
        "khai:gears/data/gap_analysis/deterministic_v2",
        "khai:gears/data/mining/deterministic_v2",
    } <= set(generated)


def test_a_method_card_lists_every_parameter_with_its_meaning_and_site_default():
    metadata, text = body(docs()["khai:gears/data/gap_analysis/astra_attribute"])
    assert metadata["stage"] == "gap_analysis" and metadata["source_url"].endswith(
        "schema/methods/gap_analysis.py"
    )
    assert "verified by a VLM" in text
    for name in PARAMS["gap_analysis"]["astra_attribute"].model_fields:
        assert f"`{name}`" in text
    assert "| `max_calls` | 800 | VLM calls per analysis |" in text
    assert "default method of gap_analysis is `task_metrics`" in text


def test_the_astra_card_names_its_roles_from_the_code_and_its_limits():
    metadata, text = body(docs()["khai:gears/data/astra"])
    for role in ("astra_attribute", "agent", "astra_enhanced", "astra_direct", "agentic_edit"):
        assert role in text
    assert "800" in text and "gpt-6-astra" in text


def test_the_layout_card_names_every_role_its_aliases_and_the_pas_vocabulary():
    from khai.core.cv.vocab import ROLE_ALIASES, Role

    _, text = body(docs()["khai:deft/data-layout"])
    for role in Role:
        assert f"| `{role.value}` |" in text
    assert all(f"`{alias}`" in text for alias in ROLE_ALIASES)
    assert "vocab/" in text and "attribute_vocab.json" in text and "`astra_attribute`" in text


def test_one_card_per_predefined_workflow_with_its_steps():
    generated = docs()
    for name in predefined_workflows():
        assert f"khai:deft/workflows/{name}" in generated
    _, text = body(generated["khai:deft/workflows/deft_mining"])
    assert "DEFT loop, mining path (data gear)" in text
    for step in ("check_pool", "analyze", "route", "mine", "train", "keep_best"):
        assert f"`{step}`" in text


def test_the_recipe_card_shows_presets_variants_licence_evidence_and_alternatives():
    metadata, text = body(docs()["khai:models/siglip2-pas"])
    assert metadata["model"] == "siglip2-pas"
    for fragment in (
        "lora",
        "full_finetune",
        "siglip2-so400m-patch16-256",
        "Apache-2.0",
        "0.803",
        "siglip2_pas_alt_full_finetune",
    ):
        assert fragment in text


def test_each_preset_has_a_short_card_of_its_own_retrieved_whole():
    """PM R1: the LoRA preset's line split across two chunks, so its batch and epochs were found apart; a
    card per preset, under one chunk, carries every setting together."""
    generated = docs()
    _, text = body(generated["khai:models/siglip2-pas/presets/lora"])
    assert "(the default)" in text and "batch 64 with 8 accumulation steps" in text and "5 epochs" in text
    assert len(text) < 600
    _, pack = body(generated["khai:models/siglip2-pas"])
    assert "card khai:models/siglip2-pas/presets/full_finetune" in pack


def test_the_configuration_card_names_every_setting_by_its_path_with_defaults_and_preset_values():
    """Without the `model` tool the CV agent searched for the batch size three times and guessed
    `train.batch_size`, which the task check refused: the cards gave each preset's batch but not its path."""
    generated = docs()
    metadata, text = body(generated["khai:models/siglip2-pas/config"])
    assert metadata["model"] == "siglip2-pas"
    assert (
        "- `dataset.train.batch_size` (integer; at least 1): Samples per batch. KHAI default 64; "
        "preset `full_finetune` 16; preset `lora` 64. Shown in a plan proposal." in text
    )
    assert "- `train.precision` (one of fp16, fp32, bf16)" in text
    assert "## `dataset.train`" in text and "## Top-level settings" in text
    settings = [line for line in text.splitlines() if line.startswith("- `")]
    assert len(settings) == len({line.split("`")[1] for line in settings}) > 100
    _, pack = body(generated["khai:models/siglip2-pas"])
    assert "card khai:models/siglip2-pas/config" in pack


def test_the_request_card_gives_every_field_its_meaning_and_the_defaults_and_unfilled_fields():
    """Without `catalog` the CV agent had no budget default, no list of the fields nothing fills and no
    meaning of a composed workflow's intent: the request card carries them from the release's schema."""
    _, text = body(docs()["khai:deft/request"])
    assert '{"gpu_hours": 200, "wall_clock_s": 360000}' in text
    assert "Nothing in KHAI's defaults fills `deployment.device`, `deployment.runtime`" in text
    assert "data_gear `deft_mining`" in text
    fields = [line for line in text.splitlines() if line.startswith("- `")]
    assert all(not line.endswith("): ") for line in fields), [line for line in fields if line.endswith("): ")]
    for fragment in (
        "- `budget.gpu_hours` (optional; number, or none): GPU-hours of active Job time",
        "- `deployment.runtime` (required; one of trt, ort)",
        "- `kpi.objectives[].metric` (required; string)",
        "- `proxy`: the validation set",
        "- `augment` (data_gear):",
        "Not built yet:",
    ):
        assert fragment in text, fragment


def test_the_intent_card_gives_each_field_of_a_composed_workflow_its_meaning():
    _, text = body(docs()["khai:deft/intent"])
    assert "`workflow: {intent: {...}}`" in text
    assert "- `keep` (one of trained, better): `trained`: keep the trained checkpoint; `better`" in text
    assert "- `epochs` (integer): Training epochs (only with train)." in text
    assert len(text) < 2400  # one short card, retrieved whole
    _, request = body(docs()["khai:deft/request"])
    assert "card khai:deft/intent" in request


def test_the_recipe_card_names_the_operations_requirements_and_each_tasks_metrics():
    _, text = body(docs()["khai:models/siglip2-pas"])
    assert "Operations: `predict`, `evaluate`, `train`" in text
    assert "Runs on `cuda` with torch" in text
    assert "protocol `khai-retrieval-cosine-map.v2`" in text
    assert "- `retrieval_map`: Mean over queries of average precision of the cosine ranking. higher" in text


def test_a_configuration_passage_is_embedded_under_its_parent_path():
    from khai.integrations.knowledge.chunking import ChunkingConfig, chunk_source

    doc = docs()["khai:models/siglip2-pas/config"]
    parsed = parse_source(
        SourceInput(source_id=doc.source_id, source_version="v", name=doc.name, data=doc.markdown.encode())
    )
    chunks = chunk_source(parsed, ChunkingConfig())
    chunk = next(c for c in chunks if "- `dataset.train.batch_size`" in c.text)
    assert chunk.citation.heading_path == ("Configuration of the model pack `siglip2-pas`", "`dataset.train`")


def test_the_layout_card_opens_with_the_role_folders_and_that_other_layouts_are_not_converted():
    """PM F7: the retrieved first passage must carry the per-role tree and the conversion limit."""
    _, text = body(docs()["khai:deft/data-layout"])
    first = text[:600]
    assert "KHAI does not convert other layouts" in first and "<data>/" in first and "├── proxy/" in first


def test_each_astra_setting_has_its_own_card_with_the_khai_default():
    """A settings row shared its chunk with nine others and fell below the similarity floor."""
    _, text = body(docs()["khai:gears/data/astra/settings/image_side"])
    assert "longest image side sent to the VLM" in text and "KHAI default: 512" in text
    assert len(text) < 600


def test_cards_hold_the_release_defaults_never_a_sites():
    """A site's overrides change without a knowledge build: cards give KHAI's defaults and say a site may
    override them."""
    generated = docs()
    assert not any("on this site" in doc.markdown for doc in generated.values())
    _, text = body(generated["khai:gears/data/mining/knn_embedding"])
    assert "| Parameter | KHAI default | Meaning |" in text and "A site can override these defaults" in text


def test_a_comment_inside_a_member_wrapped_over_several_lines_is_its_meaning(tmp_path):
    from khai.harness.cv.knowledge_docs import _comments

    source = tmp_path / "vocab.py"
    source.write_text(
        "class Code:\n"
        "    WRAPPED = (\n"
        '        "wrapped"  # the meaning inside the parentheses\n'
        "    )\n"
        "    # the meaning above\n"
        '    ABOVE = "above"\n'
        '    BARE = "bare"\n'
    )
    assert _comments(source) == {
        ("Code", "WRAPPED"): "the meaning inside the parentheses",
        ("Code", "ABOVE"): "the meaning above",
    }


def test_findings_are_shipped_reviewed_documents_with_conditions():
    findings = [doc for doc in written_docs() if "/findings/" in doc.source_id]
    assert {doc.collection for doc in findings} == {"khai-models", "khai-gears"}
    for doc in findings:
        metadata, text = body(doc)
        assert metadata["verified_at"] and "Conditions" in text


def test_a_written_card_is_its_path_in_its_subject_folder(tmp_path):
    """A new model's knowledge is Markdown files in models/<model>/: no code."""
    (tmp_path / "models" / "new-model").mkdir(parents=True)
    (tmp_path / "models" / "new-model" / "tuning.md").write_text("---\nmodel: new-model\n---\n# Tuning\n")
    (tmp_path / "gears" / "data").mkdir(parents=True)
    (tmp_path / "gears" / "data" / "note.md").write_text("# Note\n")
    (tmp_path / "models" / "new-model" / "image.png").write_bytes(b"not read")
    assert [(doc.source_id, doc.collection, doc.name) for doc in written_docs(tmp_path)] == [
        ("khai:gears/data/note", "khai-gears", "gears/data/note.md"),
        ("khai:models/new-model/tuning", "khai-models", "models/new-model/tuning.md"),
    ]


@pytest.mark.parametrize("path", ["loose.md", "formats/x.md"])
def test_a_written_card_outside_a_subject_folder_is_refused(tmp_path, path):
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text("# Card\n")
    with pytest.raises(ValueError, match="not in a knowledge folder"):
        written_docs(tmp_path)


def test_the_plan_stage_marks_the_cards_a_plan_is_written_from():
    """The CV agent's context holds the plan-stage cards each time it plans; the configuration reference,
    gear methods and Astra are searched."""
    cards = (*docs().values(), *written_docs())
    planning = {doc.source_id for doc in cards if body(doc)[0].get("stage") == PLAN_STAGE}
    models = [doc for doc in cards if doc.collection == "khai-models"]
    packs = {doc.source_id for doc in models if doc.name.count("/") == 1}
    presets = {doc.source_id for doc in cards if "/presets/" in doc.source_id}
    assert "khai:models/siglip2-pas/presets/lora" in presets
    assert planning == {
        "khai:deft/data-layout",
        "khai:deft/intent",
        *(f"khai:deft/workflows/{name}" for name in predefined_workflows()),
        *packs,
        *presets,
        "khai:models/siglip2-pas/findings/deft-pas-light-augmentation-and-gap-methods",
    }


def test_every_plan_reads_the_request_defaults_card_whole():
    """It is in the CV agent's context whatever the request: the default workflow and its settings block,
    rounds, methods and budget; short, so two passages hold it."""
    cards = (*docs().values(), *written_docs())
    base = [doc for doc in cards if body(doc)[0].get("stage") == PLAN_BASE_STAGE]
    assert [doc.source_id for doc in base] == ["khai:deft/defaults"]
    _, text = body(base[0])
    for fragment in (
        "- Workflow: `deft_mining`, its settings block `deft_mining`",
        "- DEFT loops: 1, the block's `iterations`",
        "- Methods: gap_analysis `task_metrics`, mining `knn_embedding`",
        "- Budget: 200 GPU-hours, at most 360000 s.",
    ):
        assert fragment in text, fragment
    assert len(text) < 1000


def test_generation_is_deterministic():
    first = [(doc.source_id, doc.markdown) for doc in generate(load_cv_defaults(), load_registry())]
    assert first == [(doc.source_id, doc.markdown) for doc in generate(load_cv_defaults(), load_registry())]


def test_source_ids_and_file_names_are_unique():
    generated = generate(load_cv_defaults(), load_registry())
    assert len({doc.source_id for doc in generated}) == len(generated)
    assert len({(doc.collection, doc.name) for doc in generated}) == len(generated)


def test_the_shipped_questions_point_at_cards_in_known_collections():
    from khai.core.cv.knowledge.questions import load_questions

    questions = [question for question in load_questions() if question.id.startswith("q")]
    sources = set(docs()) | {doc.source_id for doc in written_docs()}
    assert len(questions) >= 80
    for question in questions:
        assert set(question.collections) <= set(COLLECTIONS)
        assert set(question.expected_sources) <= sources, question.id
    kinds = {question.kind for question in questions}
    assert {"model", "tradeoff", "deploy", "alternative", "workflow", "method", "unanswerable"} <= kinds
    assert sum(not question.expected_sources for question in questions) >= 10


def test_an_invalid_question_set_is_refused(tmp_path):
    import pytest

    from khai.core.cv.knowledge.questions import load_questions

    bad = tmp_path / "q.yaml"
    bad.write_text(
        "schema_version: 1\nquestions:\n- "
        "{id: a, kind: method, question: q, collections: [], expected_sources: []}\n"
    )
    with pytest.raises(ValueError):
        load_questions(bad)
