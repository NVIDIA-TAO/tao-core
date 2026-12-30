# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Component request contracts enforce what they document, in the model and in the published JSON Schema."""

import pytest

from khai.core.cv.schema import PackManifest, kind_schemas
from khai.core.cv.schema.components import TrainRequest
from khai.core.validation import validate_json

REF = {"uri": "cache://x", "sha256": "a" * 64, "schema": "dataset"}
SELECTION = {
    "schema_version": 1,
    "count": 1,
    "sample_ids": ["s1"],
    "pool": REF,
    "training_manifest": REF,
    "provenance": {},
}
BASE = {"schema_version": 1, "checkpoint": REF, "validation": REF}
VALID = [{**BASE, "training": REF}, {**BASE, "pool": REF, "selection": SELECTION}]
INVALID = [
    BASE,
    {**BASE, "pool": REF},
    {**BASE, "selection": SELECTION},
    {**BASE, "training": REF, "pool": REF},
    {**BASE, "training": REF, "pool": REF, "selection": SELECTION},
]


@pytest.mark.parametrize("request_", VALID)
def test_a_train_request_takes_a_training_set_or_a_pool_selection(request_):
    TrainRequest.check(request_)
    validate_json(request_, kind_schemas("trainer")[0])


@pytest.mark.parametrize("request_", INVALID)
def test_a_train_request_needs_exactly_one_source(request_):
    with pytest.raises(ValueError, match="training"):
        TrainRequest.check(request_)
    with pytest.raises(ValueError):
        validate_json(request_, kind_schemas("trainer")[0])


GENERATED = {"schema_version": 1, "count": 2, "sample_ids": ["g1", "g2"], "dataset": REF, "provenance": {}}
NOTHING = {**GENERATED, "count": 0, "sample_ids": [], "dataset": None, "provenance": {"reason": "it mines"}}


@pytest.mark.parametrize("source", [{"training": REF}, {"pool": REF, "selection": SELECTION}])
def test_a_train_request_trains_on_the_synthetic_sets_with_its_source(source):
    request_ = {**BASE, **source, "generated": [GENERATED, NOTHING]}
    TrainRequest.check(request_)
    validate_json(request_, kind_schemas("trainer")[0])
    with pytest.raises(ValueError, match="training"):
        TrainRequest.check({**BASE, "generated": [GENERATED]})  # synthetic rows are not a source alone
    with pytest.raises(ValueError):
        unreferenced = {**GENERATED, "dataset": "file:///rows"}
        validate_json({**request_, "generated": [unreferenced]}, kind_schemas("trainer")[0])


ROUTING = {
    "schema_version": 1,
    "task_profile": "attributes.pas.v1",
    "report_digest": "b" * 64,
    "rules_digest": "c" * 64,
    "status": "proposed",
    "decisions": [],
    "choice": {
        "actions": ["mine", "generate"],
        "share": 0.75,
        "reason": "RC-01, advised generate and made by the generator, hold 75% of the open failures",
        "causes": [{"cause": "RC-01", "name": "shoe color=black", "failures": 30}],
        "ledger": REF,
    },
}


@pytest.mark.parametrize("namespace", ["round-2", "r", "a" * 32])
def test_a_generate_request_names_the_rounds_routing_and_a_namespace(namespace):
    inputs, outputs = kind_schemas("generator")
    validate_json({"schema_version": 1, "routing": ROUTING, "namespace": namespace}, inputs)
    validate_json(GENERATED, outputs)
    validate_json(NOTHING, outputs)


@pytest.mark.parametrize("namespace", ["", "Round-2", "2nd", "round_2", "a" * 33])
def test_a_namespace_keeps_to_the_ids_it_prefixes(namespace):
    with pytest.raises(ValueError):
        request_ = {"schema_version": 1, "routing": ROUTING, "namespace": namespace}
        validate_json(request_, kind_schemas("generator")[0])


def test_a_round_choice_names_its_steps_mine_or_generate_with_its_share():
    inputs = kind_schemas("generator")[0]
    for actions in (["generate"], [], ["mine"]):
        routing = {**ROUTING, "choice": {**ROUTING["choice"], "actions": actions}}
        validate_json({"schema_version": 1, "routing": routing, "namespace": "r2"}, inputs)
    wrong = ({"actions": ["augment"]}, {"actions": "mine"}, {"action": "mine"})
    for choice in (*wrong, {"share": 1.5}, {"reason": ""}):
        routing = {**ROUTING, "choice": {**ROUTING["choice"], **choice}}
        with pytest.raises(ValueError):
            validate_json({"schema_version": 1, "routing": routing, "namespace": "r2"}, inputs)


def test_a_chosen_cause_made_through_an_attribute_group_names_its_failure_type():
    inputs = kind_schemas("generator")[0]
    typed = {"cause": "RC-03", "name": "shoe color=black", "failures": 12, "cause_name": "Footwear mismatch"}
    routing = {**ROUTING, "choice": {**ROUTING["choice"], "causes": [typed]}}
    validate_json({"schema_version": 1, "routing": routing, "namespace": "r2"}, inputs)
    with pytest.raises(ValueError):
        routing = {**ROUTING, "choice": {**ROUTING["choice"], "causes": [{**typed, "cause_name": ""}]}}
        validate_json({"schema_version": 1, "routing": routing, "namespace": "r2"}, inputs)


def test_a_pack_manifest_names_its_tasks_and_has_no_legacy_task_profile(catalog_manifests):
    manifest = catalog_manifests["probe_model"]
    PackManifest.check(manifest)
    single = {key: value for key, value in manifest.items() if key != "tasks"}
    for invalid in (
        single,
        {**single, "task_profile": manifest["tasks"][0]},
        {**manifest, "task_profile": "x.y.v1"},
    ):
        with pytest.raises(ValueError):
            PackManifest.check(invalid)


ANALYSIS_CONTEXT = {
    "dataset_role": "proxy", "checkpoint": REF, "dataset": REF, "predictions": REF, "protocol": "p"
}
ANALYSIS = {"schema_version": 1, "task_profile": "embedding.retrieval.v1", "records": [{"sample_id": "s1"}]}


@pytest.mark.parametrize("context", [ANALYSIS_CONTEXT, {**ANALYSIS_CONTEXT, "snapshot": REF}])
def test_an_analysis_context_may_name_the_proxy_snapshot_whose_images_an_analysis_reads(context):
    request_ = {**ANALYSIS, "context": context}
    validate_json(request_, kind_schemas("analyzer")[0])


@pytest.mark.parametrize("snapshot", [{"uri": "cache://x"}, "cache://x", {**REF, "extra": 1}])
def test_an_analysis_context_snapshot_is_a_reference(snapshot):
    with pytest.raises(ValueError):
        request_ = {**ANALYSIS, "context": {**ANALYSIS_CONTEXT, "snapshot": snapshot}}
        validate_json(request_, kind_schemas("analyzer")[0])


EVALUATION = {"schema_version": 1, "metrics": {"m": 0.5}, "protocol": "p", "predictions": REF, "assets": [],
              "provenance": {}}
ANALYSIS = {"schema_version": 1, "task_profile": "embedding.retrieval.v1",
            "context": {"dataset_role": "proxy", "checkpoint": REF, "dataset": REF, "predictions": REF,
                        "protocol": "p", "embeddings": REF}}


@pytest.mark.parametrize("result", [{**EVALUATION, "embeddings": None},
                                    {**EVALUATION, "embeddings": REF, "analysis_request": ANALYSIS}])
def test_an_evaluation_always_names_its_embeddings_null_when_the_model_has_none(result):
    validate_json(result, kind_schemas("evaluator")[1])


def test_an_evaluation_without_its_embeddings_is_refused():
    with pytest.raises(ValueError):
        validate_json(EVALUATION, kind_schemas("evaluator")[1])
