# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registry facts in the catalog (performance evidence, licence) and the site's licence policy."""

import copy
import json

from harness_support import BINDINGS, TASK, checkpoint, site

from khai.core.contracts.scope import AccessScope
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.knowledge import Registry
from khai.core.cv.vocab import ErrorCode
from khai.harness.cv.context import CvContext
from khai.harness.cv.knowledge import catalog_records
from khai.harness.cv.planner.feasibility import teacher_issues
from khai.harness.cv.planner.model_catalog import CvModelCatalog

PAS = {"id": "pas", "model": "siglip2-pas", "checkpoint": checkpoint("pas")}


def pas_site(**defaults) -> CvContext:
    context = site([*BINDINGS, PAS])
    if defaults:
        merged = load_cv_defaults({"planner": {"knowledge": defaults}})
        context = CvContext(context.bindings, defaults=merged)
    return context


def row(context, key):
    return next(summary for summary in CvModelCatalog(context).summaries() if summary["id"] == key)


def test_a_catalog_row_carries_the_models_measured_evidence_and_licence_with_fact_ids():
    pas = row(pas_site(), "pas")
    evidence = pas["performance_evidence"]
    assert [item["id"] for item in evidence] == ["siglip2_pas_lora_pas_v31"]
    assert evidence[0]["value"] == 0.803 and evidence[0]["baseline"]["value"] == 0.741
    assert pas["licence"]["licence_id"] == "Apache-2.0" and pas["licence"]["id"] == "siglip2_pas_licence"


def test_a_model_the_registry_does_not_know_has_no_evidence_and_an_unknown_licence():
    other = row(pas_site(), BINDINGS[0]["id"])
    assert other["performance_evidence"] == [] and other["licence"] is None


def test_an_invalid_site_registry_leaves_the_catalog_up_with_the_error_on_each_row(tmp_path):
    """QA2: a malformed site registry turned the catalog knowledge off until a restart."""
    (tmp_path / "bad.yaml").write_text("schema_version: 1\nbenchmarks: [{id: x}]\n")
    pas = row(pas_site(registry_dir=str(tmp_path)), "pas")
    assert pas["performance_evidence"] == [] and pas["licence"] is None
    assert "bad.yaml" in pas["knowledge_error"]


def test_the_cv_catalog_record_shows_the_evidence_and_the_licence_to_the_agent():
    records = catalog_records(CvModelCatalog(pas_site()), AccessScope(user_id="u", workspace_id="w"))
    content = json.loads(next(record.content for record in records if record.model == "pas"))
    assert content["performance evidence"][0]["id"] == "siglip2_pas_lora_pas_v31"
    assert content["licence"]["licence_id"] == "Apache-2.0"


def _request():
    request = copy.deepcopy(TASK)
    request["task"] = ["embedding.retrieval.v1"]
    return request


def test_the_default_licence_policy_accepts_every_shipped_model():
    issues = teacher_issues(pas_site(), "pas", _request())
    assert all(
        issue["code"] not in (ErrorCode.LICENCE_NOT_ALLOWED, ErrorCode.LICENCE_UNKNOWN) for issue in issues
    )


def test_a_site_that_allows_only_some_licences_refuses_a_teacher_under_another():
    context = pas_site(licences={"allowed": ["MIT"], "require_known": False})
    issues = teacher_issues(context, "pas", _request())
    refused = [issue for issue in issues if issue["code"] == ErrorCode.LICENCE_NOT_ALLOWED]
    assert refused and "Apache-2.0" in refused[0]["message"] and "MIT" in refused[0]["message"]


def test_a_site_that_requires_a_known_licence_refuses_a_model_without_one():
    context = pas_site(licences={"allowed": None, "require_known": True})
    context.knowledge = Registry(())  # a registry that knows no licence
    issues = teacher_issues(context, "pas", _request())
    assert [issue["code"] for issue in issues if issue["code"] == ErrorCode.LICENCE_UNKNOWN] == [
        ErrorCode.LICENCE_UNKNOWN
    ]


def test_a_site_file_sets_its_registry_layer_and_licence_policy(tmp_path):
    import pytest
    import yaml

    from khai.core.errors import ValidationError
    from khai.harness.cv.loop.session import load_site

    layer = tmp_path / "knowledge"
    layer.mkdir()
    (layer / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "licences": [
                    {
                        "id": "segformer_licence",
                        "model": "segformer",
                        "licence_id": "LicenseRef-Site",
                        "commercial_use": "no",
                        "source": {"kind": "document", "ref": "site legal review"},
                        "verified_at": "2026-12-09",
                        "verified_by": "site",
                    }
                ],
            }
        )
    )
    site_file = tmp_path / "site.json"
    site_file.write_text(
        json.dumps(
            {
                "knowledge": {
                    "registry_dir": "knowledge",
                    "licences": {"allowed": ["Apache-2.0"], "require_known": True},
                }
            }
        )
    )
    context = load_site(site_file)
    assert context.registry().licence("segformer")["licence_id"] == "LicenseRef-Site"
    assert context.defaults["planner"]["knowledge"]["licences"]["require_known"] is True
    site_file.write_text(json.dumps({"knowledge": {"registry": "knowledge"}}))
    with pytest.raises(ValidationError):
        load_site(site_file)
