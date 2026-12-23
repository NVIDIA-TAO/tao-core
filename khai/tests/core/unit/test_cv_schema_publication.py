# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image-owned file schemas remain exportable on hosts that have no gear package installed."""

import json

import pytest

from khai.core.cv.__main__ import main
from khai.core.cv.schema import SCHEMAS, export_schemas
from khai.core.cv.workflows.declarations import Declarations

NAME = "example-result.v1"
SCHEMA = {"$id": f"khai.cv.{NAME}", "type": "object", "required": ["count"],
          "properties": {"count": {"type": "integer", "minimum": 0}}, "additionalProperties": False}


def test_the_cli_exports_the_described_union_without_loading_any_gear_code(tmp_path, capsys):
    image = tmp_path / "image.json"
    image.write_text(json.dumps({
        "capabilities": {"gears": {"external-image": {"schemas": {NAME: SCHEMA}}}},
    }))
    target = tmp_path / "published"
    main(["schemas", "--out", str(target), "--describe", str(image)])
    assert set(json.loads(capsys.readouterr().out)) == set(SCHEMAS) | {NAME}
    assert json.loads((target / f"{NAME}.json").read_text()) == SCHEMA
    baseline = tmp_path / "core-only"
    export_schemas(baseline)
    for name in SCHEMAS:
        assert (target / f"{name}.json").read_bytes() == (baseline / f"{name}.json").read_bytes()


def test_an_image_cannot_override_a_core_schema_even_with_an_identical_body(tmp_path):
    target = tmp_path / "unwritten"
    with pytest.raises(ValueError, match="override core schema"):
        export_schemas(target, {next(iter(SCHEMAS)): SCHEMA})
    assert not target.exists()


@pytest.mark.parametrize("name", ["../escaped", "/absolute", "..", "bad/name", "bad\\name", ""])
def test_untrusted_schema_names_cannot_escape_the_output_directory(tmp_path, name):
    with pytest.raises(ValueError, match="invalid schema name"):
        export_schemas(tmp_path / "unwritten", {name: SCHEMA})
    assert not (tmp_path / "unwritten").exists()


def test_duplicate_public_names_name_both_images():
    declared = Declarations.model_validate({
        "gears": {
            "first-image": {"schemas": {NAME: SCHEMA}},
            "second-image": {"schemas": {NAME: SCHEMA}},
        },
    })
    with pytest.raises(ValueError, match=f"{NAME}.*first-image and second-image"):
        declared.schemas()


def test_image_schemas_cannot_trigger_external_schema_lookups():
    with pytest.raises(ValueError, match="document-local schema references"):
        Declarations.model_validate({
            "gears": {"external-image": {"schemas": {NAME: {"$ref": "https://invalid.example/schema"}}}},
        })
