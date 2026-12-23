# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Gear phase 1 contracts (KHAI-399): export.json, the exporter component and the
``quantize`` workflow. The quantizer's request and result classes are the model stack's
(its own repository holds them).
"""

from copy import deepcopy

import pytest

from khai.core.cv.schema import SCHEMAS, PackJob, PackResult
from khai.core.cv.schema.components import Exported
from khai.core.cv.schema.export import (
    EXPORT_SCHEMA,
    ExportMetadata,
    parse_export_metadata,
    read_export,
)
from khai.core.cv.schema.request import canonical_role
from khai.core.cv.vocab import Role
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.core.cv.workflows.steps import step_gives, step_needs, step_roles, step_type
from khai.core.cv.workflows.validate import check_workflow
from khai.core.validation import validate_json

SHA = "a" * 64
QSHA = "b" * 64
REF = {"uri": "cache://x", "sha256": SHA, "schema": "model-checkpoint"}
QREF = {"uri": "cache://q", "sha256": QSHA, "schema": "model-checkpoint-quantized"}
CALIBRATION = {"dataset": "c" * 64, "role": "calibration", "samples": 512, "algorithm": "max"}


def _file(path, digest="d"):
    return {"path": path, "sha256": digest * 64, "size_bytes": 10}


# A SigLIP2-PAS INT8 export: separate towers at 256 px, uint8 images normalized in the graph, tokenized text.
EXPORT = {
    "schema": EXPORT_SCHEMA,
    "model": "siglip2-pas",
    "format": "onnx",
    "opset_version": 17,
    "dimensions": {"batch": {"min": 1, "opt": 8, "max": 32}},
    "source": QSHA,
    "producer": {
        "package": "khai-pytorch",
        "version": "0.1.0",
        "libraries": {"torch": "2.9", "modelopt": "0.37"},
    },
    "graphs": [
        {
            "name": "vision",
            "file": _file("vision.onnx"),
            "external_data": [_file("vision.onnx.data", "e")],
            "inputs": [
                {"name": "pixels", "dtype": "uint8", "shape": ["batch", 3, 256, 256], "role": "image"}
            ],
            "outputs": [
                {"name": "image_embeds", "dtype": "float32", "shape": ["batch", 1152], "role": "embedding"}
            ],
            "preprocess": [
                {
                    "kind": "image",
                    "input": "pixels",
                    "height": 256,
                    "width": 256,
                    "resize": "bilinear",
                    "antialias": True,
                    "normalize": {"in_graph": True, "scale": 1 / 255, "mean": [0.5] * 3, "std": [0.5] * 3},
                }
            ],
            "embeddings": [{"id": "siglip2-pas", "output": "image_embeds", "dim": 1152, "normalized": True}],
        },
        {
            "name": "text",
            "file": _file("text.onnx", "f"),
            "inputs": [{"name": "input_ids", "dtype": "int64", "shape": ["batch", 64], "role": "input_ids"}],
            "outputs": [
                {"name": "text_embeds", "dtype": "float32", "shape": ["batch", 1152], "role": "embedding"}
            ],
            "preprocess": [
                {"kind": "text", "input_ids": "input_ids", "tokenizer": "tokenizer", "max_length": 64}
            ],
            "embeddings": [{"id": "siglip2-pas", "output": "text_embeds", "dim": 1152, "normalized": True}],
        },
    ],
    "sidecars": [_file("tokenizer/tokenizer.json", "1")],
    "quantization": {
        "precision": "int8",
        "method": "ptq_int8",
        "tool": "modelopt",
        "tool_version": "0.37",
        "explicit": True,
        "excluded": ["text_model.*"],
        "calibration": CALIBRATION,
        "checkpoint": QSHA,
    },
    "validation": {"onnx_checker": True},
}


def _with(path, value):
    """A copy of ``EXPORT`` with the item at ``path`` (keys and list indexes) set to ``value``."""
    document = deepcopy(EXPORT)
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return document


def test_a_quantized_two_tower_export_is_valid_in_the_model_and_its_published_schema():
    parsed = parse_export_metadata(EXPORT)
    assert isinstance(parsed, ExportMetadata)
    assert parsed.graphs[0].preprocess[0].normalize.in_graph
    validate_json(EXPORT, ExportMetadata.model_json_schema(by_alias=True))
    assert SCHEMAS["export-metadata.v1"] is ExportMetadata


def test_the_current_shape_round_trips_through_the_wire_document():
    parsed = parse_export_metadata(EXPORT)
    assert parse_export_metadata(parsed.model_dump(mode="json", by_alias=True)) == parsed


def test_an_unquantized_export_has_no_quantization_and_comes_from_any_checkpoint():
    document = {**_with(("source",), SHA), "quantization": None}
    assert parse_export_metadata(document).quantization is None


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("graphs", 0, "inputs", 0, "dtype"), "float32", "needs a uint8"),
        (("graphs", 0, "preprocess", 0, "normalize", "in_graph"), False, "needs the normalization"),
        (("graphs", 0, "file", "path"), "../vision.onnx", "relative path"),
        (("graphs", 0, "file", "path"), "/tmp/vision.onnx", "relative path"),
        (("graphs", 1, "file", "path"), "vision.onnx", "listed once"),
        (("graphs", 1, "name"), "vision", "names must be unique"),
        (("graphs", 0, "embeddings", 0, "output"), "missing", "are not outputs"),
        (("graphs", 0, "preprocess", 0, "input"), "missing", "unknown inputs"),
        (("graphs", 1, "preprocess", 0, "tokenizer"), "vocab", "not among the sidecars"),
        (("opset_version",), 12, "needs opset 13"),
        (("source",), SHA, "from its quantized checkpoint"),
        (("dimensions",), {}, "named dimensions must match"),
        (("dimensions", "batch", "opt"), 40, "min <= opt <= max"),
        (("dimensions", "seq"), {"min": 1, "opt": 8, "max": 32}, "named dimensions must match"),
        (("quantization", "calibration"), None, "calibration"),
        (("quantization", "explicit"), False, "explicit"),
        (("quantization", "precision"), "fp16", "not calibrated"),
        (("quantization", "calibration", "algorithm"), "percentile", "percentile"),
        (("validation", "onnx_checker"), False, "onnx_checker"),
    ],
)
def test_export_metadata_rejects_inconsistent_documents(path, value, match):
    with pytest.raises(ValueError, match=match):
        parse_export_metadata(_with(path, value))


def test_a_plugin_sidecar_must_be_a_sidecars_entry():
    plugin = {"name": "trt_ops", "version": "1.0", "sidecar": "lib/trt_ops.so"}
    with pytest.raises(ValueError, match="not among the sidecars"):
        parse_export_metadata(_with(("plugins",), [plugin]))
    document = _with(("sidecars",), [*_files(), _file("lib/trt_ops.so", "2")])
    document["plugins"] = [plugin]
    assert parse_export_metadata(document).plugins[0].name == "trt_ops"


def _files():
    return [deepcopy(entry) for entry in EXPORT["sidecars"]]


def test_export_metadata_of_another_schema_is_rejected():
    for schema in ("khai.export.v3", None):
        with pytest.raises(ValueError, match="Unsupported export metadata schema"):
            parse_export_metadata({**EXPORT, "schema": schema})
    with pytest.raises(ValueError, match="Unsupported export metadata schema"):
        parse_export_metadata([EXPORT])


def test_read_export_upgrades_a_static_batch_size_document():
    """A ``khai.export.v1`` document in the released batch-size form (a ``batch_size``, no named
    ``dimensions``) is found by its fields and upgrades."""
    document = deepcopy(EXPORT)
    document["batch_size"] = 4
    del document["dimensions"]
    for graph in document["graphs"]:
        for tensor in (*graph["inputs"], *graph["outputs"]):
            tensor["shape"][0] = 4

    upgraded = read_export(document)

    assert upgraded.schema_ == EXPORT_SCHEMA
    assert upgraded.dimensions == {}
    assert upgraded.graphs[0].inputs[0].shape[0] == 4


def test_read_export_upgrades_a_dynamic_batch_size_document():
    document = deepcopy(EXPORT)
    document["batch_size"] = -1
    del document["dimensions"]

    upgraded = read_export(document)

    assert upgraded.dimensions["batch"].model_dump() == {"min": 1, "opt": 8, "max": 32}
    assert all(
        tensor.shape[0] == "batch"
        for graph in upgraded.graphs
        for tensor in (*graph.inputs, *graph.outputs)
    )


def test_read_export_rejects_a_newer_schema():
    with pytest.raises(ValueError, match="Unsupported export metadata schema"):
        read_export({**EXPORT, "schema": "khai.export.v3"})
    with pytest.raises(ValueError, match="Unsupported export metadata schema"):
        read_export([EXPORT])


def test_the_exporter_takes_a_checkpoint_and_returns_export_json_with_its_files():
    schema = declarations().components()["model.export"]["request"]
    validate_json({"schema_version": 1, "checkpoint": QREF}, schema)
    metadata = {**REF, "schema": "model-export-metadata"}
    Exported.check(
        {
            "schema_version": 1,
            "metadata": metadata,
            "files": [{**REF, "schema": "model-onnx"}],
            "provenance": {},
        }
    )
    with pytest.raises(ValueError):
        Exported.check({"schema_version": 1, "metadata": metadata, "files": [], "provenance": {}})
    assert schema["properties"]["checkpoint"]


def test_the_quantize_workflow_scores_fits_then_exports_without_a_deployment():
    workflow = predefined_workflows()["quantize"]
    assert "deployment" not in workflow.get("required_settings", [])
    assert [step["step"] for step in workflow["baseline"]] == ["evaluate"]
    fit, export = workflow["final"]
    assert (fit["step"], export["step"]) == ("fit", "export")
    assert step_roles(fit) == {Role.CALIBRATION.value}
    assert step_needs(export) == ["checkpoint"] and step_gives(export) == ["exported"]
    assert workflow["settings"]["actions"]["default"] == ["int8", "mixed_precision", "fp16"]
    assert step_type("export").kind == "exporter" and step_type("export").operation == "export"


@pytest.mark.parametrize("actions", [["student"], ["stop"], [], ["int8", "int8"]])
def test_fit_actions_are_distinct_quantizing_rungs(actions):
    workflow = deepcopy(predefined_workflows()["quantize"])
    workflow["final"][0] = {**workflow["final"][0], "actions": actions}
    with pytest.raises(ValueError, match="actions"):
        check_workflow(workflow)


def test_compress_still_fits_against_its_deployment():
    compress = predefined_workflows()["compress"]
    assert compress["gate"][0]["deployment"] == {"$setting": "deployment"}
    assert "deployment" in compress["required_settings"]


def test_calibration_is_a_dataset_role():
    assert canonical_role("calib") == Role.CALIBRATION.value


def test_a_quantize_job_carries_calibration_data_and_its_result_the_quantization_file():
    job = {
        "contract_version": 1,
        "operation": "quantize",
        "model": "siglip2-pas",
        "pack": "siglip2_pas",
        "checkpoint": "model.pth",
        "config": {},
        "output": "out",
        "calibration": {"manifest": "calibration/annotations.jsonl", "images": "calibration/images"},
    }
    PackJob.check(job)
    PackResult.check(
        {
            "contract_version": 1,
            "operation": "quantize",
            "model": "siglip2-pas",
            "task_profile": "embedding.retrieval",
            "status": "succeeded",
            "checkpoint": "model.quantized.pth",
            "quantization": "quantization.json",
        }
    )
