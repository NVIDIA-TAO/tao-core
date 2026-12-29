# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Gear phase 1 contracts (KHAI-399): export.json, the quantizer / exporter / fitter components,
the quantize method params and the ``quantize`` workflow.
"""

from copy import deepcopy

import pytest

from khai.core.cv.schema import SCHEMAS, PackJob, PackResult, kind_schemas
from khai.core.cv.schema.components import (
    Exported,
    ExportRequest,
    Fitted,
    GraphEdited,
    GraphEditRequest,
    Quantized,
    QuantizeRequest,
)
from khai.core.cv.schema.export import (
    EXPORT_SCHEMA,
    ExportMetadata,
    parse_export_metadata,
)
from khai.core.cv.schema.methods import params_model
from khai.core.cv.schema.request import canonical_role
from khai.core.cv.vocab import Module, Role, StopCause, stop_reason
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.core.cv.workflows.steps import step_gives, step_needs, step_roles, step_type
from khai.core.cv.workflows.validate import check_workflow
from khai.core.validation import validate_json

SHA = "a" * 64
QSHA = "b" * 64
REF = {"uri": "cache://x", "sha256": SHA, "schema": "model-checkpoint"}
QREF = {"uri": "cache://q", "sha256": QSHA, "schema": "model-checkpoint-quantized"}
DATA = {"uri": "cache://d", "sha256": "c" * 64, "schema": "khai.dataset.v1"}
CALIBRATION = {"dataset": "c" * 64, "role": "calibration", "samples": 512, "algorithm": "max"}


def _file(path, digest="d"):
    return {"path": path, "sha256": digest * 64, "size_bytes": 10}


# A SigLIP2-PAS INT8 export: separate towers at 256 px, uint8 images normalized in the graph, tokenized text.
EXPORT = {
    "schema": EXPORT_SCHEMA,
    "model": "siglip2-pas",
    "format": "onnx",
    "opset_version": 17,
    "batch_size": -1,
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
        "method": "ptq",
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
        (("batch_size",), 0, "dynamic"),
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


def test_export_metadata_of_another_schema_is_rejected():
    for schema in ("khai.export.v2", None):
        with pytest.raises(ValueError, match="Unsupported export metadata schema"):
            parse_export_metadata({**EXPORT, "schema": schema})
    with pytest.raises(ValueError, match="Unsupported export metadata schema"):
        parse_export_metadata([EXPORT])


def test_a_quantize_request_names_its_calibration_data_with_its_role():
    base = {"schema_version": 1, "model": "siglip2-pas", "pack": "", "config": {}, "checkpoint": REF}
    calibrated = {**base, "calibration": DATA, "calibration_role": "calibration"}
    QuantizeRequest.check(base)
    QuantizeRequest.check(calibrated)
    validate_json(calibrated, kind_schemas("quantizer")[0])
    with pytest.raises(ValueError, match="given together"):
        QuantizeRequest.check({**base, "calibration": DATA})
    with pytest.raises(ValueError, match="precision"):  # the method's params give it
        QuantizeRequest.check({**calibrated, "precision": "int8"})


TENSOR = {"uri": "cache://t", "sha256": "e" * 64, "schema": "model-input-tensor"}
EXPORTED = {
    "schema_version": 1,
    "metadata": {**REF, "schema": "model-export-metadata"},
    "files": [{**REF, "schema": "model-onnx"}],
    "provenance": {},
}


def _sample(name):
    return {"id": name, "inputs": {"left_image": TENSOR, "right_image": TENSOR}}


def test_a_quantize_request_takes_an_export_with_its_own_calibration_samples():
    request = {
        "schema_version": 1,
        "model": "fast-foundation-stereo",
        "exported": EXPORTED,
        "samples": [_sample("scene_1"), _sample("scene_2")],
    }
    QuantizeRequest.check(request)
    validate_json(request, kind_schemas("quantizer")[0])
    QuantizeRequest.check({**request, "graphs": ["model"]})
    QuantizeRequest.check({**request, "samples": []})
    dataset = {"calibration": DATA, "calibration_role": "calibration"}
    checkpoint = {**{key: request[key] for key in ("schema_version", "model", "samples")}, "checkpoint": REF}
    for wrong, match in (
        ({**request, "checkpoint": REF}, "one of them"),
        ({key: value for key, value in request.items() if key != "exported"}, "one of them"),
        ({**request, **dataset}, "not on a calibration dataset"),
        ({**request, "samples": [_sample("scene_1")] * 2}, "given once"),
        ({**checkpoint, **dataset}, "belong to an export"),
    ):
        with pytest.raises(ValueError, match=match):
            QuantizeRequest.check(wrong)


def test_a_quantized_result_is_a_checkpoint_or_an_export_with_its_quantized_nodes():
    node = {
        "graph": "model",
        "node": "/cost_agg/conv1_up/conv/ConvTranspose",
        "op_type": "ConvTranspose",
        "activations": {"/relu": 9.868},
        "weight_axis": 1,
    }
    result = {
        "schema_version": 1,
        "exported": EXPORTED,
        "precision": "int8",
        "method": "ptq",
        "default_precision": "fp16",
        "layers": [{"match": ["/cost_agg/conv1_up/*"], "precision": "int8"}],
        "calibration": CALIBRATION,
        "nodes": [node],
        "provenance": {},
    }
    Quantized.check(result)
    validate_json(result, kind_schemas("quantizer")[1])
    for wrong in ({**result, "checkpoint": QREF}, {**result, "exported": None}):
        with pytest.raises(ValueError, match="one of them"):
            Quantized.check(wrong)


def test_an_export_quantized_from_an_export_keeps_its_source_and_names_that_export():
    quantization = {key: value for key, value in EXPORT["quantization"].items() if key != "checkpoint"}
    made = {**quantization, "export": "9" * 64, "default_precision": "fp16"}
    document = {**_with(("source",), SHA), "quantization": made}
    parsed = parse_export_metadata(document)
    assert parsed.source == SHA and parsed.quantization.checkpoint is None
    validate_json(document, ExportMetadata.model_json_schema(by_alias=True))
    for wrong in (quantization, {**made, "checkpoint": SHA}):
        with pytest.raises(ValueError, match="names its quantized checkpoint or the export"):
            parse_export_metadata({**document, "quantization": wrong})


@pytest.mark.parametrize("method", ["ptq_int8", "mixed_precision"])
def test_an_export_a_released_version_quantized_still_reads(method):
    parsed = parse_export_metadata(_with(("quantization", "method"), method))
    assert parsed.quantization.method == "ptq" and parsed.quantization.default_precision is None


def test_a_quantized_result_reports_its_calibration_exactly_for_int8_and_fp8():
    result = {
        "schema_version": 1,
        "checkpoint": QREF,
        "precision": "int8",
        "method": "ptq",
        "excluded": ["text_model.*"],
        "calibration": CALIBRATION,
        "provenance": {},
    }
    Quantized.check(result)
    validate_json(result, kind_schemas("quantizer")[1])
    with pytest.raises(ValueError, match="calibration"):
        Quantized.check({**result, "calibration": None})
    with pytest.raises(ValueError, match="calibration"):
        Quantized.check({**result, "precision": "fp16"})


def test_the_exporter_takes_a_checkpoint_and_returns_export_json_with_its_files():
    ExportRequest.check({"schema_version": 1, "checkpoint": QREF})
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
    assert kind_schemas("exporter")[0]["properties"]["checkpoint"]


def test_a_fit_records_every_rung_and_names_the_model_it_kept():
    rungs = [
        {
            "action": "int8",
            "precision": "int8",
            "checkpoint": QREF,
            "metrics": {"map": 0.73},
            "drop": {"map": 0.02},
            "holds": False,
            "reason": "map dropped 0.02 > 0.01",
        },
        {
            "action": "fp16",
            "precision": "fp16",
            "checkpoint": QREF,
            "metrics": {"map": 0.749},
            "drop": {"map": 0.0},
            "holds": True,
        },
    ]
    fitted = {
        "schema_version": 1,
        "action": "fp16",
        "holds": True,
        "model": QREF,
        "baseline": {"map": 0.749},
        "max_drop": 0.01,
        "rungs": rungs,
    }
    Fitted.check(fitted)
    Fitted.check({**fitted, "action": "stop", "holds": False, "model": None})
    with pytest.raises(ValueError, match="names its model"):
        Fitted.check({**fitted, "model": None})


def test_ptq_params_give_a_precision_per_layer_and_the_calibration():
    model = params_model(Module.QUANTIZE, "ptq")

    def check(**params):
        return model.check({"calibration_samples": 256, **params})

    int8, fp8, fp32 = ({"match": [f"/{name}/*"], "precision": name} for name in ("int8", "fp8", "fp32"))
    assert model.parse(check()).precision == "fp16"
    check(layers=[int8, fp32])
    check(layers=[fp8, fp32])
    check(precision="fp32", layers=[int8])
    check(precision="int8", algorithm="percentile", percentile=99.99)
    check(precision="int8", algorithm="smoothquant", alpha=0.5)
    for wrong, match in (
        ({"layers": [int8, fp8]}, "not both"),
        ({"precision": "int8", "layers": [fp8]}, "not both"),
        ({"precision": "fp32"}, "nothing to quantize"),
        ({"precision": "fp8", "algorithm": "entropy"}, "FP8 is calibrated with max"),
        ({"layers": [{"match": [], "precision": "int8"}]}, "match"),
        ({"layers": [{"match": ["/a"], "precision": "int4"}]}, "precision"),
        ({"algorithm": "percentile"}, "percentile"),
        ({"alpha": 0.5}, "alpha"),
        ({"algorithm": "awq"}, "algorithm"),
    ):
        with pytest.raises(ValueError, match=match):
            check(**wrong)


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


def test_calibration_is_a_dataset_role_and_a_failed_fit_stops_with_no_gain():
    assert canonical_role("calib") == Role.CALIBRATION.value
    assert stop_reason(StopCause.ACCURACY_DROP_EXCEEDED) == "no_gain"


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


SCRIPT = {"uri": "cache://s", "sha256": "e" * 64, "schema": "graph-edit-script"}


def _edit_request(**changes):
    exported = {
        "schema_version": 1,
        "metadata": {"uri": "cache://m", "sha256": "f" * 64, "schema": "model-export-metadata"},
        "files": [{"uri": "cache://o", "sha256": "d" * 64, "schema": "model-onnx"}],
        "provenance": {},
    }
    return {"schema_version": 1, "model": "ffs", "exported": exported, "script": SCRIPT, **changes}


def test_a_graph_edit_takes_an_export_and_a_script_and_gives_an_export():
    request = GraphEditRequest.parse(_edit_request(arguments={"max_disp": 48}))
    assert request.graphs == [] and not request.new_interface and request.arguments == {"max_disp": 48}
    request_schema, result_schema = kind_schemas("graph-editor")
    validate_json(_edit_request(samples=[_sample("s0")]), request_schema)
    node = {"node": "/gwc", "op_type": "FFSNormalizedGWC", "domain": "trt.plugins"}
    graph = {"graph": "model", "nodes_before": 9, "nodes_after": 4, "operators": {"Pad": -5}, "plugin_nodes": [node]}
    result = {
        "schema_version": 1,
        "exported": _edit_request()["exported"],
        "graphs": [graph],
        "samples": 0,
        "log": {"uri": "cache://l", "sha256": "1" * 64, "schema": "model-operation.log"},
        "provenance": {},
    }
    validate_json(result, result_schema)
    assert GraphEdited.parse(result).graphs[0].differences == []


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"script": {**SCRIPT, "schema": "json.v1"}}, "script is a graph-edit-script object"),
        ({"samples": ["s0", "s0"]}, "given once"),
        ({"samples": ["s0"], "new_interface": True}, "not with new_interface"),
    ],
)
def test_a_graph_edit_that_cannot_run_is_refused(changes, match):
    if "samples" in changes:
        changes = {**changes, "samples": [_sample(name) for name in changes["samples"]]}
    with pytest.raises(ValueError, match=match):
        GraphEditRequest.check(_edit_request(**changes))


def test_export_json_lists_the_scripts_that_changed_its_graphs():
    edit = {"export": "f" * 64, "graphs": ["vision"], "script": "e" * 64, "arguments": {"max_disp": 48}}
    assert parse_export_metadata(EXPORT).edits == []
    assert parse_export_metadata({**EXPORT, "edits": [edit]}).edits[0].arguments == {"max_disp": 48}
    with pytest.raises(ValueError, match="unknown graphs"):
        parse_export_metadata({**EXPORT, "edits": [{**edit, "graphs": ["depth"]}]})
