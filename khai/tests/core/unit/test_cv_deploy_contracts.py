# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Gear deploy contracts (KHAI-431): engine.json, the hardware profile, the compiler, the engine
measure and evaluate requests, the deployment check's measurements, the compile / measure method params and
the compile step.
"""

from copy import deepcopy

import pytest

from khai.core.cv.defaults import load
from khai.core.cv.resolved import method_choice
from khai.core.cv.schema import SCHEMAS, kind_schemas
from khai.core.cv.schema.components import (
    Compiled,
    CompileRequest,
    DeploymentCheck,
    EngineEvaluateRequest,
    EngineEvaluation,
    EngineMeasureRequest,
    EngineOutputs,
    EngineProfile,
    EngineProfileRequest,
    EngineRunRequest,
    KernelProfile,
    KernelProfileRequest,
    PluginBuild,
    PluginBuildRequest,
)
from khai.core.cv.schema.deploy import (
    BuildMode,
    ENGINE_SCHEMA,
    EngineMetadata,
    EngineOutputsManifest,
    EngineProfileDocument,
    HardwareProfile,
    engine_precision,
    parse_engine_metadata,
    parse_engine_outputs,
    parse_engine_profile,
)
from khai.core.cv.schema.export import Quantization
from khai.core.cv.schema.methods import params_model
from khai.core.cv.vocab import Module, Precision
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.core.cv.workflows.steps import step_gives, step_needs
from khai.core.cv.workflows.validate import check_workflow
from khai.core.validation import validate_json

SHA = "a" * 64


def _ref(schema, digest="a"):
    return {"uri": f"cache://{schema}", "sha256": digest * 64, "schema": schema}


CHECKPOINT = _ref("model-checkpoint-quantized", "b")
DATA = _ref("khai.dataset.v1", "c")
EXPORTED = {
    "schema_version": 1,
    "metadata": _ref("model-export-metadata"),
    "files": [_ref("model-onnx", "d")],
    "provenance": {},
}
DEPLOYMENT = {"device": "a100", "runtime": "trt", "precision": "int8"}
# The A100 of the D0 spike, in the TensorRT 26.03 image.
HARDWARE = {
    "gpu": "NVIDIA A100 80GB PCIe",
    "compute_capability": "8.0",
    "memory_mb": 81182,
    "driver": "580.95.05",
    "cuda": "13.0",
    "tensorrt": "10.16.0.72",
    "arch": "x86_64",
    "platform": "discrete",
}
PROFILE = {"min": [1, 3, 256, 256], "opt": [8, 3, 256, 256], "max": [32, 3, 256, 256]}
# The SigLIP2-PAS INT8 vision engine of the D0 spike.
ENGINE = {
    "schema": ENGINE_SCHEMA,
    "model": "siglip2-pas",
    "engine": {"path": "vision.engine", "sha256": "e" * 64, "size_bytes": 455309468},
    "source": {"export": SHA, "graph": "vision", "onnx": "d" * 64, "checkpoint": "b" * 64},
    "precision": "int8",
    "hardware": HARDWARE,
    "build": {
        "strongly_typed": True,
        "optimization_level": 3,
        "hardware_compatibility": "none",
        "workspace_mb": 8192,
    },
    "io": [
        {
            "name": "image",
            "dtype": "uint8",
            "shape": ["batch", 3, 256, 256],
            "mode": "input",
            "profile": PROFILE,
        },
        {"name": "image_embedding", "dtype": "float32", "shape": ["batch", 1152], "mode": "output"},
    ],
    "layers": {"total": 424, "by_precision": {"int8": 111, "fp32": 203, "int64": 108, "other": 2}},
    "timing_cache": {"sha256": "f" * 64, "reused": False},
    "build_seconds": 84.3,
    "producer": {"package": "khai-deploy", "version": "0.1.0", "libraries": {"tensorrt": "10.16.0.72"}},
}
COMPILED = {
    "schema_version": 1,
    "engines": [
        {
            "graph": "vision",
            "engine": _ref("model-trt-engine", "e"),
            "metadata": _ref("model-engine-metadata", "1"),
        }
    ],
    "checkpoint": CHECKPOINT,
    "precision": "int8",
    "hardware": HARDWARE,
    "timing_cache": _ref("trt-timing-cache", "f"),
    "provenance": {},
}


def _with(document, path, value):
    """A copy of ``document`` with the item at ``path`` (keys and list indexes) set to ``value``."""
    copy = deepcopy(document)
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return copy


def test_an_int8_engine_json_is_valid_in_the_model_and_its_published_schema():
    parsed = parse_engine_metadata(ENGINE)
    assert isinstance(parsed, EngineMetadata)
    assert parsed.io[0].profile.opt == [8, 3, 256, 256]
    validate_json(ENGINE, EngineMetadata.model_json_schema(by_alias=True))
    assert SCHEMAS["engine-metadata.v1"] is EngineMetadata


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("io", 0, "profile"), None, "dynamic inputs have a profile"),
        (("io", 1, "profile"), PROFILE, "dynamic inputs have a profile"),
        (("io", 0, "profile", "min"), [1, 3, 256], "one rank"),
        (("io", 0, "profile", "max"), [32, 3, 288, 256], "keeps the static axis 2"),
        (("io", 0, "profile", "opt"), [64, 3, 256, 256], "min <= opt <= max"),
        (("io", 1, "name"), "image", "names must be unique"),
        (
            ("io", 1),
            {"name": "mask", "dtype": "int64", "shape": [1, 64], "mode": "input"},
            "inputs and outputs",
        ),
        (("layers", "total"), 400, "add up to the total"),
        (("build", "strongly_typed"), "sometimes", "strongly_typed"),
        (("build", "optimization_level"), 6, "optimization_level"),
        (("hardware", "compute_capability"), "sm80", "compute_capability"),
        (("hardware", "platform"), "jetson", "aarch64"),
        (("precision",), "int4", "precision"),
    ],
)
def test_engine_json_rejects_inconsistent_documents(path, value, match):
    with pytest.raises(ValueError, match=match):
        parse_engine_metadata(_with(ENGINE, path, value))


def test_a_jetson_engine_is_built_for_its_own_gpu_only():
    jetson = {
        **HARDWARE,
        "gpu": "Orin",
        "compute_capability": "8.7",
        "arch": "aarch64",
        "platform": "jetson",
        "tensorrt": "10.3.0",
    }
    document = _with(ENGINE, ("hardware",), jetson)
    parse_engine_metadata(document)
    with pytest.raises(ValueError, match="its own GPU only"):
        parse_engine_metadata(_with(document, ("build", "hardware_compatibility"), "ampere_plus"))


def test_engine_json_of_another_schema_is_rejected():
    for document in ({**ENGINE, "schema": "khai.engine.v2"}, {**ENGINE, "schema": None}, [ENGINE]):
        with pytest.raises(ValueError, match="Unsupported engine metadata schema"):
            parse_engine_metadata(document)


def test_an_engine_runs_at_the_exports_precision_or_fp32():
    fp16 = Quantization.parse(
        {
            "precision": "fp16",
            "method": "ptq",
            "tool": "torch",
            "tool_version": "2.15",
            "explicit": False,
            "checkpoint": SHA,
        }
    )
    assert engine_precision(fp16, BuildMode.STRONGLY_TYPED) == Precision.FP16
    assert engine_precision(None, BuildMode.STRONGLY_TYPED) == Precision.FP32
    assert engine_precision(None, BuildMode.FP16) == Precision.FP16


def test_the_compiler_builds_from_an_export_and_returns_one_engine_per_graph():
    request = {"schema_version": 1, "model": "siglip2-pas", "exported": EXPORTED, "deployment": DEPLOYMENT}
    CompileRequest.check(request)
    CompileRequest.check({**request, "graphs": ["vision"], "timing_cache": _ref("trt-timing-cache", "f")})
    request_schema, result_schema = kind_schemas("compiler")
    validate_json(request, request_schema)
    validate_json(COMPILED, result_schema)
    Compiled.check(COMPILED)
    with pytest.raises(ValueError, match="named once"):
        CompileRequest.check({**request, "graphs": ["vision", "vision"]})
    with pytest.raises(ValueError):
        CompileRequest.check({**request, "exported": None})
    with pytest.raises(ValueError, match="one engine"):
        Compiled.check({**COMPILED, "engines": COMPILED["engines"] * 2})
    with pytest.raises(ValueError):
        Compiled.check({**COMPILED, "engines": []})


def test_an_engine_measurement_judges_guards_on_samples_named_with_their_role():
    request = {
        "schema_version": 1,
        "model": "siglip2-pas",
        "compiled": COMPILED,
        "deployment": DEPLOYMENT,
        "guards": [{"task": "system", "metric": "latency_ms", "max": 15}],
        "method": {"name": "trt_latency", "params": {"batch": 8}},
    }
    EngineMeasureRequest.check(request)
    EngineMeasureRequest.check({**request, "dataset": DATA, "dataset_role": "proxy"})
    with pytest.raises(ValueError, match="given together"):
        EngineMeasureRequest.check({**request, "dataset": DATA})


def test_a_deployment_check_types_engine_and_checkpoint_measurements_alike():
    engine = {
        "holds": True,
        "measured": {
            "latency_ms": 11.67,
            "latency_p95_ms": 11.86,
            "throughput_per_s": 684.8,
            "memory_mb": 998,
            "engine_mb": 434.2,
        },
        "target": {
            "device": "a100",
            "measured_on": "a100",
            "estimated": False,
            "runs": 100,
            "batch": 8,
            "hardware": HARDWARE,
            "gpu_state": {"clock_mhz": 1575, "clock_lowest_mhz": 1431, "clocks_locked": False, "power_mode": "MAXN"},
        },
        "method": "trt_latency",
        "checkpoint": CHECKPOINT,
    }
    assert DeploymentCheck.parse(engine).target.hardware.compute_capability == "8.0"
    # measure.local_gpu (the model stack) times a checkpoint and reports its peak memory as it always did
    local = {
        "schema_version": 1,
        "holds": False,
        "measured": {"latency_ms": 3.2, "peak_memory_mb": 812.0},
        "checkpoint": CHECKPOINT,
        "method": "local_gpu",
        "target": {"device": "orin", "measured_on": "cuda", "estimated": True, "runs": 100},
    }
    DeploymentCheck.check(local)
    validate_json(local, kind_schemas("deployment-checker")[1])
    with pytest.raises(ValueError, match="latency_ms"):
        DeploymentCheck.check(_with(engine, ("measured",), {"memory_mb": 998}))
    with pytest.raises(ValueError, match="runs"):
        DeploymentCheck.check(_with(engine, ("target", "runs"), 0))
    with pytest.raises(ValueError, match="clock_mhz"):
        DeploymentCheck.check(_with(engine, ("target", "gpu_state", "clock_mhz"), 0))


def test_an_engine_evaluation_feeds_the_engines_as_the_export_says_and_reports_task_metrics():
    EngineEvaluateRequest.check(
        {
            "schema_version": 1,
            "model": "siglip2-pas",
            "compiled": COMPILED,
            "exported": EXPORTED,
            "dataset": DATA,
            "dataset_role": "proxy",
            "method": {"name": "trt_accuracy"},
        }
    )
    EngineEvaluation.check(
        {
            "schema_version": 1,
            "metrics": {"retrieval_map": 0.74},
            "checkpoint": CHECKPOINT,
            "predictions": _ref("model-predictions", "9"),
            "hardware": HARDWARE,
            "provenance": {},
        }
    )
    with pytest.raises(ValueError):
        EngineEvaluateRequest.check(
            {
                "schema_version": 1,
                "model": "siglip2-pas",
                "compiled": COMPILED,
                "exported": EXPORTED,
                "dataset": DATA,
            }
        )


def test_tensorrt_params_build_a_batch_profile_and_refuse_an_unordered_range():
    model = params_model(Module.COMPILE, "tensorrt")
    params = {
        "build_mode": "fp16",
        "workspace_mb": 8192,
        "optimization_level": 3,
        "batch": {"min": 1, "opt": 8, "max": 32},
        "hardware_compatibility": "none",
        "timing_cache": True,
        "strict_precision": True,
    }
    parsed = model.parse(params)
    assert parsed.batch.profile([3, 256, 256]).model_dump() == PROFILE
    with pytest.raises(ValueError, match="min <= opt <= max"):
        model.check(_with(params, ("batch", "opt"), 64))
    with pytest.raises(ValueError):
        model.check(_with(params, ("hardware_compatibility",), "turing_plus"))
    params_model(Module.MEASURE, "trt_latency").check(
        {"warmup_runs": 10, "timed_runs": 100, "batch": 8, "use_samples": True, "combine": "vision"}
    )
    assert load()["methods"]["measure"]["trt_latency"]["cuda_graph"] is True
    with pytest.raises(ValueError):
        params_model(Module.MEASURE, "trt_latency").check(
            {"warmup_runs": 10, "timed_runs": 100, "batch": 8, "use_samples": False, "cuda_graph": "sometimes"}
        )
    with pytest.raises(ValueError):
        params_model(Module.MEASURE, "trt_latency").check(
            {"warmup_runs": 10, "timed_runs": 100, "batch": 8, "use_samples": False, "combine": "Vision Graph"}
        )
    with pytest.raises(ValueError):
        params_model(Module.MEASURE, "trt_accuracy").check({"batch": 0})


def test_compile_builds_from_the_exported_graphs_and_compress_exports_its_student_first():
    assert step_needs({"step": "compile"}) == ["exported"]
    assert step_gives({"step": "compile"}) == ["engine"]
    compress = predefined_workflows()["compress"]
    final = [step["step"] for step in compress["final"]]
    assert final.index("export") < final.index("compile")
    check_workflow(compress)


def test_a_hardware_profile_is_typed():
    HardwareProfile.check(HARDWARE)
    with pytest.raises(ValueError):
        HardwareProfile.check({**HARDWARE, "arch": "ppc64le"})
    with pytest.raises(ValueError):
        HardwareProfile.check({**HARDWARE, "memory_mb": 0})


def test_a_deployment_is_measured_on_its_engine_unless_local_gpu_is_chosen():
    assert method_choice(load(), Module.MEASURE, {})["name"] == "trt_latency"
    chosen = {"method": {"name": "local_gpu"}}
    assert method_choice(load(), Module.MEASURE, chosen) == {
        "name": "local_gpu",
        "params": {"warmup_runs": 10, "timed_runs": 100},
    }


PLUGIN_LIBRARY = _ref("trt-plugin-library", "2")
FFS_PLUGINS = {"sha256": "2" * 64, "plugins": [{"name": "FFSSpatialMeanMax", "version": "1"}]}


def test_an_engine_json_records_its_aux_streams_plugin_libraries_and_plugin_layers():
    document = _with(ENGINE, ("build", "max_aux_streams"), 0)
    document = _with(document, ("layers", "plugins"), {"FFSSpatialMeanMax": 1})
    document = {**document, "plugins": [FFS_PLUGINS]}
    parsed = parse_engine_metadata(document)
    assert parsed.build.max_aux_streams == 0
    assert parsed.plugins[0].plugins[0].namespace == ""
    assert parsed.layers.plugins == {"FFSSpatialMeanMax": 1}
    validate_json(document, EngineMetadata.model_json_schema(by_alias=True))
    # an engine.json written before these fields reads the same
    assert parse_engine_metadata(ENGINE).plugins == [] and parse_engine_metadata(ENGINE).build.max_aux_streams is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda doc: _with(doc, ("build", "max_aux_streams"), -1), "max_aux_streams"),
        (lambda doc: _with(doc, ("layers", "plugins"), {"FFSSpatialMeanMax": 425}), "some of the engine's layers"),
        (lambda doc: {**doc, "plugins": [FFS_PLUGINS, FFS_PLUGINS]}, "listed once"),
        (
            lambda doc: {**doc, "plugins": [FFS_PLUGINS, {**FFS_PLUGINS, "sha256": "3" * 64}]},
            "registered by one library only",
        ),
        (lambda doc: {**doc, "plugins": [{"sha256": "2" * 64, "plugins": []}]}, "plugins"),
    ],
)
def test_engine_json_rejects_inconsistent_plugin_records(change, match):
    with pytest.raises(ValueError, match=match):
        parse_engine_metadata(change(ENGINE))


def test_a_plugin_of_another_namespace_or_version_is_another_plugin():
    other_version = {"sha256": "3" * 64, "plugins": [{"name": "FFSSpatialMeanMax", "version": "2"}]}
    other_namespace = {
        "sha256": "4" * 64,
        "plugins": [{"name": "FFSSpatialMeanMax", "version": "1", "namespace": "ffs"}],
    }
    parse_engine_metadata({**ENGINE, "plugins": [FFS_PLUGINS, other_version, other_namespace]})


def test_the_compiler_loads_the_plugin_libraries_it_is_given_and_its_result_names_them():
    request = {
        "schema_version": 1,
        "model": "ffs",
        "exported": EXPORTED,
        "deployment": DEPLOYMENT,
        "plugins": [PLUGIN_LIBRARY, _ref("trt-plugin-library", "3")],
    }
    CompileRequest.check(request)
    request_schema, result_schema = kind_schemas("compiler")
    validate_json(request, request_schema)
    compiled = {**COMPILED, "plugins": [PLUGIN_LIBRARY]}
    Compiled.check(compiled)
    validate_json(compiled, result_schema)
    for document, model in ((request, CompileRequest), (compiled, Compiled)):
        with pytest.raises(ValueError, match="given once"):
            model.check({**document, "plugins": [PLUGIN_LIBRARY, PLUGIN_LIBRARY]})
        with pytest.raises(ValueError, match="trt-plugin-library object, not model-onnx"):
            model.check({**document, "plugins": [_ref("model-onnx", "2")]})


def test_tensorrt_params_build_in_fp16_unless_told_otherwise():
    model = params_model(Module.COMPILE, "tensorrt")
    params = load()["methods"]["compile"]["tensorrt"]
    assert model.parse(params).build_mode == "fp16"
    assert model.parse({**params, "build_mode": "strongly_typed"}).build_mode == "strongly_typed"
    with pytest.raises(ValueError, match="build_mode"):
        model.check({**params, "build_mode": "int8"})
    assert parse_engine_metadata(_with(ENGINE, ("build", "strongly_typed"), False)).build.strongly_typed is False


def test_tensorrt_params_take_the_aux_streams_or_leave_them_to_tensorrt():
    model = params_model(Module.COMPILE, "tensorrt")
    params = load()["methods"]["compile"]["tensorrt"]
    assert model.parse(params).max_aux_streams is None
    assert model.parse({**params, "max_aux_streams": 0}).max_aux_streams == 0
    with pytest.raises(ValueError, match="max_aux_streams"):
        model.check({**params, "max_aux_streams": -1})


FFS_COMPILED = {
    **COMPILED,
    "engines": [{**COMPILED["engines"][0], "graph": "ffs"}],
    "plugins": [PLUGIN_LIBRARY],
}


def _sample(sample_id, digest="5"):
    return {
        "id": sample_id,
        "inputs": {
            "left_image": _ref("model-input-tensor", digest),
            "right_image": _ref("model-input-tensor", "6"),
        },
    }


def _output(digest="7"):
    return {
        "name": "disparity",
        "dtype": "float32",
        "shape": [1, 1, 480, 640],
        "file": _ref("model-output-tensor", digest),
    }


MANIFEST = {
    "schema": "khai.engine-outputs.v1",
    "model": "ffs",
    "graph": "ffs",
    "engine": "e" * 64,
    "hardware": HARDWARE,
    "samples": [
        {"id": "artroom1", "outputs": [_output("7")]},
        {"id": "chess3", "outputs": [_output("8")]},
    ],
    "producer": {"package": "khai-deploy", "version": "0"},
}
OUTPUTS = {
    "schema_version": 1,
    "graph": "ffs",
    "outputs": _ref("model-engine-outputs", "9"),
    "samples": 2,
    "checkpoint": CHECKPOINT,
    "hardware": HARDWARE,
    "provenance": {},
}


def test_an_engine_run_feeds_input_tensors_per_sample_and_names_its_outputs_manifest():
    request = {
        "schema_version": 1,
        "model": "ffs",
        "compiled": FFS_COMPILED,
        "samples": [_sample("artroom1"), _sample("chess3", "4")],
    }
    parsed = EngineRunRequest.parse(request)
    assert parsed.graph is None and parsed.samples[1].inputs["left_image"].sha256 == "4" * 64
    request_schema, result_schema = kind_schemas("engine-runner")
    validate_json(request, request_schema)
    validate_json({**request, "graph": "ffs"}, request_schema)
    EngineOutputs.check(OUTPUTS)
    validate_json(OUTPUTS, result_schema)
    manifest = parse_engine_outputs(MANIFEST)
    assert [sample.id for sample in manifest.samples] == ["artroom1", "chess3"]
    assert manifest.samples[0].outputs[0].shape == [1, 1, 480, 640]
    assert SCHEMAS["engine-outputs.v1"] is EngineOutputsManifest
    validate_json(MANIFEST, EngineOutputsManifest.model_json_schema(by_alias=True))


def test_an_engine_run_names_one_engine_and_each_sample_once():
    engines = [{**COMPILED["engines"][0], "graph": graph} for graph in ("vision", "text")]
    two = {**COMPILED, "engines": engines}
    request = {"schema_version": 1, "model": "siglip", "compiled": two, "samples": [_sample("a")]}
    with pytest.raises(ValueError, match="name the graph to run: the compile has engines for vision, text"):
        EngineRunRequest.check(request)
    EngineRunRequest.check({**request, "graph": "text"})
    with pytest.raises(ValueError, match="no engine for graph audio"):
        EngineRunRequest.check({**request, "graph": "audio"})
    with pytest.raises(ValueError, match="a sample id is given once"):
        EngineRunRequest.check({**request, "graph": "text", "samples": [_sample("a"), _sample("a", "4")]})
    with pytest.raises(ValueError, match="samples"):
        EngineRunRequest.check({**request, "graph": "text", "samples": []})
    with pytest.raises(ValueError, match="input left_image is a model-input-tensor object"):
        wrong = _with(_sample("a"), ("inputs", "left_image"), _ref("model-onnx"))
        EngineRunRequest.check({**request, "graph": "text", "samples": [wrong]})
    with pytest.raises(ValueError, match="model-engine-outputs object"):
        EngineOutputs.check({**OUTPUTS, "outputs": _ref("json.v1")})


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda doc: {**doc, "schema": "khai.engine-outputs.v2"}, "Unsupported engine outputs schema"),
        (lambda doc: _with(doc, ("samples", 1, "id"), "artroom1"), "a sample is listed once"),
        (lambda doc: _with(doc, ("samples", 1, "outputs", 0, "name"), "flow"), "every sample has the"),
        (lambda doc: _with(doc, ("samples", 0, "outputs"), [_output(), _output("8")]), "listed once"),
        (lambda doc: _with(doc, ("samples", 0, "outputs", 0, "file"), _ref("model-onnx")), "output-tensor"),
        (lambda doc: _with(doc, ("samples",), []), "samples"),
    ],
)
def test_an_engine_outputs_manifest_rejects_inconsistent_documents(change, match):
    with pytest.raises(ValueError, match=match):
        parse_engine_outputs(change(MANIFEST))


def test_an_engine_run_warms_up_the_configured_number_of_runs():
    assert method_choice(load(), Module.RUN_ENGINE, {}) == {"name": "tensorrt", "params": {"warmup_runs": 3}}
    model = params_model(Module.RUN_ENGINE, "tensorrt")
    assert model.parse({"warmup_runs": 0}).warmup_runs == 0
    with pytest.raises(ValueError, match="warmup_runs"):
        model.check({"warmup_runs": -1})


def _source(path, digest="a", schema="trt-plugin-source"):
    return {"path": path, "file": _ref(schema, digest)}


BUILD = {
    "schema_version": 1,
    "sources": [_source("src/gwc.cu"), _source("src/upsample.cu", "b"), _source("include/ffs/layout.cuh", "c")],
    "defines": {"FFS_UP_EXPLICIT": 1, "FFS_LINEAR_NDHWC": "", "FFS_SCALE": "0.5f"},
}
BUILT = {
    "schema_version": 1,
    "library": PLUGIN_LIBRARY,
    "plugins": [{"name": "FFSNormalizedGWC", "version": "1"}],
    "log": _ref("model-operation.log", "d"),
    "hardware": HARDWARE,
    "provenance": {},
}


def test_a_plugin_build_takes_a_source_tree_and_gives_a_library_compile_takes():
    parsed = PluginBuildRequest.parse(BUILD)
    assert [source.path for source in parsed.sources] == ["src/gwc.cu", "src/upsample.cu", "include/ffs/layout.cuh"]
    assert parsed.defines == BUILD["defines"]
    assert PluginBuildRequest.parse({**BUILD, "sources": [_source("a.cu")]}).sources[0].path == "a.cu"
    request_schema, result_schema = kind_schemas("plugin-builder")
    validate_json(BUILD, request_schema)
    built = PluginBuild.parse(BUILT)
    validate_json(BUILT, result_schema)
    CompileRequest.check(
        {
            "schema_version": 1,
            "model": "ffs",
            "exported": EXPORTED,
            "deployment": DEPLOYMENT,
            "plugins": [built.library.to_json()],
        }
    )
    with pytest.raises(ValueError, match="trt-plugin-library object, not model-onnx"):
        PluginBuild.check({**BUILT, "library": _ref("model-onnx", "2")})
    with pytest.raises(ValueError, match="plugins"):
        PluginBuild.check({**BUILT, "plugins": []})


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"sources": []}, "sources"),
        ({"sources": [_source("layout.cuh")]}, "no source file to compile"),
        ({"sources": [_source("a.cu"), _source("a.cu", "b")]}, "given once"),
        ({"sources": [_source("a.cu"), _source("a.cu/b.cuh", "b")]}, "both a source file and a folder"),
        ({"sources": [_source("a.cu", schema="json.v1")]}, "source a.cu is a trt-plugin-source object"),
        *(
            ({"sources": [_source(path)]}, "path")
            for path in ("/a.cu", "../a.cu", "src/../a.cu", "./a.cu", "-o.cu", "a b.cu", "$(x).cu", "a;b.cu", "a,b.cu", "")
        ),
        ({"defines": {"A B": 1}}, "defines"),
        ({"defines": {"A": "1 -fplugin=x"}}, "defines"),
        ({"defines": {"A": "$(x)"}}, "defines"),
        ({"flags": ["-O0"]}, "flags"),
    ],
)
def test_a_plugin_build_request_that_is_not_a_source_tree_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        PluginBuildRequest.check({**BUILD, **change})


def test_a_plugin_is_built_with_the_configured_nvcc_params():
    assert method_choice(load(), Module.BUILD_PLUGIN, {}) == {
        "name": "nvcc",
        "params": {"cxx_standard": "c++17", "optimization_level": 3, "timeout_s": 600},
    }
    model = params_model(Module.BUILD_PLUGIN, "nvcc")
    params = {"cxx_standard": "c++20", "optimization_level": 0, "timeout_s": 1}
    assert model.parse(params).cxx_standard == "c++20"
    for wrong in ({"cxx_standard": "c++11"}, {"optimization_level": 4}, {"timeout_s": 0}, {"flags": "-g"}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            model.check({**params, **wrong})


PROFILE_REQUEST = {
    "schema_version": 1,
    "model": "ffs",
    "compiled": FFS_COMPILED,
    "stages": [
        {"stage": "1_feature", "nodes": ["/feature/*"]},
        {"stage": "gru", "nodes": ["/update/*", "/GridSample_13"]},
    ],
}
TOTALS = {"batch": 1, "runs": 50, "gpu_ms": 34.2, "span_ms": 34.6, "launches": 578.0, "unattributed_ms": 0.0}
LAYER = {"name": "/feature/Conv_myl0_1", "stage": "1_feature", "type": "correlation", "tactic": "sm80_conv",
         "ms": 1.2, "share": 0.04, "launches": 1.0}
STAGES = [{"stage": "1_feature", "ms": 34.0, "share": 0.99, "layers": 1, "launches": 577.0},
          {"stage": "unassigned", "ms": 0.2, "share": 0.01, "layers": 1, "launches": 1.0}]
PROFILE_DOCUMENT = {
    "schema": "khai.engine-profile.v1", "model": "ffs", "graph": "ffs", "engine": "e" * 64, "hardware": HARDWARE,
    "gpu_state": {"clock_mhz": 1575}, "totals": TOTALS, "stages": STAGES,
    "layers": [{**LAYER, "nodes": ["/feature/Conv"], "kernels": [{"name": "sm80_conv", "ms": 1.2, "launches": 1.0}]},
               {"name": "__myl_Move", "stage": "unassigned", "ms": 0.0, "share": 0.0, "launches": 0.0}],
    "producer": {"package": "khai-deploy", "version": "0"},
}
PROFILED = {
    "schema_version": 1, "graph": "ffs", "totals": TOTALS, "stages": STAGES, "slowest_layers": [LAYER],
    "profile": _ref("model-engine-profile", "9"), "trace": _ref("profiler-trace", "8"), "checkpoint": CHECKPOINT,
    "hardware": HARDWARE, "gpu_state": {"clock_mhz": 1575}, "provenance": {},
}


def test_an_engine_profile_takes_one_engine_and_the_stages_of_its_nodes():
    assert EngineProfileRequest.parse(PROFILE_REQUEST).stages[0].stage == "1_feature"
    request_schema, result_schema = kind_schemas("engine-profiler")
    validate_json(PROFILE_REQUEST, request_schema)
    EngineProfileRequest.check({key: value for key, value in PROFILE_REQUEST.items() if key != "stages"})
    EngineProfile.check(PROFILED)
    validate_json(PROFILED, result_schema)
    assert parse_engine_profile(PROFILE_DOCUMENT).layers[0].nodes == ["/feature/Conv"]
    assert SCHEMAS["engine-profile.v1"] is EngineProfileDocument
    with pytest.raises(ValueError, match="model-engine-profile object"):
        EngineProfile.check({**PROFILED, "profile": _ref("json.v1")})


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"graph": "audio"}, "no engine for graph audio"),
        ({"stages": [{"stage": "a", "nodes": ["/x"]}, {"stage": "a", "nodes": ["/y"]}]}, "a stage is given once"),
        ({"stages": [{"stage": "a", "nodes": ["/x"]}, {"stage": "b", "nodes": ["/x"]}]}, "in the stages a and b"),
        ({"stages": [{"stage": "unassigned", "nodes": ["/x"]}]}, "use another name"),
        ({"stages": [{"stage": "a", "nodes": []}]}, "nodes"),
    ],
)
def test_a_profile_request_with_ambiguous_stages_or_no_such_engine_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        EngineProfileRequest.check({**PROFILE_REQUEST, **change})


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda doc: {**doc, "schema": "khai.engine-profile.v2"}, "Unsupported engine profile schema"),
        (lambda doc: _with(doc, ("layers", 1, "name"), LAYER["name"]), "listed once"),
        (lambda doc: _with(doc, ("layers", 0, "stage"), "gru"), "stages that are not listed: gru"),
        (lambda doc: _with(doc, ("layers",), []), "layers"),
    ],
)
def test_an_inconsistent_engine_profile_is_rejected(change, match):
    with pytest.raises(ValueError, match=match):
        parse_engine_profile(change(PROFILE_DOCUMENT))


def test_an_engine_is_profiled_with_the_configured_nsys_params():
    params = {"warmup_runs": 20, "profiled_runs": 50, "batch": 1, "top_layers": 20, "timeout_s": 600}
    assert method_choice(load(), Module.PROFILE_ENGINE, {}) == {"name": "nsys", "params": params}
    model = params_model(Module.PROFILE_ENGINE, "nsys")
    assert model.parse({**params, "warmup_runs": 0}).warmup_runs == 0
    for wrong in ({"profiled_runs": 0}, {"batch": 0}, {"timeout_s": 0}, {"cuda_graph": True}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            model.check({**params, **wrong})


KERNELS_REQUEST = {"schema_version": 1, "model": "ffs", "compiled": FFS_COMPILED, "layers": [LAYER["name"], "gwc"]}
KERNELS_PROFILED = {
    "schema_version": 1, "graph": "ffs", "batch": 1,
    "layers": [
        {"layer": LAYER["name"], "kernels": [
            {"name": "sm80_conv", "launch": 0, "bound": "memory",
             "counters": {"Speed Of Light": {"Memory Throughput [%]": 80.51, "Note": "n/a"}}}]},
        {"layer": "gwc", "kernels": []},
    ],
    "trace": _ref("profiler-trace", "8"), "checkpoint": CHECKPOINT, "hardware": HARDWARE, "gpu_state": {},
    "provenance": {},
}


def test_a_kernel_profile_takes_distinct_layers_of_one_engine():
    request_schema, result_schema = kind_schemas("kernel-profiler")
    KernelProfileRequest.check(KERNELS_REQUEST)
    validate_json(KERNELS_REQUEST, request_schema)
    KernelProfile.check(KERNELS_PROFILED)
    validate_json(KERNELS_PROFILED, result_schema)
    for change, match in (
        ({"layers": []}, "layers"), ({"layers": ["a", "a"]}, "a layer is given once"), ({"graph": "x"}, "no engine for"),
    ):
        with pytest.raises(ValueError, match=match):
            KernelProfileRequest.check({**KERNELS_REQUEST, **change})


def test_kernels_are_profiled_with_the_configured_ncu_params():
    choice = method_choice(load(), Module.PROFILE_KERNELS, {})
    assert choice["name"] == "ncu" and choice["params"]["sections"] == ["SpeedOfLight", "Occupancy"]
    model = params_model(Module.PROFILE_KERNELS, "ncu")
    for wrong in ({"sections": []}, {"sections": ["--x"]}, {"idle_percent": 60}, {"busy_percent": 101}, {"batch": 0}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            model.check({**choice["params"], **wrong})
