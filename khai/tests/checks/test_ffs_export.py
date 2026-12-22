# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline FFS export checks. The synthetic convolution exercises ONNX, not TAO or Thor."""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "optimization" / "ffs" / "export.py"
CHECKPOINT = hashlib.sha256(b"test checkpoint").hexdigest()


@pytest.fixture(scope="module")
def driver():
    pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    spec = importlib.util.spec_from_file_location("ffs_export", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _graph(driver):
    onnx = driver.onnx
    helper = onnx.helper
    fp32 = onnx.TensorProto.FLOAT
    inputs = [helper.make_tensor_value_info(name, fp32, [1, 3, 480, 640])
              for name in ("left_image", "right_image")]
    output = helper.make_tensor_value_info("disparity", fp32, [1, 1, 480, 640])
    weights = helper.make_tensor("w", fp32, [1, 3, 1, 1], [0.25, 0.5, 0.25])
    nodes = [
        helper.make_node("Sub", ["left_image", "right_image"], ["diff"]),
        helper.make_node("Conv", ["diff", "w"], ["disparity"]),
    ]
    graph = helper.make_graph(nodes, "fixture", inputs, [output], [weights])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


@pytest.fixture(scope="module")
def inputs(driver, tmp_path_factory):
    folder = tmp_path_factory.mktemp("inputs")
    (folder / "model.pth").write_bytes(b"test checkpoint")
    (folder / "experiment.yaml").write_bytes(b"test spec")
    for side, value in [("left", 1.75), ("right", 0.25)]:
        stack = driver.np.lib.format.open_memmap(
            folder / f"{side}.npy", mode="w+", dtype="float32", shape=(14, 3, 480, 640)
        )
        stack[0] = value
        stack.flush()
    return folder


def test_provided_onnx_preserves_source_and_rejects_fp32_build(driver, inputs, tmp_path, monkeypatch):
    from khai.examples.optimization.ffs.prepare import _inspect_graph

    source = inputs / "source.onnx"
    driver.onnx.save(_graph(driver), source)
    digest = driver._sha256(source)
    monkeypatch.setattr(driver, "_native_export", lambda *args: pytest.fail("unexpected checkpoint loader"))
    with pytest.raises(ValueError, match="exactly one"):
        driver.run(inputs, tmp_path, CHECKPOINT, source_sha256=digest)
    with pytest.raises(ValueError, match="approved digest"):
        driver.run(inputs, tmp_path, None, source_sha256="0" * 64)
    _inspect_graph(source, fp16=False)
    with pytest.raises(ValueError, match="explicit FP16"):
        _inspect_graph(source, fp16=True)
    assert not list(tmp_path.iterdir())

    driver.run(inputs, tmp_path, None, source_sha256=digest)
    _inspect_graph(tmp_path / "model.onnx", fp16=True)
    receipt = json.loads((tmp_path / "export.json").read_text())
    assert receipt["source"] == "upstream-onnx"
    assert receipt["input_sha256"]["source.onnx"] == driver._sha256(source) == digest
    assert set(receipt["input_sha256"]) == {"source.onnx", "left.npy", "right.npy"}
    assert receipt["onnx_sha256"] == driver._sha256(tmp_path / "model.onnx") != digest
    assert receipt["smoke"]["provider"] == "CPUExecutionProvider"


def test_nested_external_attribute_cannot_reach_runtime(driver):
    model = _graph(driver)
    tensor = driver.onnx.TensorProto()
    tensor.data_location = driver.onnx.TensorProto.EXTERNAL
    model.graph.node.append(driver.onnx.helper.make_node("Constant", [], ["detached"], value=tensor))
    with pytest.raises(ValueError, match="standalone"):
        driver._check_graph(model, driver.onnx.TensorProto.FLOAT)


def test_fp16_conversion_and_cpu_smoke_with_synthetic_graph(driver, inputs, tmp_path, monkeypatch):
    def fake_export(staged, output):
        assert staged == inputs
        driver.onnx.save(_graph(driver), output)
        return {"gpu": None}

    monkeypatch.setattr(driver, "SPEC_SHA256", hashlib.sha256(b"test spec").hexdigest())
    monkeypatch.setattr(driver, "_native_export", fake_export)
    monkeypatch.setattr(driver, "PROVIDER", "CPUExecutionProvider")
    driver.run(inputs, tmp_path, CHECKPOINT)

    assert {p.name for p in tmp_path.iterdir()} == {"model.onnx", "export.json"}
    path = tmp_path / "model.onnx"
    model = driver.onnx.load(path)
    assert model.graph.initializer[0].data_type == driver.onnx.TensorProto.FLOAT16
    assert all(v.type.tensor_type.elem_type == driver.onnx.TensorProto.FLOAT for v in model.graph.input)
    assert model.graph.output[0].type.tensor_type.elem_type == driver.onnx.TensorProto.FLOAT
    report = json.loads((tmp_path / "export.json").read_text())
    assert report["schema"] == "khai.ffs-export.v1"
    assert report["input_sha256"]["model.pth"] == CHECKPOINT
    assert report["onnx_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["fp32_onnx_sha256"] != report["onnx_sha256"]
    assert report["updates"] == 8
    assert report["smoke"] == {
        "provider": "CPUExecutionProvider", "pair_index": 0,
        "mean_abs_delta_px": 0.0, "max_abs_delta_px": 0.0,
    }
    with pytest.raises(FileExistsError):
        driver.run(inputs, tmp_path, CHECKPOINT)


def test_verify_approved_hashes_before_loading_native_model(driver, inputs, tmp_path):
    with pytest.raises(ValueError, match="15-44-51"):
        driver.run(inputs, tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="stock"):
        driver.run(inputs, tmp_path, CHECKPOINT)
    assert not list(tmp_path.iterdir())


def test_native_call_preserves_model_and_sets_export_shape(driver, inputs, tmp_path, monkeypatch, capfd):
    # Check the boundary to the installed native exporter without deserializing a checkpoint.
    config = SimpleNamespace(
        model=object(), export=SimpleNamespace(input_width=736, valid_iters=22, dynamic_hw=True)
    )
    original = config.model
    output = tmp_path / "fp32.onnx"
    called = []

    def export(spec):
        called.append(spec)
        os.write(1, b"verbose graph")
        os.write(2, b"verbose warnings")

    torch = SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda="test"),
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "test"),
        backends=SimpleNamespace(cudnn=SimpleNamespace(), cuda=SimpleNamespace(matmul=SimpleNamespace())),
    )
    omega = SimpleNamespace(load=lambda path: path, structured=lambda x: x, merge=lambda base, spec: base)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=omega))
    monkeypatch.setitem(
        sys.modules, "nvidia_tao_pytorch.config.depth_net.default_config",
        SimpleNamespace(ExperimentConfig=lambda: config),
    )
    monkeypatch.setitem(
        sys.modules, "nvidia_tao_pytorch.cv.depth_net.scripts.export", SimpleNamespace(run_export=export)
    )
    driver._native_export(inputs, output)
    assert called == [config]
    assert config.model is original
    assert config.export.checkpoint == str(inputs / "model.pth")
    assert config.export.onnx_file == str(output)
    assert config.export.input_width == 640
    assert config.export.valid_iters == 8
    assert config.export.dynamic_hw is False
    print("ready")
    assert capfd.readouterr() == ("ready\n", "")


def test_no_silent_cuda_fallback(driver, inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "SPEC_SHA256", hashlib.sha256(b"test spec").hexdigest())
    monkeypatch.setattr(driver.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        driver.run(inputs, tmp_path, CHECKPOINT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect", ["shape", "dtype", "nonfinite", "trailing"])
def test_bad_inputs_rejected_even_beyond_first_pair(driver, tmp_path, defect):
    path = tmp_path / "left.npy"
    stack = driver.np.lib.format.open_memmap(
        path, mode="w+", dtype="float16" if defect == "dtype" else "float32",
        shape=(14, 3, 480, 736 if defect == "shape" else 640),
    )
    if defect == "nonfinite":
        stack[-1, 0, 0, 0] = driver.np.nan
        stack.flush()
    if defect == "trailing":
        with path.open("ab") as stream:
            stream.write(b"extra")
    with pytest.raises(ValueError, match="finite float32"):
        driver._first_image(path)


@pytest.mark.parametrize("defect", ["dynamic", "width", "output", "plugin", "external", "precision"])
def test_invalid_graphs_cannot_reach_smoke(driver, defect):
    model = _graph(driver)
    graph = model.graph
    if defect == "dynamic":
        graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    elif defect == "width":
        graph.input[1].type.tensor_type.shape.dim[3].dim_value = 736
    elif defect == "output":
        graph.output[0].name = "wrong"
    elif defect == "plugin":
        graph.node[0].domain = "trt.plugins"
    elif defect == "external":
        graph.initializer[0].data_location = driver.onnx.TensorProto.EXTERNAL
    expected = driver.onnx.TensorProto.FLOAT16 if defect == "precision" else driver.onnx.TensorProto.FLOAT
    with pytest.raises(ValueError):
        driver._check_graph(model, expected)


def test_nonfinite_disparity_rejects_export_and_cleans_work(driver, inputs, tmp_path, monkeypatch):
    def broken_export(staged, output):
        model = _graph(driver)
        model.graph.initializer[0].float_data[0] = driver.np.nan
        driver.onnx.save(model, output)
        return {}

    monkeypatch.setattr(driver, "SPEC_SHA256", hashlib.sha256(b"test spec").hexdigest())
    monkeypatch.setattr(driver, "_native_export", broken_export)
    monkeypatch.setattr(driver, "PROVIDER", "CPUExecutionProvider")
    with pytest.raises(ValueError, match="finite float32 disparity"):
        driver.run(inputs, tmp_path, CHECKPOINT)
    assert not list(tmp_path.iterdir())
