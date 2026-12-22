# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional CPU check for the model-independent worker script with a tiny two-input graph."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "examples/optimization/onnx_check.py"


def _run(*args):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args], capture_output=True, text=True, timeout=30,
    )


def test_extract_and_validate_onnx_rewrites(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper

    def tensor(name):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [2, 3])

    graph = helper.make_graph(
        [helper.make_node("Add", ["left", "right"], ["sum"]), helper.make_node("Relu", ["sum"], ["y"])],
        "two_inputs", [tensor("left"), tensor("right")], [tensor("y")], value_info=[tensor("sum")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    baseline = tmp_path / "baseline.onnx"
    candidate = tmp_path / "candidate.onnx"
    block = tmp_path / "add.onnx"
    inputs = tmp_path / "paired.npz"
    onnx.save(model, baseline)
    extracted = _run("extract", baseline, block, "--inputs", "left", "right", "--outputs", "sum")
    assert extracted.returncode == 0, extracted.stderr
    assert [node.op_type for node in onnx.load(block).graph.node] == ["Add"]
    # A commutative rewrite is exact on these samples. A valid but wrong graph must fail.
    assert model.graph.node[0].op_type == "Add"
    model.graph.node[0].input[:] = ["right", "left"]
    onnx.checker.check_model(model)
    onnx.save(model, candidate)
    np.savez(inputs, left=np.arange(6, dtype=np.float32).reshape(2, 3), right=np.ones((2, 3), np.float32))
    args = ("compare", baseline, candidate, inputs)
    checked = _run(*args, "--bitwise")
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["outputs"]["y"] == {"max_abs_error": 0.0, "elements": 6}
    model.graph.node[0].op_type = "Sub"
    onnx.save(model, candidate)
    assert _run(*args).returncode != 0
    assert _run(*args, "--atol", "inf").returncode != 0
    np.savez(inputs, left=np.full((2, 3), np.nan, np.float32), right=np.ones((2, 3), np.float32))
    assert "finite" in _run(*args).stderr


def test_export_hook_emits_plugin_node_and_validates_contract(tmp_path, monkeypatch):
    """A synthetic exporter with a real ONNX graph, no hardware or model packages required."""
    import argparse
    import runpy

    pytest.importorskip("onnx")
    module = runpy.run_path(str(SCRIPT.with_name("export_with_hook.py")))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("TEST_REGISTERED_OP", "missing")
    hook = tmp_path / "hook.py"
    hook.write_text(
        "import os\nAPI_VERSION = 1\ndef register():\n"
        "    os.environ['TEST_REGISTERED_OP'] = 'CustomBlock'\n"
    )
    (tmp_path / "sample_exporter.py").write_text("""
import sys, os, onnx
from onnx import helper
node = helper.make_node(os.environ['TEST_REGISTERED_OP'], ['x'], ['y'], domain='trt.plugins')
def tensor(name):
    return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [2, 3])
graph = helper.make_graph([node], 'test', [tensor('x')], [tensor('y')])
imports = [helper.make_opsetid('', 17), helper.make_opsetid('trt.plugins', 1)]
model = helper.make_model(graph, opset_imports=imports)
onnx.save(model, sys.argv[1])
""")
    output = tmp_path / "model.onnx"
    args = argparse.Namespace(module="sample_exporter", graph=output, domain="trt.plugins",
                              op="CustomBlock", options=[str(output)])
    module["export"](tmp_path, args)
    assert output.is_file()
    args.op = "DifferentBlock"
    with pytest.raises(ValueError, match="did not emit"):
        module["export"](tmp_path, args)
    hook.write_text("API_VERSION = 2")
    with pytest.raises(ValueError, match="API_VERSION"):
        module["export"](tmp_path, args)
