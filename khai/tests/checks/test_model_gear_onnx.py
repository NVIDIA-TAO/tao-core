# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the optional ONNX example directly on CPU with separate per-step directories."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from khai.harness.skill_workflows import compile_workflows
from khai.harness.skills import load_skills

DRIVER = Path(__file__).resolve().parents[2] / "examples" / "optimization" / "model_gear_onnx.py"
STEPS = {
    "inspect": (["model.onnx", "examples.npz"], ["inspection.json"]),
    "baseline": (["model.onnx", "examples.npz", "inspection.json"], ["baseline.json"]),
    "compile": (["model.onnx", "inspection.json"], ["candidate.onnx"]),
    "verify": (["model.onnx", "candidate.onnx", "examples.npz"], ["verification.json"]),
    "benchmark": (["candidate.onnx", "examples.npz", "verification.json"], ["timing.json"]),
    "select-best": (
        ["model.onnx", "candidate.onnx", "baseline.json", "timing.json", "verification.json"],
        ["selected.onnx", "report.json"],
    ),
}


def test_compiled_workflow_stages_the_drivers_exact_file_contract():
    """Use filenames as symbolic artifact IDs to detect swapped input and output connections."""
    workflow = compile_workflows(load_skills(names=("model-gear",)))["model-gear"]
    state = {
        "target": "worker", "environment": "cpu", "completed": [],
        "inputs": {"driver": "driver.py", "model": "model.onnx", "examples": "examples.npz"},
    }
    assert [step.id for step in workflow.definition.steps] == list(STEPS)
    for step in workflow.definition.steps:
        names, expected = STEPS[step.id]
        command = workflow.command(state)
        assert command["argv"] == ["python3", "/inputs/driver.py", step.id]
        assert command["inputs"] == {name: name for name in ["driver.py", *names]}
        assert command["artifacts"] == sorted(expected)
        state["completed"].append({"step": step.id, "outputs": workflow.cards[step.uses].outputs})


@pytest.fixture(scope="module")
def driver():
    pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    spec = importlib.util.spec_from_file_location("model_gear_onnx", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(onnx, path, last="Identity"):
    helper = onnx.helper
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])
    nodes = [
        helper.make_node("Relu", ["x"], ["activation"]),
        helper.make_node(last, ["activation"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "example", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save_model(model, path)


@pytest.fixture
def files(driver, tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    _model(driver.onnx, store / "model.onnx")
    values = driver.np.array([[-2, -1, 0], [1, 2, 3]], dtype="float32")
    driver.np.savez(store / "examples.npz", x=values)
    return store


def _step(driver, store, action):
    inputs, work = [store.parent / action / folder for folder in ("inputs", "work")]
    inputs.mkdir(parents=True)
    work.mkdir()
    names, expected = STEPS[action]
    for name in names:
        shutil.copyfile(store / name, inputs / name)
    driver.run(action, inputs, work)
    assert sorted(item.name for item in work.iterdir()) == sorted(expected)
    for name in expected:
        shutil.copyfile(work / name, store / name)


def _read(store, name):
    return json.loads((store / f"{name}.json").read_text())


def _update(store, name, **values):
    data = _read(store, name)
    (store / f"{name}.json").write_text(json.dumps({**data, **values}))


def test_real_cpu_optimization_chain(driver, files, capsys):
    assert tuple(STEPS) == driver.ACTIONS
    for action in STEPS:
        _step(driver, files, action)
    assert _read(files, "inspection")["inputs"] == {"x": {"shape": [2, 3], "dtype": "float32"}}
    assert len(driver.onnx.load(files / "candidate.onnx").graph.node) == 1
    report = _read(files, "report")
    assert json.loads(capsys.readouterr().out) == report
    assert report["verification"]["passed"] is True
    assert report["verification"]["max_abs_error"] == {"y": 0.0}
    assert report["runtime"]["provider"] == "CPUExecutionProvider"
    for name in ("baseline", "candidate"):
        measured = report[name]
        assert 0 < measured["p50_ms"] <= measured["p95_ms"]
    selected = (files / "selected.onnx").read_bytes()
    assert selected == (files / report["selected"]).read_bytes()
    assert report["selected_sha256"] == hashlib.sha256(selected).hexdigest()


@pytest.mark.parametrize("median,tail,winner", [
    (9.0, 11.0, "candidate.onnx"),
    (9.6, 11.0, "model.onnx"),
    (8.0, 12.1, "model.onnx"),
])
def test_select_requires_improved_median_and_no_tail_regression(driver, files, median, tail, winner):
    for action in driver.ACTIONS[:-1]:
        _step(driver, files, action)
    _update(files, "baseline", p50_ms=10.0, p95_ms=12.0)
    _update(files, "timing", p50_ms=median, p95_ms=tail)
    _step(driver, files, "select-best")
    assert _read(files, "report")["selected"] == winner
    assert (files / "selected.onnx").read_bytes() == (files / winner).read_bytes()


def test_different_outputs_fail_before_publishing_verification(driver, files):
    _model(driver.onnx, files / "candidate.onnx", last="Neg")
    with pytest.raises(ValueError, match="exceeds numerical tolerance"):
        _step(driver, files, "verify")
    assert not (files.parent / "verify/work/verification.json").exists()


@pytest.mark.parametrize("failure", ["failed", "different_candidate", "different_examples"])
def test_invalid_verification_cannot_reach_benchmark(driver, files, failure):
    for action in driver.ACTIONS[:4]:
        _step(driver, files, action)
    if failure == "failed":
        _update(files, "verification", passed=False)
    elif failure == "different_candidate":
        _model(driver.onnx, files / "candidate.onnx", last="Neg")
    else:
        driver.np.savez(files / "examples.npz", x=driver.np.zeros((2, 3), dtype="float32"))
    with pytest.raises(ValueError, match="verification"):
        _step(driver, files, "benchmark")
    assert not (files.parent / "benchmark/work/timing.json").exists()


@pytest.mark.parametrize("name,changes", [
    ("verification", {"passed": False}),
    ("verification", {"passed": 1}),
    ("timing", {"verification_sha256": "0" * 64}),
    ("timing", {"p95_ms": float("nan")}),
    ("baseline", {"examples_sha256": "a" * 64}),
])
def test_select_rejects_invalid_or_mixed_evidence(driver, files, name, changes):
    for action in driver.ACTIONS[:-1]:
        _step(driver, files, action)
    _update(files, name, **changes)
    with pytest.raises(ValueError):
        _step(driver, files, "select-best")
    assert not list((files.parent / "select-best/work").iterdir())


def test_nonfinite_samples_and_external_tensors_are_rejected(driver, files):
    driver.np.savez(files / "examples.npz", x=driver.np.full((2, 3), driver.np.nan, dtype="float32"))
    with pytest.raises(ValueError, match="finite"):
        _step(driver, files, "inspect")
    model = driver.onnx.load(files / "model.onnx")
    model.graph.initializer.add(name="external", data_location=driver.onnx.TensorProto.EXTERNAL)
    driver.onnx.save_model(model, files / "candidate.onnx")
    with pytest.raises(ValueError, match="External tensor"):
        driver._session(files / "candidate.onnx")
