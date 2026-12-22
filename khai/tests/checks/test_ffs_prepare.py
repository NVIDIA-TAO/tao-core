# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate review-only FFS jobs against actual KHAI tool contracts using synthetic bundles."""

import argparse
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from khai.core.validation import validate_json
from khai.harness.tools.sandbox import EXEC_BASH, execution_bindings


@pytest.fixture(scope="module")
def planner():
    pytest.importorskip("numpy")
    from khai.examples.optimization.ffs import prepare

    return prepare


def _write(path, obj):
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _route():
    return {
        "architecture": "aarch64", "gpu_type": "Thor", "device": 0, "worker_id": "w", "target_id": "lab",
        "available": True, "resource": "gpu", "transport": "openshell-target", "environment": "deploy",
        "approval_required": True, "image": "registry/worker@sha256:" + "a" * 64,
        "max_timeout_seconds": 600, "cleanup": "confirmed",
        "runtime": {
            "gpu": "NVIDIA Thor", "gpu_uuid": "b" * 32, "cuda": True, "compute_capability": "11.0",
            "architecture": "aarch64", "tensorrt": "10.16.1", "packages": {"numpy": "2.3.2"},
            "tools": {"trtexec": "TensorRT"}, "shared_memory": True,
        },
    }


@pytest.fixture
def args(tmp_path):
    _write(tmp_path / "probe.json", {"board": _route()})
    return argparse.Namespace(
        stage="build", probe=tmp_path / "probe.json", bundle=tmp_path, target="board", environment="deploy",
        onnx_sha256=None, scenes_sha256=None,
    )


@pytest.fixture
def bundle(args, planner):
    root, np = args.bundle, planner.np
    for name in ("left", "right", "valid", "disparity", "predictions"):
        shape = (14, 3, 480, 640) if name in ("left", "right") else (14, 480, 640)
        array = np.lib.format.open_memmap(
            root / f"{name}.npy", "w+", shape=shape, dtype=bool if name == "valid" else np.float32,
        )
        array[..., 0, 0] = 1
        del array
    digest = planner.score._sha256
    args.scenes_sha256 = _write(root / "scenes.json", {
        "schema": "khai.stereo-scenes.v1", "dataset": "Middlebury-2021",
        "scenes": [f"scene-{i}" for i in range(14)], "preprocessing": "test",
        "input_sha256": {
            name: digest(root / name) for name in ("left.npy", "right.npy", "disparity.npy", "valid.npy")
        },
    })
    (root / "model.onnx").write_bytes(b"fixture graph")
    (root / "baseline.engine").write_bytes(b"fixture engine")
    args.onnx_sha256 = digest(root / "model.onnx")
    runtime = _route()["runtime"]
    device = {k: runtime[k] for k in ("architecture", "gpu", "gpu_uuid", "compute_capability")}
    device.update(tensorrt="10.16.1.2", cuda_driver=13000, cuda_runtime=13000)
    engine = digest(root / "baseline.engine")
    args.build_sha256 = _write(root / "build.json", {
        "schema": "khai.ffs-build.v1", "device": device, "model_sha256": args.onnx_sha256,
        "engine_sha256": engine, "flags": list(planner.thor.BUILD_FLAGS),
    })
    args.inference_sha256 = _write(root / "inference.json", {
        "schema": "khai.ffs-inference.v1", "scenes": 14, "device": device, "engine_sha256": engine,
        **{f"{n}_sha256": digest(root / f"{n}.npy") for n in ("left", "right", "predictions")},
    })
    return args


def _check_job(planner, args, script, inputs, artifacts):
    result = planner.prepare(args)
    assert result["status"] == "review_required", result
    targets = SimpleNamespace(registered=True, target_profiles={args.target: (args.environment,)})
    bindings = execution_bindings(
        None, targets=targets, managed=True, provenance=SimpleNamespace(), unified=True,
    )
    definition = next(tool.definition for tool in bindings if tool.ref.name == EXEC_BASH)
    assert result["schema"] == "khai.ffs-preparation.v2" and "ask_approval" not in result
    job = result[EXEC_BASH]
    assert "approval_id" not in job and "interpreter" not in job
    validate_json(job, definition.input_schema)
    assert job["target"] == args.target and job["environment"] == args.environment
    assert job["argv"][:3] == ["python3", "-I", f"/inputs/{script}"]
    assert job["inputs"] == {
        script: planner.score._sha256(planner.ROOT / script),
        **{name: planner.score._sha256(args.bundle / name) for name in inputs},
    }
    assert job["artifacts"] == artifacts
    return job["argv"][3:]


def test_thor_jobs_and_scoring_are_isolated(planner, bundle, monkeypatch):
    # Shape and precision are exercised on actual protobufs in test_ffs_export.
    monkeypatch.setattr(planner, "_inspect_graph", lambda path, fp16: None)
    common = ["baseline.engine", "build.json", "left.npy", "right.npy"]
    for stage, inputs, outputs in [
        ("build", ["model.onnx"], ["baseline.engine", "timing.cache", "layers.json", "build.json"]),
        ("infer", common, ["predictions.npy", "inference.json"]),
        ("measure", common, ["timing.json"]),
        ("profile", common, ["profile.json"]),
        ("score", ["predictions.npy", "scenes.json", "disparity.npy", "valid.npy"], ["accuracy.json"]),
    ]:
        bundle.stage = stage
        script = "score.py" if stage == "score" else "thor.py"
        assert _check_job(planner, bundle, script, inputs, outputs) == ([] if stage == "score" else [stage])


def test_cpu_conversion_accepts_only_the_pinned_source_and_no_labels(planner, bundle, monkeypatch):
    bundle.target, bundle.stage = "host", "convert"
    source = bundle.bundle / "source.onnx"
    source.write_bytes(b"reviewed fp32 graph")
    bundle.source_sha256 = planner.score._sha256(source)
    route = _route()
    route.update(resource="cpu", architecture="x86_64", device=None, gpu_type=None)
    route["runtime"] = {
        "architecture": "x86_64", "cuda": False, "packages": {"numpy": "2", "onnx": "1", "onnxruntime": "1"},
    }
    _write(bundle.probe, {"host": route})
    checked = []
    monkeypatch.setattr(planner, "_inspect_graph", lambda path, fp16: checked.append((path, fp16)))
    assert _check_job(
        planner, bundle, "export.py", ["source.onnx", "left.npy", "right.npy"],
        ["model.onnx", "export.json"],
    ) == ["--source-sha256", bundle.source_sha256]
    assert checked == [(source, False)]
    route["runtime"]["packages"]["onnxruntime"] = None
    _write(bundle.probe, {"host": route})
    assert EXEC_BASH not in planner.prepare(bundle)
    route["runtime"]["packages"]["onnxruntime"] = "1"
    _write(bundle.probe, {"host": route})
    bundle.source_sha256 = "a" * 64
    assert EXEC_BASH not in planner.prepare(bundle)


def test_export_requires_stock_experiment_and_known_weights(planner, bundle, monkeypatch):
    bundle.target, bundle.stage = "host", "export"
    host = _route()
    host.update(architecture="x86_64", gpu_type="H100")
    host["runtime"].update(architecture="x86_64", gpu="NVIDIA H100", packages={"numpy": "2", "torch": "2"})
    _write(bundle.probe, {"host": host})
    (bundle.bundle / "model.pth").write_bytes(b"never deserialize on host")
    (bundle.bundle / "experiment.yaml").write_bytes(b"synthetic")
    bundle.checkpoint_sha256 = planner.score._sha256(bundle.bundle / "model.pth")
    result = planner.prepare(bundle)
    assert len(result["blockers"]) == 2 and EXEC_BASH not in result
    host["runtime"]["packages"]["onnx"] = "1.17"
    _write(bundle.probe, {"host": host})
    original = planner.score._sha256
    spec = "ce63044bf094acfb8d27bc55628fcfaa3bcfd9aceb09c3ce49f4b5328fb12dbc"
    monkeypatch.setattr(
        planner.score, "_sha256", lambda p: spec if p.name == "experiment.yaml" else original(p)
    )
    assert _check_job(
        planner, bundle, "export.py", ["model.pth", "experiment.yaml", "left.npy", "right.npy"],
        ["model.onnx", "export.json"],
    ) == ["--checkpoint-sha256", bundle.checkpoint_sha256]
    bundle.checkpoint_sha256 = "a" * 64
    assert EXEC_BASH not in planner.prepare(bundle)


@pytest.mark.parametrize("section,change", [
    ("route", {"available": False}), ("route", {"approval_required": False}),
    ("route", {"image": "registry/img:latest"}), ("route", {"environment": "other"}),
    ("route", {"transport": "remote"}), ("route", {"cleanup": "unknown"}),
    ("runtime", {"architecture": "x86_64", "gpu": "NVIDIA H100"}),
    ("runtime", {"gpu": "NVIDIA Orin"}), ("runtime", {"gpu_uuid": None}),
    ("runtime", {"compute_capability": "9.0"}), ("runtime", {"shared_memory": False}),
    ("runtime", {"tools": {"trtexec": None}}), ("runtime", {"tensorrt": "10.160.1"}),
])
def test_unqualified_route_and_missing_data_are_both_reported(args, planner, section, change):
    route = _route()
    (route if section == "route" else route["runtime"]).update(change)
    _write(args.probe, {"board": route})
    result = planner.prepare(args)
    assert len(result["blockers"]) == 2 and EXEC_BASH not in result


@pytest.mark.parametrize("stage,file", [
    ("build", "model.onnx"), ("build", "scenes.json"), ("infer", "baseline.engine"),
    ("measure", "build.json"), ("profile", "right.npy"), ("score", "predictions.npy"),
    ("score", "inference.json"), ("score", "valid.npy"),
])
def test_changed_artifact_never_emits_a_review_request(planner, bundle, stage, file):
    bundle.stage = stage
    (bundle.bundle / file).write_bytes(b"different")
    result = planner.prepare(bundle)
    assert result["status"] == "blocked" and EXEC_BASH not in result


def test_receipt_must_match_gpu_version_and_source(planner, bundle):
    bundle.stage = "infer"
    for change in ({"gpu_uuid": "9" * 32}, {"tensorrt": "10.16.2"}, {"tensorrt": "10.16.1.3"}):
        route = _route()
        route["runtime"].update(change)
        _write(bundle.probe, {"board": route})
        assert EXEC_BASH not in planner.prepare(bundle)
    _write(bundle.probe, {"board": _route()})
    bundle.onnx_sha256 = "4" * 64
    assert EXEC_BASH not in planner.prepare(bundle)


def test_absent_target_blocks_cli(planner, args, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "prepare", "build", "--target", "unknown", "--environment", "deploy",
        "--probe", str(args.probe), "--bundle", str(args.bundle),
    ])
    assert planner.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert EXEC_BASH not in result and "absent" in result["blockers"][0]
