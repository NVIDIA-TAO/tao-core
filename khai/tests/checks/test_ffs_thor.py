# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract checks only. No CUDA device, TensorRT build or performance claims."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def driver():
    pytest.importorskip("numpy")
    from khai.examples.optimization.ffs import thor

    return thor


@pytest.fixture
def cuda():
    gpu = SimpleNamespace(
        name=b"NVIDIA Thor", integrated=True, major=11, minor=0, uuid=SimpleNamespace(bytes=bytes(range(16)))
    )
    return SimpleNamespace(
        cudaGetDeviceCount=lambda: (0, 1), cudaGetDeviceProperties=lambda _: (0, gpu),
        cudaDriverGetVersion=lambda: (0, 13000), cudaRuntimeGetVersion=lambda: (0, 13000),
    )


@pytest.mark.parametrize("stage", ("build", "infer", "measure", "profile"))
def test_no_host_or_cpu_fallback(driver, monkeypatch, tmp_path, stage):
    monkeypatch.setattr(driver.platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="aarch64"):
        driver.run(stage, tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field,value", [
    ("name", b"NVIDIA Thor MIG 2g.0gb"), ("name", b"NVIDIA H100"), ("major", 8), ("minor", 1),
    ("integrated", False), ("uuid", SimpleNamespace(bytes=bytes(16))),
])
def test_physical_device_only(driver, cuda, field, value):
    setattr(cuda.cudaGetDeviceProperties(0)[1], field, value)
    with pytest.raises(RuntimeError, match="physical"):
        driver._device(cuda, "10.16.1")


@pytest.mark.parametrize("name", (b"NVIDIA Thor", b"NVIDIA Jetson AGX Thor"))
def test_registered_device_identity(driver, cuda, name):
    gpu = cuda.cudaGetDeviceProperties(0)[1]
    gpu.name = name.ljust(256, b"\0")
    device = driver._device(cuda, "10.16.1")
    assert device["gpu"] == name.decode("ascii")
    assert device["gpu_uuid"] == "000102030405060708090a0b0c0d0e0f"
    assert device["compute_capability"] == "11.0"


def test_device_and_version_failures(driver, cuda):
    with pytest.raises(RuntimeError, match="TensorRT"):
        driver._device(cuda, "10.160.1")
    cuda.cudaGetDeviceCount = lambda: (0, 2)
    with pytest.raises(RuntimeError, match="one visible"):
        driver._device(cuda, "10.16.1")
    cuda.cudaGetDeviceCount = lambda: (802, 0)
    with pytest.raises(RuntimeError, match="802"):
        driver._device(cuda, "10.16.1")


@pytest.fixture
def staged_build(driver, cuda, monkeypatch, tmp_path):
    work = tmp_path / "build"
    work.mkdir()
    model = tmp_path / "model.onnx"
    model.write_bytes(b"opaque fixture")
    trt = Mock(__version__="10.16.1.0")
    plan = trt.Runtime.return_value.deserialize_cuda_engine.return_value
    plan.num_io_tensors = 3
    plan.num_aux_streams = 0
    plan.get_tensor_name.side_effect = list(driver.SHAPES).__getitem__
    plan.get_tensor_shape.side_effect = driver.SHAPES.__getitem__
    plan.get_tensor_mode.side_effect = lambda k: (
        trt.TensorIOMode.OUTPUT if k == "disparity" else trt.TensorIOMode.INPUT
    )
    plan.get_tensor_location.return_value = trt.TensorLocation.DEVICE
    plan.get_tensor_dtype.return_value = trt.float32
    plan.get_tensor_format.return_value = trt.TensorFormat.LINEAR
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=cuda))
    monkeypatch.setattr(driver.platform, "machine", lambda: "aarch64")

    def simulate(argv, stdout, **kwargs):
        assert argv[0] == "trtexec"
        assert set(argv[1:]) == {
            "--stronglyTyped", "--builderOptimizationLevel=5", "--maxAuxStreams=0",
            "--profilingVerbosity=detailed", "--skipInference", f"--onnx={model}",
            f"--saveEngine={work}/baseline.engine", f"--timingCacheFile={work}/timing.cache",
            f"--exportLayerInfo={work}/layers.json",
        }
        stdout.write(b"TensorRT version: 10.16.1\n")
        (work / "baseline.engine").write_bytes(b"fixture")
        (work / "timing.cache").write_bytes(b"cache")
        (work / "layers.json").write_text('{"Layers": [{"Name": "fixture"}]}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", simulate)
    driver.run("build", tmp_path, work)
    return trt, work


def test_checked_build_and_rejection_before_deserialization(driver, cuda, tmp_path, staged_build):
    trt, work = staged_build
    model = tmp_path / "model.onnx"
    plan = trt.Runtime.return_value.deserialize_cuda_engine.return_value
    receipt = json.loads((work / "build.json").read_text())
    assert receipt["model_sha256"] == driver._sha256(model)
    assert receipt["engine_sha256"] == driver._sha256(work / "baseline.engine")
    assert model.read_bytes() == b"opaque fixture"
    with pytest.raises(ValueError, match="fresh"):
        driver.run("build", tmp_path, work)
    plan.get_tensor_dtype.return_value = trt.float16
    with pytest.raises(ValueError, match="binding"):
        driver._validate_engine(plan, trt)
    trt.Runtime.reset_mock()
    cuda.cudaGetDeviceProperties(0)[1].uuid.bytes = b"X" * 16
    with pytest.raises(ValueError, match="differ"):
        driver.run("measure", work, tmp_path)
    cuda.cudaGetDeviceProperties(0)[1].uuid.bytes = bytes(range(16))
    (work / "baseline.engine").write_bytes(b"changed")
    for stage in ("infer", "measure", "profile"):
        with pytest.raises(ValueError, match="differ"):
            driver.run(stage, work, tmp_path)
    trt.Runtime.assert_not_called()


@pytest.mark.parametrize("stage,name", (("infer", "inference"), ("measure", "timing")))
def test_postbuild_reports_are_diagnostic(driver, staged_build, tmp_path, monkeypatch, stage, name):
    _, inputs = staged_build
    for side in ("left", "right"):
        (inputs / f"{side}.npy").write_bytes(side.encode())
    monkeypatch.setattr(driver, "_images", Mock())
    execute = Mock(return_value={})
    monkeypatch.setattr(driver, "_execute", execute)
    driver.run(stage, inputs, tmp_path)
    assert execute.call_args.args[-1] is (stage == "measure")
    report = json.loads((tmp_path / f"{name}.json").read_text())
    assert report["schema"] == f"khai.ffs-{name}.v1"
    assert report["purpose"] == "diagnostic"
    assert report["engine_sha256"] == driver._sha256(inputs / "baseline.engine")
    assert report["left_sha256"] == driver._sha256(inputs / "left.npy")
    assert report["right_sha256"] == driver._sha256(inputs / "right.npy")


def test_profile_loads_the_first_real_pair_and_requires_layer_data(driver, monkeypatch, tmp_path):
    np = driver.np
    monkeypatch.setattr(driver, "SCENES", 1)
    data = np.ones((1, 3, 480, 640), dtype=np.float32)
    np.save(tmp_path / "left.npy", data)
    images = {"left_image": driver._images(tmp_path / "left.npy"), "right_image": data + 1}
    output = tmp_path / "profile.json"

    def check_flags(version, *flags):
        assert "--separateProfileRun" in flags and f"--exportProfile={output}" in flags
        files = next(f.split("=", 1)[1] for f in flags if f.startswith("--loadInputs="))
        paths = dict(item.split(":") for item in files.split(","))
        for name, stack in images.items():
            assert Path(paths[name]).read_bytes() == stack[0].tobytes()
        output.write_text('[{"count":1}]')

    monkeypatch.setattr(driver, "_trtexec", check_flags)
    with pytest.raises(ValueError, match="profile"):
        driver._profile(tmp_path / "baseline.engine", images, output, "10.16.1")
    data[0, 0, 0, 0] = np.nan
    np.save(tmp_path / "right.npy", data)
    with pytest.raises(ValueError, match="finite"):
        driver._images(tmp_path / "right.npy")


@pytest.fixture
def events(driver):
    cuda = Mock()
    cuda.cudaEventCreate.side_effect = [(0, i) for i in range(driver.ITERATIONS + 1)]
    for call in (cuda.cudaEventRecord, cuda.cudaStreamSynchronize, cuda.cudaEventSynchronize,
                 cuda.cudaEventDestroy):
        call.return_value = (0,)
    return cuda


@pytest.mark.parametrize(("mode", "clock", "complete"), [
    ("MAXN", 1000, True), ("MAXN", None, False), (None, 1000, False),
])
def test_diagnostic_rounds_and_missing_telemetry(driver, monkeypatch, events, mode, clock, complete):
    monkeypatch.setattr(driver, "_power_mode", lambda: mode)
    monkeypatch.setattr(driver, "_clock_mhz", lambda: clock)
    events.cudaEventElapsedTime.side_effect = [(0, ms) for ms in range(1, 7) for _ in range(20)]
    enqueue = Mock()
    result = driver._measure(events, 5, enqueue)
    assert enqueue.call_count == 140
    assert result["rounds_ms"] == [1, 2, 3, 4, 5, 6]
    assert result["median_ms"] == 3.5 and result["fps"] == pytest.approx(1000 / 3.5)
    assert result["clock_mhz"] == [clock] * 6 and result["telemetry_complete"] is complete
    assert events.cudaEventDestroy.call_count == 21


def test_known_power_mode_mismatch_stops_before_conditioning(driver, monkeypatch, events):
    monkeypatch.setattr(driver, "_power_mode", lambda: "50W")
    enqueue = Mock()
    with pytest.raises(RuntimeError, match="MAXN"):
        driver._measure(events, 5, enqueue)
    enqueue.assert_not_called()


def test_measure_has_no_wall_clock_fallback_and_releases_events(driver, monkeypatch, events):
    monkeypatch.setattr(driver, "_power_mode", lambda: None)
    monkeypatch.setattr(driver, "_clock_mhz", lambda: None)
    cuda = events
    cuda.cudaEventElapsedTime.return_value = (0, float("nan"))
    enqueue = Mock()
    with pytest.raises(RuntimeError, match="Invalid CUDA event"):
        driver._measure(cuda, 5, enqueue)
    assert enqueue.call_count == 2 * driver.ITERATIONS  # conditioning, then the failing first round
    assert cuda.cudaEventDestroy.call_count == driver.ITERATIONS + 1


@pytest.mark.parametrize("measure", (True, False))
def test_named_buffers_copy_count_and_cleanup_on_enqueue_failure(driver, monkeypatch, tmp_path, measure):
    np = driver.np
    cuda, engine = Mock(), Mock()
    cuda.cudaStreamCreate.return_value = (0, 42)
    cuda.cudaMalloc.side_effect = [(0, 10), (0, 20), (0, 30)]
    for call in (cuda.cudaMemcpyAsync, cuda.cudaStreamSynchronize, cuda.cudaFree, cuda.cudaStreamDestroy):
        call.return_value = (0,)
    context = engine.create_execution_context.return_value
    context.execute_async_v3.side_effect = [True, False]
    images = {key: np.ones((14, 3, 2, 2), dtype=np.float32) for key in ("left_image", "right_image")}
    monkeypatch.setattr(driver, "SHAPES", {
        "left_image": (1, 3, 2, 2), "right_image": (1, 3, 2, 2), "disparity": (1, 1, 2, 2),
    })
    monkeypatch.setattr(driver, "_measure", lambda cuda, stream, enqueue: (enqueue(), enqueue()))
    monkeypatch.setattr(np, "empty", np.zeros)
    with pytest.raises(RuntimeError, match="enqueue"):
        driver._execute(engine, cuda, images, tmp_path, measure)
    assert [call.args for call in context.set_tensor_address.call_args_list] == [
        ("left_image", 10), ("right_image", 20), ("disparity", 30),
    ]
    copies = [call.args for call in cuda.cudaMemcpyAsync.call_args_list]
    assert all(copy[-1] == 42 for copy in copies)
    assert all(call.args == (42,) for call in context.execute_async_v3.call_args_list)
    assert copies[0][:3] == (10, images["left_image"][0].ctypes.data, 48)
    assert copies[1][:3] == (20, images["right_image"][0].ctypes.data, 48)
    if measure:
        assert len(copies) == 2  # One upload. No per-iteration host transfers.
    else:
        assert len(copies) == 5
        assert copies[2][1:3] == (30, 16)
        assert copies[3][1] == images["left_image"][1].ctypes.data
        assert copies[4][1] == images["right_image"][1].ctypes.data
    assert {call.args[0] for call in cuda.cudaFree.call_args_list} == {10, 20, 30}
    cuda.cudaStreamDestroy.assert_called_once_with(42)
    assert not list(tmp_path.iterdir())
