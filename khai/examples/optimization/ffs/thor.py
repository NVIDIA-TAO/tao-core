# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one approved stage of the native, static FFS baseline inside a fresh Thor target.

Only stage the validated explicit-FP16 graph or this run's trusted engine and build receipt.
The deploy image supplies TensorRT 10.16, trtexec, NumPy and CUDA Python bindings.
"""

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

SCENES = 14
SHAPES = {"left_image": (1, 3, 480, 640), "right_image": (1, 3, 480, 640), "disparity": (1, 1, 480, 640)}
BUILD_FLAGS = (
    "--stronglyTyped", "--builderOptimizationLevel=5", "--maxAuxStreams=0",
    "--profilingVerbosity=detailed", "--skipInference",
)
STAGES = ("build", "infer", "measure", "profile")
ROUNDS, ITERATIONS = 6, 20


def _sha256(path: Path) -> str:
    if not path.stat().st_size:
        raise ValueError(f"Empty {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, allow_nan=False, sort_keys=True) + "\n")


def _cuda(call, *args):
    status, *values = call(*args)
    if int(status):
        raise RuntimeError(f"{call.__name__} failed with CUDA status {status}")
    return values[0] if values else None


def _device(cuda, version: str) -> dict:
    if not version.startswith("10.16."):
        raise RuntimeError("TensorRT 10.16 required")
    if _cuda(cuda.cudaGetDeviceCount) != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    gpu = _cuda(cuda.cudaGetDeviceProperties, 0)
    name = bytes(gpu.name).partition(b"\0")[0].decode("ascii")
    uuid = bytes(gpu.uuid.bytes)
    if (
        name not in {"NVIDIA Thor", "NVIDIA Jetson AGX Thor"}
        or not gpu.integrated or (gpu.major, gpu.minor) != (11, 0)
        or len(uuid) != 16 or not any(uuid)
    ):
        raise RuntimeError("Expected a physical integrated NVIDIA Thor, CC 11.0, with a CUDA UUID")
    return {
        "gpu": name, "gpu_uuid": uuid.hex(), "compute_capability": "11.0", "architecture": "aarch64",
        "tensorrt": version, "cuda_runtime": _cuda(cuda.cudaRuntimeGetVersion),
        "cuda_driver": _cuda(cuda.cudaDriverGetVersion),
    }


def _trtexec(version: str, *flags: str) -> None:
    # Keep verbose layer logs out of the command channel's output budget.
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(
            ["trtexec", *flags], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=600
        )
        log.seek(0)
        if result.returncode:
            raise RuntimeError(f"trtexec failed with exit code {result.returncode}")
        match = re.search(rb"TensorRT version: (\d+\.\d+\.\d+)\b", log.read(65536))
        if not match or match[1].decode() != ".".join(version.split(".")[:3]):
            raise RuntimeError("trtexec and Python TensorRT versions differ or could not be verified")


def _validate_engine(engine, trt) -> None:
    if engine is None or engine.num_aux_streams or engine.num_io_tensors != len(SHAPES):
        raise ValueError("Invalid FFS engine or unexpected auxiliary streams")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = trt.TensorIOMode.OUTPUT if name == "disparity" else trt.TensorIOMode.INPUT
        if (
            name not in SHAPES or tuple(engine.get_tensor_shape(name)) != SHAPES[name]
            or engine.get_tensor_dtype(name) != trt.float32 or engine.get_tensor_mode(name) != mode
            or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
        ):
            raise ValueError(f"Unexpected FFS engine binding {name}")


def _images(path: Path) -> np.ndarray:
    array = np.lib.format.open_memmap(path, mode="r")
    if (
        array.shape != (SCENES, *SHAPES["left_image"][1:]) or array.dtype != np.float32
        or array.offset + array.nbytes != path.stat().st_size or not np.isfinite(array).all()
    ):
        raise ValueError(f"Expected {SCENES} finite float32 stereo inputs in {path.name}")
    return np.ascontiguousarray(array)


def _profile(engine: Path, images: dict, path: Path, version: str) -> None:
    with tempfile.TemporaryDirectory() as temp:
        for name, stack in images.items():
            stack[0].tofile(Path(temp) / name)
        files = ",".join(f"{name}:{temp}/{name}" for name in images)
        _trtexec(
            version, f"--loadEngine={engine}", f"--loadInputs={files}",
            "--separateProfileRun", f"--exportProfile={path}",
        )
    rows = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(rows, list) or len(rows) < 2 or type(rows[0]["count"]) is not int
        or rows[0]["count"] < 1
        or any(
            not row["name"] or not math.isfinite(row["averageMs"]) or row["averageMs"] < 0
            for row in rows[1:]
        )
        or not any(row["averageMs"] > 0 for row in rows[1:])
    ):
        raise ValueError("Missing or invalid TensorRT per-layer profile")


def _clock_mhz() -> float | None:
    try:
        hz = int(Path("/sys/class/devfreq/gpu-gpc-0/cur_freq").read_text())
        return hz / 1e6 if hz > 0 else None
    except (OSError, ValueError):
        return None


def _power_mode() -> str | None:
    try:
        result = subprocess.run(
            ["/usr/sbin/nvpmodel", "-q"], capture_output=True, text=True, check=True, timeout=3
        )
    except (OSError, subprocess.SubprocessError):
        return None
    mode = re.search(r"NV Power Mode:\s*([^\r\n]+)", result.stdout)
    return mode[1].strip() if mode else None


def _measure(cuda, stream, enqueue) -> dict:
    mode = _power_mode()
    if mode is not None and mode != "MAXN":
        raise RuntimeError("Requested Thor MAXN power mode is not active")
    samples, clocks = [], []
    with ExitStack() as resources:
        events = []
        for _ in range(ITERATIONS + 1):
            event = _cuda(cuda.cudaEventCreate)
            resources.callback(_cuda, cuda.cudaEventDestroy, event)
            events.append(event)
        for _ in range(ITERATIONS):
            enqueue()
        _cuda(cuda.cudaStreamSynchronize, stream)
        for _ in range(ROUNDS):
            _cuda(cuda.cudaEventRecord, events[0], stream)
            for event in events[1:]:
                enqueue()
                _cuda(cuda.cudaEventRecord, event, stream)
            _cuda(cuda.cudaEventSynchronize, events[-1])
            clocks.append(_clock_mhz())
            times = [_cuda(cuda.cudaEventElapsedTime, a, b) for a, b in zip(events, events[1:])]
            if any(not math.isfinite(t) or t <= 0 for t in times):
                raise RuntimeError("Invalid CUDA event timing")
            samples.append(times)
    rounds = [statistics.median(row) for row in samples]
    median = statistics.median(rounds)
    return {
        "scope": "engine-only", "method": "cuda-events", "batch": 1, "input_index": 0,
        "conditioning_iterations": ITERATIONS, "samples_ms": samples, "rounds_ms": rounds,
        "median_ms": median, "fps": 1000 / median, "clock_mhz": clocks, "power_mode": mode,
        "telemetry_complete": mode == "MAXN" and all(clock is not None for clock in clocks),
    }


def _execute(engine, cuda, images: dict, work: Path, measure: bool) -> dict:
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Cannot create TensorRT execution context")
    with ExitStack() as resources:
        stream = _cuda(cuda.cudaStreamCreate)
        resources.callback(_cuda, cuda.cudaStreamDestroy, stream)
        addresses = {}
        for name, shape in SHAPES.items():
            address = _cuda(cuda.cudaMalloc, math.prod(shape) * np.dtype(np.float32).itemsize)
            resources.callback(_cuda, cuda.cudaFree, address)
            if not context.set_tensor_address(name, int(address)):
                raise RuntimeError(f"Cannot bind {name}")
            addresses[name] = address
        resources.callback(_cuda, cuda.cudaStreamSynchronize, stream)

        def enqueue() -> None:
            if not context.execute_async_v3(int(stream)):
                raise RuntimeError("TensorRT enqueue failed")

        kind = cuda.cudaMemcpyKind

        def upload(index: int) -> None:
            # Keep copies and execution ordered even when CUDA stages pageable host buffers.
            for name, stack in images.items():
                image = stack[index]
                _cuda(
                    cuda.cudaMemcpyAsync, addresses[name], image.ctypes.data, image.nbytes,
                    kind.cudaMemcpyHostToDevice, stream,
                )

        if measure:
            upload(0)
            return _measure(cuda, stream, enqueue)
        output = np.empty((SCENES, *SHAPES["disparity"][2:]), dtype=np.float32)
        for index, prediction in enumerate(output):
            upload(index)
            enqueue()
            _cuda(
                cuda.cudaMemcpyAsync, prediction.ctypes.data, addresses["disparity"], prediction.nbytes,
                kind.cudaMemcpyDeviceToHost, stream,
            )
            _cuda(cuda.cudaStreamSynchronize, stream)
            if not np.isfinite(prediction).all():
                raise ValueError(f"Non-finite disparity at scene {index}")
    path = work / "predictions.npy"
    with path.open("xb") as stream:
        np.save(stream, output, allow_pickle=False)
    return {"scenes": SCENES, "predictions_sha256": _sha256(path)}


def run(stage: str, inputs: Path, work: Path) -> None:
    """Require the pinned live device and bind every stage to the original build."""
    if stage not in STAGES:
        raise ValueError("Unknown Thor stage")
    if platform.machine() != "aarch64":
        raise RuntimeError("A native aarch64 Thor worker is required")
    import tensorrt as trt
    from cuda.bindings import runtime as cuda

    device = _device(cuda, trt.__version__)
    if stage == "build":
        model, engine = inputs / "model.onnx", work / "baseline.engine"
        cache, layers = work / "timing.cache", work / "layers.json"
        model_hash = _sha256(model)
        if any(path.exists() for path in (engine, cache, layers)):
            raise ValueError("Baseline build requires fresh output paths")
        _trtexec(
            trt.__version__, *BUILD_FLAGS, f"--onnx={model}", f"--saveEngine={engine}",
            f"--timingCacheFile={cache}", f"--exportLayerInfo={layers}",
        )
        if not json.loads(layers.read_text(encoding="utf-8"))["Layers"]:
            raise ValueError("Missing TensorRT layer information")
        report = {
            "schema": "khai.ffs-build.v1", "device": device, "engine_sha256": _sha256(engine),
            "model_sha256": model_hash, "timing_cache_sha256": _sha256(cache),
            "layers_sha256": _sha256(layers), "flags": list(BUILD_FLAGS),
        }
    else:
        engine = inputs / "baseline.engine"
        report = json.loads((inputs / "build.json").read_text(encoding="utf-8"))
        if (
            report["schema"] != "khai.ffs-build.v1" or report["device"] != device
            or report["flags"] != list(BUILD_FLAGS) or report["engine_sha256"] != _sha256(engine)
        ):
            raise ValueError("The engine, build settings or device differ from the baseline")
        images = {f"{side}_image": _images(inputs / f"{side}.npy") for side in ("left", "right")}
        if stage == "profile":
            _profile(engine, images, work / "profile.json", trt.__version__)
            return

    logger = trt.Logger(trt.Logger.WARNING)
    # Match trtexec's built-in NVIDIA registry. No external plugin library is loaded.
    if not trt.init_libnvinfer_plugins(logger, ""):
        raise RuntimeError("TensorRT standard plugin initialization failed")
    runtime = trt.Runtime(logger)
    plan = runtime.deserialize_cuda_engine(engine.read_bytes())
    _validate_engine(plan, trt)
    if stage == "build":
        _write(work / "build.json", report)
        return
    name = "timing" if stage == "measure" else "inference"
    result = _execute(plan, cuda, images, work, stage == "measure")
    _write(work / f"{name}.json", {
        "schema": f"khai.ffs-{name}.v1", "purpose": "diagnostic",
        "device": device, "engine_sha256": report["engine_sha256"],
        "left_sha256": _sha256(inputs / "left.npy"), "right_sha256": _sha256(inputs / "right.npy"), **result,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage, Path("/inputs"), Path("/work"))
