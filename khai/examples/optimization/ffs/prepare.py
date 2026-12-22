# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare one review request for the native FFS diagnostic. Never upload, approve or execute a job."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from khai.core.contracts.targets import MAX_BATCH_BYTES, MAX_FILE_BYTES, MAX_TIMEOUT, valid_target_name
from khai.examples.optimization.ffs import score, thor

ROOT = Path(__file__).resolve().parent
IMAGES = ("left.npy", "right.npy")
LABELS = ("scenes.json", "disparity.npy", "valid.npy")
STAGES = {
    "export": ("export.py", ("model.pth", "experiment.yaml", *IMAGES), ("model.onnx", "export.json")),
    "convert": ("export.py", ("source.onnx", *IMAGES), ("model.onnx", "export.json")),
    "build": ("thor.py", ("model.onnx",), ("baseline.engine", "timing.cache", "layers.json", "build.json")),
    "infer": ("thor.py", ("baseline.engine", "build.json", *IMAGES), ("predictions.npy", "inference.json")),
    "measure": ("thor.py", ("baseline.engine", "build.json", *IMAGES), ("timing.json",)),
    "profile": ("thor.py", ("baseline.engine", "build.json", *IMAGES), ("profile.json",)),
    "score": ("score.py", ("predictions.npy", *LABELS), ("accuracy.json",)),
}


def _json(path: Path) -> dict:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError(f"Oversized {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return data


def _check_route(args: argparse.Namespace) -> dict:
    route = _json(args.probe).get(args.target)
    if (
        not valid_target_name(args.target) or not valid_target_name(args.environment)
        or not isinstance(route, dict)
    ):
        raise ValueError("Requested target is absent from the probe or has an invalid name")
    runtime = route.get("runtime")
    resource = "cpu" if args.stage == "convert" else "gpu"
    needs_cuda = resource == "gpu"
    if (
        route.get("transport") != "openshell-target" or route.get("resource") != resource
        or route.get("environment") != args.environment or route.get("approval_required") is not True
        or route.get("available") is not True or route.get("cleanup") != "confirmed"
        or route.get("max_timeout_seconds") != MAX_TIMEOUT
        or not re.fullmatch(r"\S+@sha256:[a-f0-9]{64}", str(route.get("image")))
        or not isinstance(runtime, dict) or runtime.get("cuda") is not needs_cuda
    ):
        raise ValueError("Require a pinned OpenShell profile with approval and verified cleanup")
    if needs_cuda and (
        not re.fullmatch(r"[a-f0-9]{32}", str(runtime.get("gpu_uuid"))) or runtime["gpu_uuid"] == "0" * 32
    ):
        raise ValueError("Missing physical GPU UUID")
    arch = "x86_64" if args.stage in ("export", "convert") else "aarch64"
    if route.get("architecture") != arch or runtime.get("architecture") != arch:
        raise ValueError(f"{args.stage} requires {arch}")
    packages = runtime.get("packages")
    if not isinstance(packages, dict) or not packages.get("numpy"):
        raise ValueError("Profile lacks NumPy")
    if resource == "cpu":
        if not packages.get("onnx") or not packages.get("onnxruntime"):
            raise ValueError("Host conversion requires ONNX and ONNX Runtime")
    elif args.stage == "export":
        # The generic probe does not report onnxruntime-gpu or TAO. export.py checks those in isolation.
        if not packages.get("torch") or not packages.get("onnx"):
            raise ValueError("Host export profile requires PyTorch and ONNX")
    elif (
        runtime.get("gpu") not in ("NVIDIA Thor", "NVIDIA Jetson AGX Thor")
        or runtime.get("compute_capability") != "11.0" or runtime.get("shared_memory") is not True
        or not re.fullmatch(r"10\.16\.\d+(?:\.\d+)*", str(runtime.get("tensorrt")))
        or not isinstance(runtime.get("tools"), dict) or not runtime["tools"].get("trtexec")
    ):
        raise ValueError("Require integrated Thor SM 11.0, TensorRT 10.16.x and trtexec")
    return route


def _inspect_graph(path: Path, *, fp16: bool) -> None:
    """Read the protobuf as data only. A digest alone does not establish graph precision."""
    try:
        from google.protobuf.message import DecodeError

        from khai.examples.optimization.ffs import export
    except ImportError as error:
        raise ValueError("ONNX and ONNX Runtime are required for the local graph check") from error
    onnx = export.onnx
    dtype = onnx.TensorProto.FLOAT16 if fp16 else onnx.TensorProto.FLOAT
    try:
        export._check_graph(onnx.load_model_from_string(path.read_bytes()), dtype)
    except (DecodeError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError, ValueError) as e:
        expected = "explicit FP16" if fp16 else "FP32"
        raise ValueError(f"Expected a valid standalone {expected} FFS graph in {path.name}") from e


def _check_data(bundle: Path, digests: dict) -> None:
    scenes = score._manifest(bundle / "scenes.json")
    if scenes.get("input_sha256") != {name: digests[name] for name in (*IMAGES, *LABELS[1:])}:
        raise ValueError("Scene manifest must bind all four evaluation arrays in order")
    for name in IMAGES:
        thor._images(bundle / name)
    gt = score._stack(bundle / "disparity.npy", np.float32)
    valid = score._stack(bundle / "valid.npy", np.bool_)
    if not valid.any(axis=(1, 2)).all() or np.any(valid & (~np.isfinite(gt) | (gt <= 0))):
        raise ValueError("Every scene needs valid pixels and finite positive masked disparity")


def _check_receipts(args: argparse.Namespace, runtime: dict, digests: dict) -> None:
    build = _json(args.bundle / "build.json")
    device = build.get("device")
    identity = ("architecture", "gpu", "gpu_uuid", "compute_capability")
    # NvInferVersion.h reports only the first three parts. The actual jobs also compare
    # their full imported versions with the receipt before deserializing an engine.
    version = re.escape(runtime["tensorrt"])
    if runtime["tensorrt"].count(".") == 2:
        version += r"(?:\.\d+)?"
    if (
        build.get("schema") != "khai.ffs-build.v1" or build.get("flags") != list(thor.BUILD_FLAGS)
        or not isinstance(device, dict) or not re.fullmatch("[0-9a-f]{64}", str(build.get("engine_sha256")))
        or any(device.get(key) != runtime[key] for key in identity)
        or not re.fullmatch(version, str(device.get("tensorrt")))
        or not re.fullmatch("[0-9a-f]{64}", args.onnx_sha256 or "")
        or build.get("model_sha256") != args.onnx_sha256
    ):
        raise ValueError("Build receipt does not match the requested baseline and device")
    if args.stage != "score":
        if build["engine_sha256"] != digests["baseline.engine"]:
            raise ValueError("Engine differs from the approved build")
        return
    inference = _json(args.bundle / "inference.json")
    if (
        inference.get("schema") != "khai.ffs-inference.v1" or inference.get("scenes") != 14
        or inference.get("device") != device or inference.get("engine_sha256") != build["engine_sha256"]
        or any(
            inference.get(f"{name}_sha256") != digests[f"{name}.npy"]
            for name in ("left", "right", "predictions")
        )
    ):
        raise ValueError("Inference receipt does not match the build, evaluation pairs or predictions")


def _files(args: argparse.Namespace, names: tuple[str, ...]) -> dict:
    # The operator reviews the receipts. Only the requested inputs go into the sandbox.
    required = set((*names, *IMAGES, *LABELS))
    if args.stage == "score":
        required.update(("build.json", "inference.json"))
    missing = sorted(name for name in required if not (args.bundle / name).is_file())
    if missing:
        raise ValueError("Missing files: " + ", ".join(missing))
    sizes = {name: (args.bundle / name).stat().st_size for name in required}
    total = sum(sizes[name] for name in names) + (ROOT / STAGES[args.stage][0]).stat().st_size
    if (
        any(size < 1 or size > MAX_FILE_BYTES for size in sizes.values())
        or total > MAX_BATCH_BYTES
        or sizes["scenes.json"] > 1024 * 1024
    ):
        raise ValueError("Empty or oversized input")
    digests = {name: score._sha256(args.bundle / name) for name in required}
    pins = {"scenes.json": args.scenes_sha256}
    if args.stage == "export":
        pins["model.pth"] = args.checkpoint_sha256
        pins["experiment.yaml"] = "ce63044bf094acfb8d27bc55628fcfaa3bcfd9aceb09c3ce49f4b5328fb12dbc"
    elif args.stage == "convert":
        pins["source.onnx"] = args.source_sha256
    elif args.stage == "build":
        pins["model.onnx"] = args.onnx_sha256
    else:
        pins["build.json"] = args.build_sha256
        if args.stage == "score":
            pins["inference.json"] = args.inference_sha256
    for name, expected in pins.items():
        if digests[name] != expected:
            raise ValueError(f"Missing or mismatched trusted SHA-256 for {name}")
    if args.stage == "build":
        _inspect_graph(args.bundle / "model.onnx", fp16=True)
    elif args.stage == "convert":
        _inspect_graph(args.bundle / "source.onnx", fp16=False)
    _check_data(args.bundle, digests)
    return digests


def prepare(args: argparse.Namespace) -> dict:
    """Return a reviewable exec_bash payload only after both route and artifact checks pass."""
    script, names, outputs = STAGES[args.stage]
    result = {
        "schema": "khai.ffs-preparation.v2", "purpose": "diagnostic", "stage": args.stage,
        "target": args.target, "environment": args.environment, "status": "blocked",
    }
    blockers = []
    try:
        route = _check_route(args)
    except (ValueError, OSError) as error:
        blockers.append(f"Probe: {error}")
    try:
        digests = _files(args, names)
    except (ValueError, OSError, EOFError) as error:
        blockers.append(f"Inputs: {error}")
    if blockers:
        return {**result, "blockers": blockers}
    argv = ["python3", "-I", f"/inputs/{script}"]
    if args.stage == "export":
        argv.extend(["--checkpoint-sha256", args.checkpoint_sha256])
    elif args.stage == "convert":
        argv.extend(["--source-sha256", args.source_sha256])
    elif args.stage != "build":
        try:
            _check_receipts(args, route["runtime"], digests)
        except (ValueError, OSError) as error:
            return {**result, "blockers": [str(error)]}
    if script == "thor.py":
        argv.append(args.stage)
    return {
        **result, "status": "review_required", "image": route["image"],
        "gpu_uuid": route["runtime"].get("gpu_uuid"),
        "scenes_sha256": digests["scenes.json"],
        "exec_bash": {
            "target": args.target, "environment": args.environment,
            "argv": argv, "inputs": {script: score._sha256(ROOT / script), **{k: digests[k] for k in names}},
            "artifacts": list(outputs), "timeout_seconds": MAX_TIMEOUT,
        },
    }


def main() -> int:
    """Print the preflight result for one stage without touching the gateway."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--probe", type=Path, required=True, help="JSON from khai execution target probe")
    parser.add_argument("--target", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    for name in ("scenes", "checkpoint", "source", "onnx", "build", "inference"):
        parser.add_argument(f"--{name}-sha256", help=f"Reviewed digest for {name}")
    result = prepare(parser.parse_args())
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] == "review_required" else 1


if __name__ == "__main__":
    raise SystemExit(main())
