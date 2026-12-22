# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the stock bp2 checkpoint on a GPU or convert a reviewed upstream FP32 ONNX on CPU.

Use only an independently approved SHA-256 for checkpoint 15-44-51. TAO unpickles
the research checkpoint. Its identity cannot be inferred from a file name.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort

# tao-pytorch/nvidia_tao_pytorch/cv/depth_net/experiment_specs/experiment_fast_foundation_stereo.yaml
SPEC_SHA256 = "ce63044bf094acfb8d27bc55628fcfaa3bcfd9aceb09c3ce49f4b5328fb12dbc"
IMAGE = (1, 3, 480, 640)
DISPARITY = (1, 1, 480, 640)
UPDATES = 8
PROVIDER = "CUDAExecutionProvider"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _first_image(path: Path) -> np.ndarray:
    stack = np.lib.format.open_memmap(path, mode="r")
    if (
        stack.shape != (14, *IMAGE[1:])
        or stack.dtype != np.float32
        or stack.offset + stack.nbytes != path.stat().st_size
        or not np.isfinite(stack).all()
    ):
        raise ValueError(f"{path.name} must contain one finite float32 [14,3,480,640] array")
    return np.ascontiguousarray(stack[:1])


def _native_export(inputs: Path, output: Path) -> dict:
    import torch
    from nvidia_tao_pytorch.config.depth_net.default_config import ExperimentConfig
    from nvidia_tao_pytorch.cv.depth_net.scripts.export import run_export
    from omegaconf import OmegaConf

    # TAO checks missing and unexpected state_dict keys with assertions.
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Native export requires CUDA and enabled Python assertions")
    spec = OmegaConf.load(inputs / "experiment.yaml")
    config = OmegaConf.merge(OmegaConf.structured(ExperimentConfig()), spec)
    config.results_dir = str(output.parent)
    config.export.checkpoint = str(inputs / "model.pth")
    config.export.onnx_file = str(output)
    config.export.input_width = IMAGE[3]  # Stock export defaults to 736.
    config.export.valid_iters = UPDATES
    config.export.dynamic_hw = False
    # Match the native DepthNet entry point without starting its Hydra CLI.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # TAO sets verbose=True, so PyTorch's native logger dumps the whole graph
    # directly to stdout. Keep this single-process job within the output limit.
    with ExitStack() as stack:
        sink = stack.enter_context(open(os.devnull, "wb"))
        for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
            stream.flush()
            saved = os.dup(fd)
            stack.callback(os.close, saved)
            stack.callback(os.dup2, saved, fd)
            stack.callback(stream.flush)
            os.dup2(sink.fileno(), fd)
        run_export(config)
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def _check_graph(model: onnx.ModelProto, weight_type: int) -> None:
    graph = model.graph
    attrs = [attr for node in graph.node for attr in node.attribute]
    tensors = [*graph.initializer, *(a.t for a in attrs if a.HasField("t"))]
    if (
        [(item.domain, item.version) for item in model.opset_import] != [("", 17)]
        or model.functions or model.training_info or graph.sparse_initializer
        or any(node.domain or node.op_type in {"QuantizeLinear", "DequantizeLinear"} for node in graph.node)
        or any(
            a.HasField("g") or a.graphs or a.tensors or a.HasField("sparse_tensor") or a.sparse_tensors
            for a in attrs
        )
        or any(onnx.external_data_helper.uses_external_data(t) or t.external_data for t in tensors)
    ):
        raise ValueError("Expected standalone opset 17 ONNX without plugins or quantization")
    for values, bindings in (
        (graph.input, {"left_image": IMAGE, "right_image": IMAGE}),
        (graph.output, {"disparity": DISPARITY}),
    ):
        if len(values) != len(bindings) or {item.name for item in values} != bindings.keys():
            raise ValueError(f"Expected ONNX bindings {list(bindings)}")
        for item in values:
            tensor = item.type.tensor_type
            if (
                tensor.elem_type != onnx.TensorProto.FLOAT
                or tuple(dim.dim_value for dim in tensor.shape.dim) != bindings[item.name]
            ):
                raise ValueError(f"{item.name} must be static float32 {bindings[item.name]}")
    onnx.checker.check_model(model, full_check=True)
    weights = {node.input[1] for node in graph.node if node.op_type in {"Conv", "ConvTranspose"}}
    if {t.data_type for t in graph.initializer if t.name in weights} != {weight_type}:
        raise ValueError("Missing or incorrectly typed convolution weights")


def _infer(path: Path, feed: dict, provider: str) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    settings = {"use_tf32": "0"} if provider == "CUDAExecutionProvider" else {}
    session = ort.InferenceSession(str(path), options, providers=[(provider, settings)])
    if provider not in session.get_providers():
        raise RuntimeError(f"ONNX Runtime did not initialize {provider}")
    session.disable_fallback()
    (disparity,) = session.run(["disparity"], feed)
    if disparity.shape != DISPARITY or disparity.dtype != np.float32 or not np.isfinite(disparity).all():
        raise ValueError(f"{path.name} did not produce finite float32 disparity {DISPARITY}")
    return disparity


def _convert(source: Path, target: Path, feed: dict, provider: str) -> dict:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    model = onnx.load(source, load_external_data=False)
    _check_graph(model, onnx.TensorProto.FLOAT)
    reference = _infer(source, feed, provider)
    # Strongly typed TensorRT builds take precision from the graph. Keep the
    # bindings float32 and restore topological order after inserting casts.
    converted = convert_float_to_float16(model, keep_io_types=True)
    OnnxModel(converted).topological_sort()
    _check_graph(converted, onnx.TensorProto.FLOAT16)
    onnx.save(converted, target)
    result = _infer(target, feed, provider)
    delta = np.abs(result.astype(np.float64) - reference)
    return {
        "provider": provider,
        "pair_index": 0,
        "mean_abs_delta_px": float(delta.mean()),
        "max_abs_delta_px": float(delta.max()),
    }


def run(
    inputs: Path, work: Path, checkpoint_sha256: str | None, *, source_sha256: str | None = None
) -> None:
    """Validate staged inputs, export and smoke-test both graphs before publishing."""
    if (work / "model.onnx").exists() or (work / "export.json").exists():
        raise FileExistsError("Use a fresh work directory")
    if (checkpoint_sha256 is None) == (source_sha256 is None):
        raise ValueError("Supply exactly one trusted source digest")
    if source_sha256 is not None:
        origin = inputs / "source.onnx"
        if not origin.stat().st_size or _sha256(origin) != source_sha256:
            raise ValueError("Upstream ONNX does not match the approved digest")
        provenance = {"source.onnx": source_sha256}
        provider = "CPUExecutionProvider"
    else:
        checkpoint = inputs / "model.pth"
        if not checkpoint.stat().st_size or _sha256(checkpoint) != checkpoint_sha256:
            raise ValueError("Checkpoint does not match the approved 15-44-51 digest")
        if _sha256(inputs / "experiment.yaml") != SPEC_SHA256:
            raise ValueError("Expected the stock FastFoundationStereo bp2 experiment.yaml")
        provenance = {"model.pth": checkpoint_sha256, "experiment.yaml": SPEC_SHA256}
        provider = PROVIDER
    feed = {f"{side}_image": _first_image(inputs / f"{side}.npy") for side in ("left", "right")}
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"ONNX Runtime with {provider} required on the export worker")
    with TemporaryDirectory(dir=work) as directory:
        if source_sha256 is None:
            source = Path(directory) / "fp32.onnx"
            runtime = _native_export(inputs, source)
        else:
            source = origin
            runtime = {}
        target = Path(directory) / "model.onnx"
        smoke = _convert(source, target, feed, provider)
        report = {
            "schema": "khai.ffs-export.v1",
            "source": "upstream-onnx" if source_sha256 is not None else "tao-checkpoint",
            "script_sha256": _sha256(Path(__file__)),
            "checkpoint_id": "15-44-51",
            "input_sha256": {
                **provenance,
                "left.npy": _sha256(inputs / "left.npy"),
                "right.npy": _sha256(inputs / "right.npy"),
            },
            "updates": UPDATES,
            "precision": "fp16",
            "opset": 17,
            "io_dtype": "float32",
            "bindings": {"left_image": IMAGE, "right_image": IMAGE, "disparity": DISPARITY},
            "fp32_onnx_sha256": _sha256(source),
            "onnx_sha256": _sha256(target),
            "runtime": {**runtime, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
            "smoke": smoke,
        }
        receipt = Path(directory) / "export.json"
        receipt.write_text(json.dumps(report, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
        target.rename(work / target.name)
        receipt.rename(work / receipt.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    origin_group = parser.add_mutually_exclusive_group(required=True)
    origin_group.add_argument("--checkpoint-sha256")
    origin_group.add_argument("--source-sha256")
    args = parser.parse_args()
    run(Path("/inputs"), Path("/work"), args.checkpoint_sha256, source_sha256=args.source_sha256)
