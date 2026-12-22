# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-side example for extracting or comparing plugin-free ONNX graphs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def _load(path: Path) -> ort.InferenceSession:
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def compare(args: argparse.Namespace) -> dict:
    """Compare all named outputs on the same supplied inputs. Reject missing or non-finite data."""
    if any(not math.isfinite(t) or t < 0 for t in (args.rtol, args.atol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    reference, candidate = _load(args.reference), _load(args.candidate)
    with np.load(args.samples, allow_pickle=False) as data:
        feed = {name: data[name] for name in data.files}
    outputs = [output.name for output in reference.get_outputs()]
    for graph in (reference, candidate):
        if {value.name for value in graph.get_inputs()} != set(feed):
            raise ValueError("Input names differ")
        if {value.name for value in graph.get_outputs()} != set(outputs):
            raise ValueError("Output names differ")
    baseline = reference.run(outputs, feed)
    actual = candidate.run(outputs, feed)
    metrics = {}
    for name, expected, observed in zip(outputs, baseline, actual, strict=True):
        if expected.shape != observed.shape or expected.dtype != observed.dtype or not expected.size:
            raise ValueError(f"{name} has incompatible shape or dtype, or is empty")
        if (
            expected.dtype.kind not in "iufb"
            or not np.isfinite(expected).all()
            or not np.isfinite(observed).all()
        ):
            raise ValueError(f"{name} needs finite real tensor data")
        if args.bitwise:
            if expected.tobytes() != observed.tobytes():
                raise ValueError(f"{name} differs at the byte level")
        elif expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed.astype("float64"),
                expected.astype("float64"),
                rtol=args.rtol,
                atol=args.atol,
                equal_nan=False,
            )
        else:
            np.testing.assert_array_equal(observed, expected)
        diff = np.abs(observed.astype("float64") - expected.astype("float64"))
        metrics[name] = {"max_abs_error": float(diff.max()), "elements": int(expected.size)}
    return {"matched": True, "outputs": metrics}


def main() -> None:
    """Run inside an approved worker job with inputs staged under /inputs."""
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="operation", required=True)
    check = actions.add_parser("compare")
    for key in ("reference", "candidate", "samples"):
        check.add_argument(key, type=Path)
    check.add_argument("--atol", type=float, default=0.0)
    check.add_argument("--rtol", type=float, default=0.0)
    check.add_argument("--bitwise", action="store_true")
    extract = actions.add_parser("extract")
    extract.add_argument("model", type=Path)
    extract.add_argument("block", type=Path)
    extract.add_argument("--inputs", nargs="+", required=True)
    extract.add_argument("--outputs", nargs="+", required=True)
    args = parser.parse_args()
    if args.operation == "compare":
        result = compare(args)
    else:
        onnx.utils.extract_model(str(args.model), str(args.block), args.inputs, args.outputs)
        onnx.checker.check_model(str(args.block))
        result = {"block": str(args.block), "inputs": args.inputs, "outputs": args.outputs}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
