# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example model-gear driver for a self-contained ONNX model and one representative input batch.

Stage this reviewed file as /inputs/driver.py in each CPU job. A worker image needs NumPy,
ONNX and ONNX Runtime. The numerical check covers only the supplied batch.
"""

import argparse
import hashlib
import json
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ACTIONS = ("inspect", "baseline", "compile", "verify", "benchmark", "select-best")
WARMUP, RUNS = 5, 30
RTOL, ATOL = 1e-5, 1e-6
PROVIDER = "CPUExecutionProvider"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime() -> dict:
    return {"provider": PROVIDER, "ort": ort.__version__, "architecture": platform.machine(), "threads": 1}


def _write(work: Path, name: str, **data) -> None:
    record = {"schema": f"khai.model-gear-onnx.{name}.v1", "runtime": _runtime(), **data}
    text = json.dumps(record, allow_nan=False, sort_keys=True)
    (work / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    if name == "report":
        print(text)


def _read(inputs: Path, name: str, **expected) -> dict:
    record = json.loads((inputs / f"{name}.json").read_text(encoding="utf-8"))
    checks = {"schema": f"khai.model-gear-onnx.{name}.v1", "runtime": _runtime(), **expected}
    if not isinstance(record, dict) or any(record.get(k) != v for k, v in checks.items()):
        raise ValueError(f"Mismatched {name} evidence")
    return record


def _embedded(message) -> None:
    # Check tensors inside nested graphs and attributes as well as top-level weights.
    if isinstance(message, onnx.TensorProto):
        if message.data_location == onnx.TensorProto.EXTERNAL or message.external_data:
            raise ValueError("External tensor data is unsupported")
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            # Older protobuf releases expose the repetition flag only through label.
            repeated = (
                field.is_repeated if hasattr(field, "is_repeated") else field.label == field.LABEL_REPEATED
            )
            for child in value if repeated else (value,):
                _embedded(child)


def _session(path: Path, compile_to: Path | None = None) -> ort.InferenceSession:
    serialized = path.read_bytes()
    model = onnx.load_model_from_string(serialized)
    _embedded(model)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    # Keep the original graph unchanged at runtime. Only the compile job optimizes it.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if compile_to is not None:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(compile_to)
    return ort.InferenceSession(serialized, options, providers=[PROVIDER])


def _tensor(value: np.ndarray) -> None:
    if (
        not isinstance(value, np.ndarray) or not value.size or value.dtype.kind not in "iufb"
        or not np.isfinite(value).all()
    ):
        raise ValueError("Expected a nonempty finite real tensor")


def _feed(session: ort.InferenceSession, examples: Path) -> dict:
    names = {item.name for item in session.get_inputs()}
    with np.load(examples, allow_pickle=False) as data:
        if not names or set(data.files) != names or len(data.files) != len(names):
            raise ValueError("Expected one tensor per model input name")
        feed = {name: data[name] for name in names}
    for value in feed.values():
        _tensor(value)
    return feed


def _outputs(session: ort.InferenceSession, feed: dict) -> dict:
    names = [item.name for item in session.get_outputs()]
    if not names or set(feed) != {item.name for item in session.get_inputs()}:
        raise ValueError("Missing outputs or incompatible model inputs")
    result = dict(zip(names, session.run(names, feed), strict=True))
    for value in result.values():
        _tensor(value)
    return result


def _compare(reference: dict, actual: dict) -> dict:
    if reference.keys() != actual.keys():
        raise ValueError("Output names differ")
    errors = {}
    for name, expected in reference.items():
        observed = actual[name]
        if observed.dtype != expected.dtype or observed.shape != expected.shape:
            raise ValueError("Output shape or dtype differs")
        if expected.dtype.kind == "f":
            expected, observed = expected.astype(np.float64), observed.astype(np.float64)
            if not np.allclose(observed, expected, rtol=RTOL, atol=ATOL):
                raise ValueError("Output exceeds numerical tolerance")
            errors[name] = float(np.max(np.abs(observed - expected)))
        elif not np.array_equal(observed, expected):
            raise ValueError("Integer or Boolean output differs")
        else:
            errors[name] = 0.0
    return errors


def _measure(session: ort.InferenceSession, feed: dict) -> dict:
    for _ in range(WARMUP):
        _outputs(session, feed)
    elapsed = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        outputs = session.run(None, feed)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        for value in outputs:
            _tensor(value)
    p50, p95 = np.percentile(elapsed, [50, 95])
    return {"warmup": WARMUP, "runs": RUNS, "p50_ms": float(p50), "p95_ms": float(p95)}


def _verified(inputs: Path, **expected) -> dict:
    record = _read(inputs, "verification", rtol=RTOL, atol=ATOL, **expected)
    errors = record.get("max_abs_error")
    if record.get("passed") is not True or not isinstance(errors, dict) or not errors:
        raise ValueError("A passing verification is required")
    if not all(type(n) in (float, int) and math.isfinite(n) and n >= 0 for n in errors.values()):
        raise ValueError("Invalid verification errors")
    return record


def _timing(inputs: Path, name: str, **expected) -> dict:
    record = _read(inputs, name, warmup=WARMUP, runs=RUNS, **expected)
    values = {key: record.get(key) for key in ("p50_ms", "p95_ms")}
    if not all(type(n) in (float, int) and math.isfinite(n) and n > 0 for n in values.values()):
        raise ValueError("Invalid latency")
    if values["p95_ms"] < values["p50_ms"]:
        raise ValueError("Inconsistent latency percentiles")
    return values


def _select(inputs: Path, work: Path) -> None:
    original, candidate = inputs / "model.onnx", inputs / "candidate.onnx"
    model_sha, candidate_sha = _sha(original), _sha(candidate)
    verified = _verified(inputs, model_sha256=model_sha, candidate_sha256=candidate_sha)
    samples = verified["examples_sha256"]
    baseline = _timing(inputs, "baseline", model_sha256=model_sha, examples_sha256=samples)
    timing = _timing(inputs, "timing", candidate_sha256=candidate_sha, examples_sha256=samples,
                     verification_sha256=_sha(inputs / "verification.json"))
    improved = (
        timing["p50_ms"] <= 0.95 * baseline["p50_ms"]
        and timing["p95_ms"] <= baseline["p95_ms"]
    )
    selected = candidate if improved else original
    shutil.copyfile(selected, work / "selected.onnx")
    _write(work, "report", selected=selected.name, selected_sha256=candidate_sha if improved else model_sha,
           baseline=baseline, candidate=timing, verification=verified,
           rule="Require at least 5% lower median latency and no p95 regression on this batch.")


def run(action: str, inputs: Path, work: Path) -> None:
    """Run one approved action with that job's declared files and fresh output directory."""
    original, candidate = inputs / "model.onnx", inputs / "candidate.onnx"
    examples = inputs / "examples.npz"
    if action == "select-best":
        _select(inputs, work)
    elif action == "compile":
        _read(inputs, "inspection", model_sha256=_sha(original))
        _session(original, compile_to=work / "candidate.onnx")
        _session(work / "candidate.onnx")
    elif action == "benchmark":
        identity = {"candidate_sha256": _sha(candidate), "examples_sha256": _sha(examples)}
        _verified(inputs, **identity)
        session = _session(candidate)
        _write(work, "timing", **identity, verification_sha256=_sha(inputs / "verification.json"),
               **_measure(session, _feed(session, examples)))
    elif action in ("inspect", "baseline", "verify"):
        identity = {"model_sha256": _sha(original), "examples_sha256": _sha(examples)}
        if action == "baseline":
            _read(inputs, "inspection", **identity)
        session = _session(original)
        feed = _feed(session, examples)
        if action == "inspect":
            outputs = _outputs(session, feed)
            _write(work, "inspection", **identity,
                   inputs={k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in feed.items()},
                   outputs=list(outputs))
        elif action == "baseline":
            _write(work, "baseline", **identity, **_measure(session, feed))
        else:
            errors = _compare(_outputs(session, feed), _outputs(_session(candidate), feed))
            _write(work, "verification", **identity, candidate_sha256=_sha(candidate),
                   max_abs_error=errors, rtol=RTOL, atol=ATOL, passed=True)
    else:
        raise ValueError("Unknown model-gear action")


if __name__ == "__main__":
    if Path.cwd() != Path("/work") or not Path("/inputs").is_dir():
        raise SystemExit("Run this example in an isolated target job")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=ACTIONS)
    run(parser.parse_args().action, Path("/inputs"), Path("/work"))
