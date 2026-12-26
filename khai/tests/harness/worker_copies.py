# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The small copies of the made-up model (``worker_image``): quantize, export, compile and measure.

A copy is the model with a ``precision``. ``copies`` in the model says what each precision costs and brings:

    {"copies": {"fp16": {"loses": 0.001, "latency_ms": 8, "memory_mb": 900}, "int8": {…}}}

The graphs and the engines are JSON files that hold the model. As with the real programs, an engine runs only
on the GPU that it was built on, and a request that they would refuse is refused.
"""

import json
import os
from collections.abc import Mapping
from typing import Any

from khai.core.cv.kpi import SYSTEM_TASK, guards_hold
from khai.core.cv.schema.components import CompileRequest, EngineMeasureRequest, QuantizeRequest
from khai.core.cv.schema.deploy import ENGINE_SCHEMA, parse_engine_metadata
from khai.core.cv.schema.export import EXPORT_FORMAT, EXPORT_SCHEMA, parse_export_metadata
from khai.core.cv.vocab import ArtifactSchema, Method, Module, QuantizedPrecision
from khai.core.errors import ValidationError
from khai.op.datasets import dataset_rows

GPUS = "KHAI_TEST_GPUS"  # the names of the GPUs that the container sees, as JSON
COPIES = {
    QuantizedPrecision.FP16.value: {"loses": 0.001, "latency_ms": 8.0, "memory_mb": 900.0},
    QuantizedPrecision.INT8.value: {"loses": 0.02, "latency_ms": 4.0, "memory_mb": 500.0},
}
GRAPHS, TOKENIZER = ("vision", "text"), "tokenizer/tokenizer.json"
PRODUCER = {"package": "made-up", "version": "1"}


def loss(weights: Mapping[str, Any]) -> float:
    """How much accuracy the model has lost: nothing, unless it is a copy."""
    return _facts(weights)["loses"] if "precision" in weights else 0.0


def _facts(weights: Mapping[str, Any]) -> dict[str, float]:
    precision = weights["precision"]
    return {**COPIES[precision], **weights.get("copies", {}).get(precision, {})}


class Copies:
    """The part of a worker's ``Work`` that makes small copies."""

    job: Mapping[str, Any]
    artifacts: Any
    resolved: Any
    context: Any

    def quantize(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """A copy at the precision that the method of the Job makes."""
        QuantizeRequest.check(request, "quantize request")
        method, precision = self.resolved.method(Module.QUANTIZE), request["precision"]
        if method.name != f"ptq_{precision}":
            raise ValueError(f"quantize.{method.name} does not make {precision}")
        assert request["config"]["train"]["num_gpus"] == len(_gpus()), "other GPUs"
        weights = self.artifacts.read_json(request["checkpoint"])
        if "precision" in weights:
            raise ValueError("The checkpoint is already quantized; quantize its floating-point model")
        result = {"schema_version": 1, "precision": precision, "method": method.name, "calibration": None}
        if precision != QuantizedPrecision.FP16:
            data, role = request["calibration"], request["calibration_role"]
            samples = min(
                method.params["calibration_samples"], len(dataset_rows(self.artifacts, data, role)[1])
            )
            made_with = {"samples": samples, "algorithm": method.params["algorithm"]}
            result["calibration"] = {"dataset": data["sha256"], "role": role, **made_with}
        copy = {**weights, "precision": precision}
        return {
            **result,
            "checkpoint": self.artifacts.put_json(copy, ArtifactSchema.QUANTIZED_CHECKPOINT),
            "provenance": {"source": request["checkpoint"]},
        }

    def export(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The graphs of the model, and the files that its texts are split with."""
        weights, files = self.artifacts.read_json(request["checkpoint"]), []

        def written(path: str, content: Any) -> dict[str, Any]:
            data = json.dumps(content).encode()
            stored = self.artifacts.put_json(content, ArtifactSchema.ONNX_MODEL)
            files.append(stored)
            return {"path": path, "sha256": stored["sha256"], "size_bytes": len(data)}

        graphs = [
            {
                "name": name,
                "file": written(f"{name}.onnx", {"graph": name, "weights": weights}),
                "inputs": [{"name": "input", "dtype": "float32", "shape": ["batch", 4]}],
                "outputs": [{"name": "output", "dtype": "float32", "shape": ["batch", 2]}],
            }
            for name in GRAPHS
        ]
        source, quantization = request["checkpoint"]["sha256"], None
        if "precision" in weights:
            explicit = weights["precision"] != QuantizedPrecision.FP16
            quantization = {
                "precision": weights["precision"],
                "method": f"ptq_{weights['precision']}",
                "tool": "made-up",
                "tool_version": "1",
                "explicit": explicit,
                "checkpoint": source,
            }
            if explicit:
                made_with = {"samples": 1, "algorithm": "max", "role": "mining_pool"}
                quantization["calibration"] = {"dataset": "a" * 64, **made_with}
        document = {
            "schema": EXPORT_SCHEMA,
            "model": self.job["model"],
            "format": EXPORT_FORMAT,
            "opset_version": 17,
            "batch_size": -1,
            "source": source,
            "producer": PRODUCER,
            "graphs": graphs,
            "sidecars": [written(TOKENIZER, {"words": []})],
            "quantization": quantization,
            "validation": {"onnx_checker": True},
        }
        parse_export_metadata(document)
        metadata = self.artifacts.put_json(document, ArtifactSchema.EXPORT_METADATA)
        where = "cpu" if self.job["config"]["export"]["on_cpu"] else "cuda"
        return {"schema_version": 1, "metadata": metadata, "files": files, "provenance": {"device": where}}

    def compile(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """An engine for each graph, for the GPU that this container sees."""
        parsed, method = (
            CompileRequest.parse(request, "compile request"),
            self.resolved.method(Module.COMPILE),
        )
        assert method.name == Method.TENSORRT and parsed.deployment.runtime == "trt"
        most, batch = method.params["batch"]["max"], parsed.deployment.batch
        if batch is not None and batch > most:
            raise ValidationError(
                "invalid_arguments",
                f"The deployment batch {batch} is outside the engine's batch range 1..{most}",
            )
        exported, hardware = request["exported"], _hardware()
        metadata = parse_export_metadata(self.artifacts.read_json(exported["metadata"]))
        stored = {one["sha256"]: one for one in exported["files"]}
        engines = []
        for graph in metadata.graphs:
            onnx = self.artifacts.read_json(stored[graph.file.sha256])
            engine = self.artifacts.put_json({**onnx, "engine": True}, ArtifactSchema.TRT_ENGINE)
            document = {
                "schema": ENGINE_SCHEMA,
                "model": request["model"],
                "engine": {"path": f"{graph.name}.engine", "sha256": engine["sha256"], "size_bytes": 1 << 20},
                "source": {
                    "export": exported["metadata"]["sha256"],
                    "graph": graph.name,
                    "onnx": graph.file.sha256,
                    "checkpoint": metadata.source,
                },
                "precision": onnx["weights"]["precision"],
                "hardware": hardware,
                "build": {
                    "strongly_typed": True,
                    "optimization_level": method.params["optimization_level"],
                    "hardware_compatibility": "none",
                    "workspace_mb": method.params["workspace_mb"],
                },
                "io": [
                    {"name": "input", "dtype": "float32", "shape": [1, 4], "mode": "input"},
                    {"name": "output", "dtype": "float32", "shape": [1, 2], "mode": "output"},
                ],
                "layers": {"total": 1},
                "build_seconds": 0.1,
                "producer": PRODUCER,
            }
            parse_engine_metadata(document)
            made = self.artifacts.put_json(document, ArtifactSchema.ENGINE_METADATA)
            engines.append({"graph": graph.name, "engine": engine, "metadata": made})
        checkpoint = {
            "uri": "",
            "sha256": metadata.source,
            "schema": ArtifactSchema.QUANTIZED_CHECKPOINT.value,
        }
        checkpoint["uri"] = f"file:///khai/{metadata.source}"
        return {
            "schema_version": 1,
            "engines": engines,
            "checkpoint": checkpoint,
            "precision": metadata.quantization.precision,
            "hardware": hardware,
            "timing_cache": None,
            "provenance": {"method": "compile.tensorrt"},
        }

    def measure(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """How fast these engines are here. An engine for another GPU does not run."""
        parsed, method = (
            EngineMeasureRequest.parse(request, "measure request"),
            self.resolved.method(Module.MEASURE),
        )
        assert method.name == Method.TRT_LATENCY
        here, numbers = _hardware(), {}
        for entry in request["compiled"]["engines"]:
            built = parse_engine_metadata(self.artifacts.read_json(entry["metadata"]))
            if built.hardware.gpu != here["gpu"]:
                raise ValidationError(
                    "invalid_arguments",
                    f"The engine was built for {built.hardware.gpu}, not for {here['gpu']}",
                )
            facts = _facts(self.artifacts.read_json(entry["engine"])["weights"])
            numbers[entry["graph"]] = {
                "latency_ms": facts["latency_ms"] / len(GRAPHS),
                "memory_mb": facts["memory_mb"] / len(GRAPHS),
                "engine_mb": 1.0,
            }
        total = {name: sum(one[name] for one in numbers.values()) for name in numbers[GRAPHS[0]]}
        measured = {**total, "throughput_per_s": 1000 / total["latency_ms"], "graphs": numbers}
        guards = [guard.to_json() for guard in parsed.guards]
        batch = parsed.deployment.batch or method.params["batch"]
        return {
            "schema_version": 1,
            "holds": guards_hold({SYSTEM_TASK: measured}, guards),
            "measured": measured,
            "target": {
                "device": parsed.deployment.device,
                "measured_on": here["gpu"],
                "estimated": False,
                "runs": method.params["timed_runs"],
                "batch": batch,
                "hardware": here,
            },
            "method": method.name,
            "checkpoint": request["compiled"]["checkpoint"],
        }


def _gpus() -> list[str]:
    return json.loads(os.environ[GPUS])


def _hardware() -> dict[str, Any]:
    return {
        "gpu": _gpus()[0],
        "compute_capability": "9.0",
        "memory_mb": 1000,
        "driver": "1",
        "cuda": "13",
        "tensorrt": "10.14",
        "arch": "x86_64",
        "platform": "discrete",
    }
