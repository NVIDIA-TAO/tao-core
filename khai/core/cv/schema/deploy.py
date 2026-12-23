# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy measurements a deployment check reports (``Measurement``, ``MeasureTarget``: the parts
of ``schema.components.DeploymentCheck``).

The hardware a deploy worker builds or measures on and the engine metadata a compile writes beside
each TensorRT engine (``engine.json``, ``khai.engine.v1``) are the deploy stack's own: their classes
live in that stack's repository, which publishes their schemas from its describe document.
"""

from typing import Optional

from khai.core.cv.schema.common import (
    NonNegativeFloat,
    Object,
    OpenDocument,
    Positive,
    Text,
)


class Measurement(OpenDocument):
    """What a deployment check measured: the ``system`` metrics the KPI's guards read. ``latency_ms`` is the
    typical time of one run at the target's batch (``trt_latency``: the median; ``local_gpu``: the mean);
    ``memory_mb`` the device memory the model holds while it runs (engine, activations and I/O buffers);
    ``engine_mb`` the size of the engine files.
    """

    latency_ms: NonNegativeFloat
    latency_p95_ms: Optional[NonNegativeFloat] = None
    throughput_per_s: Optional[NonNegativeFloat] = None
    memory_mb: Optional[NonNegativeFloat] = None
    engine_mb: Optional[NonNegativeFloat] = None


class MeasureTarget(OpenDocument):
    """Where a measurement was taken: the deployment's ``device``, the device it ran on (``measured_on``),
    whether the deployment's numbers are estimated from another device, the timed runs, the batch and the
    hardware (an engine measurement).
    """

    device: Text
    measured_on: str
    estimated: bool
    runs: Positive
    batch: Optional[Positive] = None
    hardware: Optional[Object] = None  # the writer's HardwareProfile; core does not validate its fields


__all__ = [
    "MeasureTarget",
    "Measurement",
]
