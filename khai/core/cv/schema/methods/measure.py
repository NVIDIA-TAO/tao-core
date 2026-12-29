# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``measure`` method params: how latency and memory are measured on the deployment target (shapes only;
values: defaults.py ``methods.measure``).
"""

from khai.core.cv.schema.common import Document, Identifier, Positive
from khai.core.cv.vocab import Method


class LocalGpu(Document):
    """Timing on the operation container's GPU: untimed warm-up runs, then the average of the timed runs."""

    warmup_runs: Positive  # untimed runs first
    timed_runs: Positive  # runs averaged


class TrtLatency(Document):
    """Timing a TensorRT engine on the deploy worker's GPU: untimed warm-up runs, then timed runs (CUDA
    events) at ``batch``; ``use_samples`` feeds samples of the request's dataset instead of inputs of the
    engine's shapes and types. ``combine`` says which timed graphs the reported numbers are: ``sum``, all of
    them added (one batch through every graph), or one graph's name (e.g. ``vision``), that graph's only.
    ``cuda_graph`` launches each engine as one captured CUDA graph, without the gaps of launching its kernels one
    by one (as ``trtexec --useCudaGraph``); an engine CUDA cannot capture is launched normally.
    """

    warmup_runs: Positive  # untimed runs first
    timed_runs: Positive  # runs timed: median, p95, p99, throughput
    batch: Positive
    use_samples: bool
    combine: Identifier = "sum"  # "sum" or the name of one timed graph
    cuda_graph: bool = True  # launch the engine as a captured CUDA graph


class TrtAccuracy(Document):
    """Scoring a TensorRT engine: run it on the request's dataset, ``batch`` samples at a time, and score
    the predictions with the task's shared evaluation.
    """

    batch: Positive


PARAMS = {Method.LOCAL_GPU: LocalGpu, Method.TRT_LATENCY: TrtLatency, Method.TRT_ACCURACY: TrtAccuracy}
