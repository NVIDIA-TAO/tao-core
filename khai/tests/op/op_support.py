# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the pack suites.

The fake Mask Grounding DINO pack keeps the real manifest, khai-op runner and referring task (data format,
scoring, gap analysis); only the network is a CPU double. A checkpoint is JSON: ``generation`` 0 predicts a
single pixel (IoU 0 on every fixture annotation); each training run bumps the generation, and a trained
checkpoint predicts the annotation exactly (IoU 1) unless ``learns`` is false. The decision values a Job
carries come from ``khai.core.cv.resolved``, exactly as the host resolves them.
"""
from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.op.resolved import Resolved


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults: ``{options, scoring}``."""
    return resolve_job_values(load(overrides))


def resolved(overrides=None):
    """``job_values`` as the worker reads them (``khai.op.resolved.Resolved``)."""
    return Resolved.of(job_values(overrides))


def with_job_values(job, overrides=None):
    """A native PackJob with the decision values a host resolves (``job_values``) merged into its options / scoring."""
    values = job_values(overrides)
    return {**job, "options": {**values["options"], **(job.get("options") or {})},
            "scoring": {**values["scoring"], **(job.get("scoring") or {})}}
