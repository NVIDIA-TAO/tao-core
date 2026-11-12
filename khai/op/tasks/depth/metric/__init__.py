# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.metric.v1: per-pixel depth in meters.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.depth.metric.evaluation import (
    DELTA1_RATIO,
    TASK,
    TASK_PROFILE,
    DepthRasters,
    MetricDepthTask,
    mean_metrics,
)

__all__ = ['DELTA1_RATIO', 'DepthRasters', 'MetricDepthTask', 'TASK', 'TASK_PROFILE', 'mean_metrics']
