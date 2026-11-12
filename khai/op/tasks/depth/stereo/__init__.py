# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.stereo.v1: disparity in pixels from a rectified stereo pair.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.depth.stereo.evaluation import (
    D1_ERROR_PIXELS,
    D1_RELATIVE_ERROR,
    TASK,
    TASK_PROFILE,
    StereoDepthTask,
)

__all__ = ['D1_ERROR_PIXELS', 'D1_RELATIVE_ERROR', 'StereoDepthTask', 'TASK', 'TASK_PROFILE']
