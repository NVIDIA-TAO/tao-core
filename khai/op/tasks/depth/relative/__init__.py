# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.relative.v1: depth up to an unknown scale and shift.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.depth.relative.evaluation import TASK, TASK_PROFILE, RelativeDepthTask

__all__ = ['RelativeDepthTask', 'TASK', 'TASK_PROFILE']
