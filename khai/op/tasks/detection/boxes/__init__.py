# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.boxes.v1: class-labelled axis-aligned boxes.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.detection.boxes.evaluation import TASK, TASK_PROFILE, BoxDetectionTask

__all__ = ['BoxDetectionTask', 'TASK', 'TASK_PROFILE']
