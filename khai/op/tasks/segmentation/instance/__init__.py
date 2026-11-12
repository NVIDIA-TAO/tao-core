# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.instance.v1: one class-labelled mask per object.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.segmentation.instance.evaluation import TASK, TASK_PROFILE, InstanceSegmentationTask

__all__ = ['InstanceSegmentationTask', 'TASK', 'TASK_PROFILE']
