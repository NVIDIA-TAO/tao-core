# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.panoptic.v1: every pixel gets a class and, for things, an instance (segment) identity.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.segmentation.panoptic.evaluation import TASK, TASK_PROFILE, PanopticSegmentationTask

__all__ = ['PanopticSegmentationTask', 'TASK', 'TASK_PROFILE']
