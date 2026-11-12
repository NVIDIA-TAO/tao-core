# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.semantic.v1: one class id for every pixel.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.segmentation.semantic.evaluation import TASK, TASK_PROFILE, SemanticSegmentationTask

__all__ = ['SemanticSegmentationTask', 'TASK', 'TASK_PROFILE']
