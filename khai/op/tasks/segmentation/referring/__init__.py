# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.referring.v1: the mask of the object(s) a sentence refers to, or "no target".

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.segmentation.referring.evaluation import (
    METRIC,
    TASK,
    TASK_PROFILE,
    ReferringSegmentationTask,
    ground_truth,
    identity,
)

__all__ = ['METRIC', 'ReferringSegmentationTask', 'TASK', 'TASK_PROFILE', 'ground_truth', 'identity']
