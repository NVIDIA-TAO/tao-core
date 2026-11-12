# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.grounding.v1: boxes for the object(s) a phrase refers to, or "no target".

- ``evaluation.py``    the shared evaluation every model of this task is scored with
"""
from khai.op.tasks.detection.grounding.evaluation import TASK, TASK_PROFILE, PhraseGroundingTask

__all__ = ['PhraseGroundingTask', 'TASK', 'TASK_PROFILE']
