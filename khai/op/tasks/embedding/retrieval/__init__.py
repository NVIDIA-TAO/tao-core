# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1: a vision encoder judged by how well its embeddings retrieve the same identity.

- ``evaluation.py``    the shared evaluation every model of this task is scored with
- ``training.py``      the shared fine-tuning objective (supervised contrastive) every encoder of this task trains with
"""
from khai.op.tasks.embedding.retrieval.evaluation import TASK, TASK_PROFILE, RetrievalTask

__all__ = ['RetrievalTask', 'TASK', 'TASK_PROFILE']
