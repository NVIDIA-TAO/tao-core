# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.referring.v1: the mask of the object(s) a sentence refers to, or "no target".

- ``codec.py``         the task's row and prediction codec overrides

A task package holds the task's codec override; the contract, the ``Task`` façade and the scorer
are built/resolved by ``khai.op.tasks`` (the profile is declared or Job-installed data).
"""

from khai.op.tasks.segmentation.referring.codec import ReferringCodec, ground_truth, identity

__all__ = ["ReferringCodec", "ground_truth", "identity"]
