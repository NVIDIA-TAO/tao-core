# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.grounding.v1: boxes for the object(s) a phrase refers to, or "no target".

- ``codec.py``         the task's row and prediction codec overrides

A task package holds the task's codec override; the contract, the ``Task`` façade and the scorer
are built/resolved by ``khai.op.tasks`` (the profile is declared or Job-installed data).
"""

from khai.op.tasks.detection.grounding.codec import GroundingCodec

__all__ = ["GroundingCodec"]
