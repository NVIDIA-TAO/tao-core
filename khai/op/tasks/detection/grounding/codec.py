# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.grounding.v1's row and prediction codec: expression sample ids."""
from khai.op.tasks.codec import TaskCodec
from khai.op.tasks.codecs import Record, expression_sample_id


class GroundingCodec(TaskCodec):
    """detection.grounding.v1: ``<image_id>:<expression_id>:<sent_id>`` ids."""

    def sample_id(self, row: Record) -> str:
        """``<image_id>:<expression_id>:<sent_id>`` for an expression row, else the row's own sample id."""
        return expression_sample_id(row, self.id)
