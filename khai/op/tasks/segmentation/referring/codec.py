# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.referring.v1's row and prediction codec: expression identities and the RLE-mask wire form."""
import json
from typing import Any

from khai.op.tasks.codec import TaskCodec
from khai.op.tasks.codecs import (
    Record,
    encode_rle,
)
from khai.op.tasks.codecs import (
    expression_identity as identity,
)
from khai.op.tasks.codecs import (
    predicts_no_target as _predicts_no_target,
)
from khai.op.tasks.codecs import (
    regions_union as ground_truth,  # noqa: F401  (the task package's historical export)
)

__all__ = ["ReferringCodec", "ground_truth", "identity"]


class ReferringCodec(TaskCodec):
    """segmentation.referring.v1: native identity triples; predictions serialize with their RLE mask."""

    def sample_id(self, row: Record) -> str:
        """The native identity triple, as the string the host joins on."""
        return json.dumps(list(identity(row)))

    def describe(self, row: Record) -> dict[str, Any]:
        """The expression's native identity and text, for unscored prediction files."""
        image, expression, sentence = identity(row)
        return {"image_id": image, "expression_id": expression, "sent_id": sentence,
                "expression": row.get("grounding", {}).get("expression")}

    def serialize(self, prediction: Record) -> dict[str, Any]:
        """The prediction's no-target decision and its mask as RLE (None without a mask); a saved prediction's
        RLE mask is kept, so a prediction read back from ``predictions.jsonl`` serializes to itself.
        """
        mask = prediction.get("mask")
        encoded = mask if mask is None or isinstance(mask, dict) else encode_rle(mask)
        return {"no_target": _predicts_no_target(prediction), "mask": encoded}
