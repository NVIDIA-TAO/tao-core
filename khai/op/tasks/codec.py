# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The codec layer (L2): ``TaskCodec`` — rows, predictions and their file forms for one task.

A codec turns annotation rows into identities and asset lists and predictions into their JSON
(``serialize``) and pseudo-label (``to_label``) forms. It knows the task's ``TaskContract`` and the
row helpers of ``codecs.py``; it never scores. Per-task overrides subclass it in the task package's
``codec.py`` (``detection.grounding``, ``segmentation.referring``).
"""
import json
from typing import Any

from khai.op import plugins
from khai.op.context import UnsupportedOperation
from khai.op.tasks.codecs import Record, _raster_paths, _to_json, sample_id
from khai.op.tasks.contract import Options, TaskContract


class TaskCodec:
    """Row and prediction codec for one task contract. Subclass and override per task."""

    def __init__(self, contract: TaskContract) -> None:
        self.contract = contract

    @property
    def id(self) -> str:
        """The task profile's id."""
        return self.contract.id

    def sample_id(self, row: Record) -> str:
        """KHAI's join key for one row: its ``sample_id``, else its ``image_id``; ValueError when it has neither."""
        return sample_id(row, self.id)

    def describe(self, row: Record) -> dict[str, Any]:
        """Identity of one row for unscored prediction files."""
        return {"sample_id": self.sample_id(row), "file_name": row.get("file_name")}

    def assets(self, row: Record) -> list[str]:
        """Files one row references, relative to the dataset's image root: images and ``{"path"}`` rasters."""
        found = {row["file_name"]} | ({row["right_file_name"]} if "right_file_name" in row else set())
        found.update(_raster_paths({k: v for k, v in row.items() if k not in {"file_name", "right_file_name", "embedding"}}))
        return sorted(found)

    def serialize(self, prediction: Any) -> Any:
        """A JSON form of one prediction (arrays become lists; boolean masks become RLE)."""
        return _to_json(prediction)

    def to_label(self, row: Record, prediction: Record, options: Options = None) -> dict[str, Any]:
        """A pseudo-labeled copy of ``row`` built from ``prediction`` (``options``: the labelling options)."""
        label = plugins.registries().labelers.get(self.id)
        if label is None:
            raise UnsupportedOperation(f"{self.id} does not support pseudo-labeling yet")
        return label(row, prediction, options)

    @staticmethod
    def copy(row: Record) -> dict[str, Any]:
        """A deep, JSON-only copy of ``row``."""
        return json.loads(json.dumps(row))
