# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV plug-in's file store: the engine's (``khai.harness.workflow.objects``), which also follows the
references inside CV's container files (data sets, results, requests, deliveries and the lists of what engines
gave out).

The shared data is the Storage Controller's (``ArtifactStore``); this store holds the copies that steps read
their earlier results from, the objects staged for a Job's inputs and the outputs collected back.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ArtifactSchema
from khai.harness.workflow import objects

CONTAINERS = frozenset(
    {
        ArtifactSchema.DATASET,
        ArtifactSchema.RESULT,
        ArtifactSchema.REQUEST,
        ArtifactSchema.DELIVERY,
        ArtifactSchema.ENGINE_OUTPUTS,
    }
)


class ObjectStore(objects.ObjectStore):
    """The engine's file store with the CV container schemas (``CONTAINERS``)."""

    CONTAINERS = CONTAINERS


def row_count(dataset: Mapping[str, Any], store: ObjectStore) -> int:
    """How many rows a frozen data set has."""
    bundle = store.read_json(dataset)
    with store.path(bundle["files"][bundle["manifest"]]).open() as rows:
        return sum(1 for row in rows if row.strip())


__all__ = ["CONTAINERS", "ObjectStore", "row_count"]
