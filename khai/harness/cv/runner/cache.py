# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV plug-in's file store: the engine's (``khai.harness.workflow.objects``), which also follows the
references inside CV's container files (data sets, results, requests and deliveries).

The shared data is the Storage Controller's (``ArtifactStore``); this store holds the copies that steps read
their earlier results from, the objects staged for a Job's inputs and the outputs collected back.
"""

from khai.core.cv.vocab import ArtifactSchema
from khai.harness.workflow import objects
from khai.harness.workflow.objects import REFERENCE_FIELDS, SHA256_PATTERN, chunks, is_reference

CONTAINERS = frozenset(
    {ArtifactSchema.DATASET, ArtifactSchema.RESULT, ArtifactSchema.REQUEST, ArtifactSchema.DELIVERY}
)


class ObjectStore(objects.ObjectStore):
    """The engine's file store with the CV container schemas (``CONTAINERS``)."""

    CONTAINERS = CONTAINERS


__all__ = ["CONTAINERS", "ObjectStore", "REFERENCE_FIELDS", "SHA256_PATTERN", "chunks", "is_reference"]
