# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The old place of ``khai.harness.cv.objects``, from which the ``deft`` skill's scripts import it."""

from khai.harness.cv.objects import CONTAINERS, ObjectStore
from khai.harness.workflow.objects import REFERENCE_FIELDS, SHA256_PATTERN, chunks, is_reference

__all__ = ["CONTAINERS", "ObjectStore", "REFERENCE_FIELDS", "SHA256_PATTERN", "chunks", "is_reference"]
