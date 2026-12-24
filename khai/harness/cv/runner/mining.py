# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The old place of ``khai.harness.cv.mining``, from which the ``deft`` skill's scripts import it."""

from khai.harness.cv.mining import (
    DETERMINISTIC_V2,
    HYBRID,
    KNN,
    KNN_POLICY,
    METHODS,
    PINNED,
    configuration_schema,
    mining_configuration,
    mining_method,
)

__all__ = [
    "DETERMINISTIC_V2",
    "HYBRID",
    "KNN",
    "KNN_POLICY",
    "METHODS",
    "PINNED",
    "configuration_schema",
    "mining_configuration",
    "mining_method",
]
