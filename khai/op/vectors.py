# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining helpers for embedding math and sample eligibility.

These functions normalize and compare vectors, validate identities, and screen
held-out/history exclusions without loading model frameworks.
"""

from typing import Any

import numpy as np


def unit(vector: Any) -> np.ndarray:
    """Validate and normalize a finite nonzero vector without overflow."""
    try:
        if np.iscomplexobj(vector):
            raise ValueError("Complex embeddings are unsupported")
        values = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            "Embeddings must be numeric vectors (load file-backed embeddings first)"
        ) from None
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Embeddings must be finite, nonempty, nonzero vectors")
    scale = np.max(np.abs(values))
    if scale == 0:
        raise ValueError("Embeddings must be finite, nonempty, nonzero vectors")
    scaled = values / scale
    return scaled / np.linalg.norm(scaled)
