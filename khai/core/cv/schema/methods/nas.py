# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nas`` method params: how a candidate student network is built, one method per search method
(``vocab.SearchMethod``). Shapes only; values: defaults.py ``methods.nas``.
None takes params yet.
"""

from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Method


class CatalogVariant(Document):
    """Load a pretrained catalog variant (the candidate comes from the NAS controller)."""


class WeightSharing(Document):
    """Derive a subnet from the teacher's weights by pruning or supernet sampling (experimental)."""


class AgenticEdit(Document):
    """Apply an Astra-proposed typed architecture edit; validity, export and latency are checked before
    training (experimental).
    """


PARAMS = {
    Method.CATALOG_VARIANT: CatalogVariant,
    Method.WEIGHT_SHARING: WeightSharing,
    Method.AGENTIC_EDIT: AgenticEdit,
}
