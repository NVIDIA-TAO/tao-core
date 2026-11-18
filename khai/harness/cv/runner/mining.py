# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Data Gear's mining method: the run's ``methods.mining.default`` (``khai.core.cv.defaults`` with the
request's ``methods`` on top), resolved into every mine Job's ``options.methods.mining``.

Both run as the bound model's own ``mine.<model>`` Job, which encodes the proxy and the pool itself:

* ``knn_embedding``: the nearest pool neighbours of the failures.
* ``hybrid_mining``: failure-neighbour retrieval plus pool-wide uncertainty exploration.

A hybrid iteration's params are the run's ``hybrid_mining`` params.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.resolved import method_choice
from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ComponentKind, Method, Module

KNN, HYBRID = Method.KNN_EMBEDDING.value, Method.HYBRID_MINING.value
# configuration fields an iteration never changes, by method
PINNED = {KNN: (), HYBRID: ("chunk_size",)}


def mining_method(defaults: Mapping[str, Any]) -> str:
    """The mining method every mine Job of the site runs (``methods.mining.default``)."""
    return defaults["methods"][Module.MINING.value]["default"]


def is_hybrid(defaults: Mapping[str, Any]) -> bool:
    """Whether the site mines with ``hybrid_mining``."""
    return mining_method(defaults) == HYBRID


def hybrid_params(defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Complete ``hybrid_mining`` params (see the module); ``ValidationError`` when inconsistent."""
    request = {"method": {"name": HYBRID}}
    return method_choice(defaults, Module.MINING, request)["params"]


def configuration_schema(method: str) -> dict[str, Any]:
    """The mine configuration contract of ``method``: khai.core's selection policy or its
    ``HybridMiningParams``.
    """
    if method == HYBRID:
        return json_schema(HybridMiningParams)
    configuration = deepcopy(kind_schemas(ComponentKind.ENHANCER)[0]["properties"]["configuration"])
    configuration["properties"].pop("embedding_space")  # the model mines in its own space
    return configuration


__all__ = [
    "HYBRID",
    "KNN",
    "PINNED",
    "configuration_schema",
    "hybrid_params",
    "is_hybrid",
    "mining_method",
]
