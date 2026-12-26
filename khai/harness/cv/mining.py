# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Data Gear's mining method: the run's ``methods.mining.default`` (``khai.core.cv.defaults`` with the
request's ``methods`` on top), resolved into every mine Job's ``options.methods.mining``.

Each runs as the bound model's own ``mine.<model>`` Job, which encodes the proxy and the pool itself:

* ``knn_embedding``: the nearest pool neighbours of the failures.
* ``hybrid_mining``: failure-neighbour retrieval plus pool-wide uncertainty exploration.
* ``deterministic_v2``: positive and contrast pool pairs for the attribute confusions of the lowest-AP
  queries (with ``gap_analysis.deterministic_v2``).

A ``hybrid_mining`` or ``deterministic_v2`` iteration's params are the run's params of that method.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.resolved import method_choice
from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.methods.mining import PARAMS
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ComponentKind, Method, Module

KNN, HYBRID = Method.KNN_EMBEDDING.value, Method.HYBRID_MINING.value
DETERMINISTIC_V2 = Method.DETERMINISTIC_V2.value
METHODS = (KNN, HYBRID, DETERMINISTIC_V2)
# configuration fields an iteration never changes, by method
PINNED = {KNN: (), HYBRID: ("chunk_size",), DETERMINISTIC_V2: ()}
# the knn_embedding params a mine configuration carries (khai.core's selection policy)
KNN_POLICY = ("top_k", "max_samples", "similarity_threshold")


def mining_method(defaults: Mapping[str, Any]) -> str:
    """The mining method every mine Job of the site runs (``methods.mining.default``)."""
    return defaults["methods"][Module.MINING.value]["default"]


def mining_configuration(defaults: Mapping[str, Any]) -> dict[str, Any]:
    """The mine configuration of the site's method: ``knn_embedding``'s ``KNN_POLICY`` values, else the
    method's complete params (``ValidationError`` when inconsistent)."""
    method = mining_method(defaults)
    if method == KNN:
        params = defaults["methods"][Module.MINING.value][KNN]
        return {key: params[key] for key in KNN_POLICY}
    return method_choice(defaults, Module.MINING, {"method": {"name": method}})["params"]


def configuration_schema(method: str) -> dict[str, Any]:
    """The mine configuration contract of ``method``: khai.core's selection policy for ``knn_embedding``,
    else the method's params model."""
    if method != KNN:
        return json_schema(PARAMS[Method(method)])
    configuration = deepcopy(kind_schemas(ComponentKind.ENHANCER)[0]["properties"]["configuration"])
    configuration["properties"].pop("embedding_space")  # the model mines in its own space
    return configuration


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
