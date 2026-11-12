# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Data Gear's mining method: the site's ``methods.mining.default`` (``khai.core.cv.defaults``, with
the site's ``cv_defaults``), resolved into every mine Job's ``options.methods.mining``.

* ``knn_embedding``: the annotated-pool neighbour selector on the embeddings the data carries.
* ``hybrid_mining``: the bound model's own ``mine.<model>`` Job; no row needs an embedding.

A hybrid iteration's params are the site's ``hybrid_mining`` defaults with the workflow's
``selection_policy`` ``max_samples`` and ``top_k`` (as ``neighbors_per_query``) on top;
``exploration_fraction`` is 0 unless the binding's configuration has a prompt bank
(``mining.prompts``).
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
# selection_policy key -> hybrid_mining param it sets
FROM_POLICY = {"max_samples": "max_samples", "top_k": "neighbors_per_query"}
# configuration fields an iteration never changes, by method
PINNED = {KNN: ("embedding_space",), HYBRID: ("chunk_size",)}


def mining_method(defaults: Mapping[str, Any]) -> str:
    """The mining method every mine Job of the site runs (``methods.mining.default``)."""
    return defaults["methods"][Module.MINING.value]["default"]


def is_hybrid(defaults: Mapping[str, Any]) -> bool:
    """Whether the site mines with ``hybrid_mining``."""
    return mining_method(defaults) == HYBRID


def has_prompts(config: Mapping[str, Any]) -> bool:
    """Whether a binding's configuration holds a prompt bank (``mining.prompts``) for exploration."""
    return (config.get("mining") or {}).get("prompts") is not None


def hybrid_params(
    defaults: Mapping[str, Any], policy: Mapping[str, Any], prompts: bool
) -> dict[str, Any]:
    """Complete ``hybrid_mining`` params (see the module); ``ValidationError`` when inconsistent."""
    given = {FROM_POLICY[key]: value for key, value in policy.items() if key in FROM_POLICY}
    if not prompts:
        given["exploration_fraction"] = 0.0
    request = {"method": {"name": HYBRID, "params": given}}
    return method_choice(defaults, Module.MINING, request)["params"]


def configuration_schema(method: str) -> dict[str, Any]:
    """The mine configuration contract of ``method``: khai.core's selection policy or its
    ``HybridMiningParams``.
    """
    if method == HYBRID:
        return json_schema(HybridMiningParams)
    return deepcopy(kind_schemas(ComponentKind.ENHANCER)[0]["properties"]["configuration"])


__all__ = [
    "FROM_POLICY",
    "HYBRID",
    "KNN",
    "PINNED",
    "configuration_schema",
    "has_prompts",
    "hybrid_params",
    "is_hybrid",
    "mining_method",
]
