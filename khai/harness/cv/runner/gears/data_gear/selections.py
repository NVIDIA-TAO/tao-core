# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accumulated training selections: each DEFT iteration trains on every pool sample mined so far.

The mine step excludes what earlier iterations trained on, so each iteration's selection is new
pool rows only. The accumulate step (``ACCUMULATE_COMPONENT``, in-process on the host) joins the
previous iteration's accumulated selection and this iteration's: the sample ids and the training
manifest rows in order, earlier iterations first. The result is a khai ``Selection`` of the
same pool, so the train Job checks it like a mined one (every row an unchanged pool annotation).
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

from khai.core.cv.schema import ComponentDescriptor, kind_schemas
from khai.core.cv.schema.components import ComponentSchemas
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, ComponentKind
from khai.harness.cv.deft.rows import joined_selection
from khai.harness.cv.documents import SCHEMA_VERSION

ACCUMULATE_COMPONENT = ComponentId.ACCUMULATOR.value


def accumulate_schemas() -> ComponentSchemas:
    """The request (the previous accumulated selection or null, and this iteration's selection) and
    the result (a khai ``Selection``).
    """
    selection = kind_schemas(ComponentKind.ENHANCER)[1]
    inputs = {
        "type": "object",
        "required": ["schema_version", "previous", "selection"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "previous": {"anyOf": [deepcopy(selection), {"type": "null"}]},
            "selection": deepcopy(selection),
        },
    }
    return ComponentSchemas(inputs, selection)


class AccumulatedSelection:
    """Joins the previous accumulated selection and this iteration's mined selection."""

    descriptor = ComponentDescriptor(
        id=ACCUMULATE_COMPONENT,
        version=COMPONENT_VERSION,
        kind=ComponentKind.ENHANCER,
        description="Every pool sample mined so far: the earlier iterations' selections and this one's.",
    )
    schemas = accumulate_schemas()

    def invoke_with_context(self, request: dict[str, Any], context: Any) -> dict[str, Any]:
        """The joined selection. ``ValueError`` when the two selections name different pools or
        share a sample (the mine step excludes what was trained, so they never should).
        """
        return joined_selection(
            request["previous"], request["selection"], context.artifacts, Path(context.workspace)
        )


__all__ = ["ACCUMULATE_COMPONENT", "AccumulatedSelection", "accumulate_schemas"]
