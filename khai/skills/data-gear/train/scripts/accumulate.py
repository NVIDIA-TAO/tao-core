# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rule of the step ``data-gear/train/accumulate``: the rows of all rounds together."""

from typing import Any

from khai.harness.cv.objects import row_count
from khai.harness.workflow.objects import bare
from khai.harness.workflow.steps.code import RuleCall

from .rows import empty_selection, joined_selection


def accumulate(call: RuleCall) -> dict[str, Any]:
    """Add the rows ``mined`` and ``generated`` in this round, and those of a step of the site (``own``), to
    those of the rounds ``before``. ``added``: how many are new. ``rows`` is empty when there is no row at
    all, so nothing trains on nothing."""
    store = call.objects
    before, pool = call.inputs["before"] or {}, bare(call.inputs["pool"])
    mined = call.inputs["mined"]
    made = [call.inputs["generated"], call.inputs.get("own")]  # a file compiled before has no ``own``
    made = [one for one in made if one is not None and one["count"]]
    selection = before.get("selection")
    if mined is not None:
        call.folder.mkdir(parents=True, exist_ok=True)
        selection = joined_selection(selection, bare(mined), store, call.folder)
    sets = [*(before.get("generated") or []), *made]
    added = (mined or {}).get("count", 0) + sum(one["count"] for one in made)
    if not sets and not (selection or {}).get("count"):
        return {"rows": None, "added": added}
    selection = selection or empty_selection(pool, store)
    used = min(1.0, selection["count"] / max(1, row_count(pool, store)))
    return {"rows": {"selection": selection, "generated": sets or None, "pool_used": used}, "added": added}


__all__ = ["accumulate"]
