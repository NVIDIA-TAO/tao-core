# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The groups that a user can ask synthetic images of (``shoe color=grey``), in a plan that only makes images.

A round of the DEFT loop generates only for groups that its router knows the method can make. Here the user
names them, so KHAI checks them before the user sees a proposal. The method would only list a group that it
cannot make, and the user would have waited for nothing.
"""

from collections.abc import Iterator
from pathlib import Path

from khai.core.cv.defaults import with_methods
from khai.core.cv.vocab import Module
from khai.harness.cv.context import CvContext
from khai.harness.cv.methods import known_groups
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.workflow.words import listed

NEED_VISION = ("bottom type=dress", "top outer type=cropped jacket")  # only a vision model can check these
_PLACE = "workflow/intent/generate"


def group_problems(context: CvContext, work: PlannedWork, model: GearModel) -> Iterator[str]:
    """Why the images that a request asks for cannot be made here. Nothing for any other work."""
    groups = work.image_groups
    if groups is None:
        return
    if work.extra_gears:
        names = listed(work.extra_gears)
        yield f"gears: a plan that only makes images has no model, so nothing can come after them: {names}"
    module, name, known = Module.SYNTHETIC.value, _method(work, model), known_groups(context.defaults)
    if name not in known:
        has = f"has only {name}, which cannot make them" if name else "has none"
        yield f"{_PLACE}: images need a method for synthetic data, and the model {model.host.id} {has}"
        return
    if not model.generates:
        yield f"{_PLACE}: no text-to-image model and verifier are set. The command /model sdg sets them"
        return
    params = with_methods(context.defaults, model.methods)["methods"][module][name]
    if unknown := [group for group in groups if group not in known[name]]:
        yield f"{_PLACE}: {name} cannot make {listed(unknown)}. It can make: {', '.join(known[name])}"
    if not params.get("vlm") and (unchecked := [group for group in groups if group in NEED_VISION]):
        yield (
            f"{_PLACE}: only a vision model can check images of {listed(unchecked)}, and none is set."
            " The command /model deft vlm sets it"
        )
    if params["count"] > params["milestone"]:
        yield (
            f"methods/{module}/params: count ({params['count']}, the images for each group) is above"
            f" milestone ({params['milestone']}, the images in all)"
        )
    if not Path(params["vocab_dir"]).is_dir():
        folder = params["vocab_dir"]
        yield f"data/proxy: the images need the vocabulary of the data, but there is no folder {folder}"


def _method(work: PlannedWork, model: GearModel) -> str | None:
    """The synthetic method of the request, or the model's own one."""
    module = Module.SYNTHETIC.value
    own = model.host.binding.spec.manifest.get("methods") or {}
    return ((work.gears.get("methods") or {}).get(module) or {"name": own.get(module)})["name"]


__all__ = ["NEED_VISION", "group_problems"]
