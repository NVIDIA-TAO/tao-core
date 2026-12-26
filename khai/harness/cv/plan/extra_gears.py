# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a plan may do after its Data Gear: the block ``gears`` of a request, completed and checked.

A request names each gear that it wants, and may leave out every setting of it. KHAI fills in what is missing
from the defaults of the site, checks that this plan can have the gear at all, and shows the user everything
that the gear may do. The plan then runs it with exactly these values, whatever the site's defaults are by
then.

This module has the search for better training settings (HPO). ``copies`` has the Model Gear.
"""

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.vocab import HpoMethod
from khai.harness.cv.context import CvContext
from khai.harness.cv.hpo.sampler import grid_size
from khai.harness.cv.hpo.space import is_epochs, search_space, searchable, searched_epochs
from khai.harness.cv.plan.copies import SmallCopies
from khai.harness.cv.plan.spec import EXTRA_GEARS, HPO_GEAR, MODEL_GEAR, PlannedWork
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.workflows import Workflow
from khai.harness.cv.schema import by_path

SPACE = "space"
_FILLED_IN = ("trials", "method", "seed", "default_first")  # of a search; the rest may stay empty
_SPACE_LIMITS = ("grid_points", "sample_attempts")  # what the site says about every search space


class ExtraGears:
    """The gears after the Data Gear, for the requests and the plans of a site. ``workers``: the workers that
    are connected now."""

    def __init__(
        self, context: CvContext, workers: Callable[[], Sequence[WorkerRegistration]] | None = None
    ) -> None:
        self.context, self.copies = context, SmallCopies(context, workers)

    # ---- a request -----------------------------------------------------------------------------------------
    def complete(
        self,
        task: dict[str, Any],
        workflow: Workflow,
        host: HostBinding,
        gpus: int | None,
        as_shown: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Fill in what the request leaves out, and check it (``khai.harness.cv.task.ExtrasCheck``).
        ``as_shown``: the user has approved the request as it is, so KHAI adds no gear by itself."""
        work = PlannedWork(task, {}, {"budget": {"gpu_count": gpus}}, 1, workflow)
        filled, found = self._complete_search(task, work, host, gpus)
        more, wrong = self.copies.complete(task, work, host, as_shown)
        return filled + more, found + wrong

    def _complete_search(
        self, task: dict[str, Any], work: PlannedWork, host: HostBinding, gpus: int | None
    ) -> tuple[list[str], list[str]]:
        search = (task.get(EXTRA_GEARS) or {}).get(HPO_GEAR)
        if search is None:
            return [], []
        place, defaults = f"{EXTRA_GEARS}.{HPO_GEAR}", self._defaults(HPO_GEAR)
        missing = {name: defaults[name] for name in _FILLED_IN if name not in search}
        search.update(missing)
        filled = [f"{place}.{name} = {value} (planner.{place})" for name, value in missing.items()]
        return filled, [f"{EXTRA_GEARS}/{HPO_GEAR}{text}" for text in self._search_problems(work, host, gpus)]

    def _search_problems(self, work: PlannedWork, host: HostBinding, gpus: int | None) -> Iterator[str]:
        """Why the plan cannot search for better training settings, or not in this way."""
        if not work.trains:
            yield ": only a plan that trains a model can search for better training settings"
            return
        if not work.scores_model:
            yield ": a search keeps the model with the best score, but this request wants no score of a model"
            return
        search = work.task[EXTRA_GEARS][HPO_GEAR]
        epochs, each = search.get("epochs"), search.get("gpus_per_trial")
        if epochs is not None and not host.binding.spec.manifest.get("supports_epochs"):
            yield f"/epochs: {host.id} does not take a number of epochs"
        if gpus is not None and each is not None and each > gpus:
            yield f"/gpus_per_trial: is {each}, but a step of this plan gets {gpus} (gpu_count)"
        try:
            space = self._space(work, host, _own_settings(work))
        except ValueError as error:
            yield f"/{SPACE}: {error}"
            return
        searched = searched_epochs(space)
        if epochs is not None and searched is not None:
            yield f"/epochs: the search tries out {searched} itself. Leave one of the two out"

    # ---- the limits that the user sees ---------------------------------------------------------------------
    def shown(self, work: PlannedWork, host: HostBinding) -> dict[str, dict[str, Any]]:
        """Everything that the gears of a checked request may do (``PlannedWork.extra_gears``). ``host``: the
        model that the plan starts with. ``epochs`` of a search: of each trial; None: as many as the model
        says itself, or as the search tries out."""
        found = {HPO_GEAR: self._search_shown(work, host), MODEL_GEAR: self.copies.shown(work)}
        return {gear: settings for gear, settings in found.items() if settings is not None}

    def _search_shown(self, work: PlannedWork, host: HostBinding) -> dict[str, Any] | None:
        search = (work.task.get(EXTRA_GEARS) or {}).get(HPO_GEAR)
        if search is None:
            return None
        space = self._space(work, host, _own_settings(work))
        epochs = search.get("epochs") or (None if searched_epochs(space) else work.epochs)
        return {
            **{name: search[name] for name in _FILLED_IN},
            "epochs": epochs,
            "gpus_per_trial": search.get("gpus_per_trial") or work.gpus,
            SPACE: space,
        }

    # ---- an approved plan ----------------------------------------------------------------------------------
    def space(self, work: PlannedWork, host: HostBinding) -> dict[str, Any] | None:
        """The settings that the plan's search tries out on a model. For the model that the plan started with
        they are the ones that the user has seen. A later model has settings of its own; None when the request
        names one that it does not have."""
        if host.id == work.gears["model"]["model_id"]:
            return dict(work.extra_gears[HPO_GEAR][SPACE])
        try:
            return self._space(work, host, ())  # the request's own settings are for its first model alone
        except ValueError:
            return None

    # ---- helpers -------------------------------------------------------------------------------------------
    def _defaults(self, gear: str) -> Mapping[str, Any]:
        return self.context.defaults["planner"]["gears"][gear]

    def _space(self, work: PlannedWork, host: HostBinding, fixed: Collection[str]) -> dict[str, Any]:
        """``fixed``: the settings that the user has given a value. ``ValueError`` when nothing can be
        searched on this model as the request wants it."""
        search = work.task[EXTRA_GEARS][HPO_GEAR]
        schema = host.binding.spec.manifest.get("config_schema") or {}
        if search.get("epochs"):
            fixed = [*fixed, *filter(is_epochs, searchable(schema))]
        limits = {name: self._defaults(HPO_GEAR)[name] for name in _SPACE_LIMITS}
        return {**limits, **search_space(schema, search.get(SPACE), fixed)}


def _own_settings(work: PlannedWork) -> list[str]:
    """The settings of the model that the user has given a value, by dotted name."""
    config = work.task["model"].get("config")
    return [name for name, _ in by_path(config)] if config else []


def grid_warnings(gears: Mapping[str, Mapping[str, Any]]) -> Iterator[dict[str, Any]]:
    """What the user should know about a grid that has more points than there are trials. ``gears``: see
    ``ExtraGears.shown``."""
    search = gears.get(HPO_GEAR)
    if search is None or search["method"] != HpoMethod.GRID.value:
        return
    points = grid_size(search[SPACE], search[SPACE]["grid_points"])
    tried = search["trials"] - search["default_first"]
    if points > tried:
        yield {
            "code": "grid_not_complete",
            "message": f"The grid of the search has {points:,} combinations, but its {search['trials']}"
            f" trials can try only the first {tried}. More trials, fewer settings, or a random search would"
            " cover it better.",
            "details": {"combinations": points, "tried": tried},
        }


__all__ = ["ExtraGears", "SPACE", "grid_warnings"]
