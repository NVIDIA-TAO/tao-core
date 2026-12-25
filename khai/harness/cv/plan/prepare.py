# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a gear of a CV plan needs on this site before its workflow file can be written.

KHAI gets it once for each model, after the user has approved the plan:

- the start model, as a file in KHAI's own store: from its source, such as Hugging Face, or the user's file
- the weights that the model is built from, and the person detector of the synthetic data
- which of the data sets that the user gave with "if it is there" are there; that is decided once for a plan
- the worker, when the user has named single GPUs

What it finds is kept with the plan (``Plan.prepared``). Everything that is there already is skipped, so it is
safe to ask again after a restart.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from khai.core.contracts.worker_channels import WorkerRegistration, has_gpu_devices
from khai.core.cv.config.tuning import as_config
from khai.core.cv.defaults import with_methods
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module
from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.data import location, optional, used_data
from khai.harness.cv.plan.models import GEARS, GearModel
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.planner.feasibility import (
    checkpoint_file,
    dataset_folder_issues,
    dataset_folder_readable,
)
from khai.harness.cv.registries.bindings import weight_source
from khai.harness.cv.schema import merged

CHECKPOINT_CHANGED = "checkpoint_changed"
# What is kept of it (``GEARS`` as well): what each model needs, the data sets that are not there, the worker
MODELS, SKIPPED, WORKER = "models", "skipped", "worker"
_MB = 1_000_000

Workers = Callable[[], Sequence[WorkerRegistration]]


class Release(Protocol):
    """The files of one model on this machine."""

    folder: Path
    pinned: str

    def file(self, name: str | None) -> Path:
        """The file ``name``; None: the only one that it can be."""
        ...


class ModelFiles(Protocol):
    """The site's folder of model files, and the places where they come from."""

    def ensure(self, uri: str, progress: Callable[[str, int, int | None], None]) -> Release:
        """The files of ``uri``, downloaded first when they are missing. ``progress`` hears how far it is, and
        stops the download by raising."""
        ...


class Preparation:
    """Gets what the gears of plans need. ``files``: None on a site that has no folder for model files.
    ``workers``: the workers that are connected now."""

    def __init__(
        self, context: CvContext, objects: ObjectStore, files: ModelFiles | None, workers: Workers | None
    ) -> None:
        self.context, self.objects, self.files, self.workers = context, objects, files, workers

    def run(
        self,
        work: PlannedWork,
        gears: Mapping[str, GearModel],
        before: Mapping[str, Any],
        report: Callable[[str], None],
    ) -> dict[str, Any]:
        """Get what each of the ``gears`` needs to work on its model. ``before``: what was prepared for this
        plan so far."""
        skipped = before.get(SKIPPED)
        prepared = {**before, SKIPPED: self._missing(work) if skipped is None else skipped}
        self._check_folders(work, prepared[SKIPPED])
        if work.gpu_devices and WORKER not in prepared:
            prepared[WORKER] = self._worker(work)
        models = dict(before.get(MODELS) or {})
        for key, model in {model.host.id: model for model in gears.values()}.items():
            models[key] = _Fetch(self, report).of(model, models.get(key) or {})
        prepared[MODELS] = models
        prepared[GEARS] = {
            **(before.get(GEARS) or {}),
            **{gear: model.host.id for gear, model in gears.items()},
        }
        return prepared

    # ---- the data ----------------------------------------------------------------------------------------
    def _missing(self, work: PlannedWork) -> list[str]:
        """The data sets that the user wants to use only if they are there, and that are not."""
        data = used_data(work.workflow, work.task["data"])
        return sorted(
            role
            for role, entry in data.items()
            if optional(entry) and not dataset_folder_readable(role, location(entry))
        )

    def _check_folders(self, work: PlannedWork, skipped: Sequence[str]) -> None:
        """Every other folder has to be readable now; the plan may have waited for days."""
        data = {role: entry for role, entry in work.task["data"].items() if role not in skipped}
        found = [issue["message"] for issue in dataset_folder_issues(data, work.workflow)]
        if found:
            raise ValidationError(ErrorCode.DATASET_NOT_FOUND.value, "; ".join(found), {"issues": found})

    # ---- the GPUs ----------------------------------------------------------------------------------------
    def _worker(self, work: PlannedWork) -> str:
        """The worker that has the GPUs that the user has named: an index means nothing on another one."""
        wanted, kind = work.gpu_devices, work.task.get("gpu_type")
        for worker in self.workers() if self.workers else ():
            if has_gpu_devices(worker, wanted, kind):
                return worker.worker_id
        raise ProviderError(
            "worker_not_ready",
            f"no connected worker has the GPUs {', '.join(map(str, wanted))} of the plan",
            {"gpu_devices": list(wanted), "gpu_type": kind},
        )


class _Fetch:
    """The files of one model."""

    def __init__(self, site: Preparation, report: Callable[[str], None]) -> None:
        self.context, self.objects, self.files, self.report = site.context, site.objects, site.files, report
        self.found: dict[str, dict[str, str]] = {}

    def of(self, model: GearModel, before: Mapping[str, Any]) -> dict[str, Any]:
        """What the plan needs of ``model``: its ``config`` with the folder of the weights in it, its start
        ``checkpoint``, the ``detector`` of the synthetic data, and the ``files`` that they came from."""
        config, weights = dict(model.config), None
        if self.context.stores is not None:
            weights = weight_source(model.host, config)
        if weights is not None:
            uri, key = weights
            config = merged(config, as_config({key: str(self._ensure(uri).folder)}))
        checkpoint = self._start(model.gears["model"]["checkpoint"], before.get("checkpoint"))
        detector = self._detector(model)
        return {
            "config": config,
            "checkpoint": checkpoint,
            **({} if detector is None else {"detector": detector}),
            "files": self.found,
        }

    def _start(self, wanted: Mapping[str, Any], before: Mapping[str, Any] | None) -> dict[str, Any]:
        """The start model in KHAI's own store."""
        if "source" in wanted:
            release = self._ensure(wanted["source"])
            if before is not None and self.objects.has(before["sha256"]):
                return dict(before)
            return self.objects.put_file(release.file(wanted.get("file")), ArtifactSchema.CHECKPOINT)
        held = self.objects.held(wanted["sha256"], wanted["schema"])
        if held is not None:
            return held
        file = checkpoint_file(wanted["uri"])
        try:
            stored = None if file is None else self.objects.put_file(file, wanted["schema"])
        except OSError as error:
            raise ValidationError(
                ErrorCode.INVALID_CHECKPOINT.value,
                f"the checkpoint {wanted['uri']} cannot be read any more: {error.strerror}",
                {"checkpoint": wanted["uri"]},
            ) from error
        if stored is None or stored["sha256"] != wanted["sha256"]:
            raise ConflictError(
                CHECKPOINT_CHANGED,
                f"the checkpoint {wanted['uri']} is not the file any more that the user has approved",
                {"approved": wanted["sha256"], "now": None if stored is None else stored["sha256"]},
            )
        return stored

    def _detector(self, model: GearModel) -> str | None:
        """The file that finds the people in synthetic images, when the plan makes any. A plan that names a
        file of its own keeps it."""
        if not model.generates:
            return None
        module = Module.SYNTHETIC.value
        entry = with_methods(self.context.defaults, model.methods)["methods"][module]
        detector = (entry.get(entry["default"]) or {}).get("detector")
        if not isinstance(detector, Mapping):
            return None
        return str(self._ensure(detector["source"]).file(detector.get("file")))

    def _ensure(self, uri: str) -> Release:
        if self.context.stores is None or self.files is None:
            raise ValidationError(
                ErrorCode.MODEL_SOURCE_MISSING.value,
                f"the plan needs the model files {uri}, but this site has no folder for model files, or no"
                " way to download them",
                {"uri": uri},
            )
        release = self.files.ensure(uri, self._progress)
        self.found[uri] = {"pinned": release.pinned, "folder": str(release.folder)}
        return release

    def _progress(self, uri: str, done: int, total: int | None) -> None:
        size = f"{100 * done // total} %" if total else f"{done // _MB} MB"
        self.report(f"KHAI downloads {uri}: {size}")


__all__ = ["CHECKPOINT_CHANGED", "MODELS", "ModelFiles", "Preparation", "SKIPPED", "WORKER"]
