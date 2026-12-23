# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which worker of a site runs a Job: labelled workers, the labels each image needs, data locality.

A site may name several workers (``execution.workers``: ``[{id, labels}]``, in config order) and
the labels each image needs (``execution.placement``: ``{image key: {label: value}}``; an image
without an entry runs on any worker). An image runs on the workers whose labels include every one
it needs: an image that builds and times engines runs on the target device, since a TensorRT engine
is tied to its GPU and TensorRT version.

Of several workers an image may run on, a Job goes where its inputs already are: the worker holding
the most of its input bytes (``held``: what each worker instance holds, the site's objects record),
then config order. A decision (``decide``: CPU, small) goes to the first. A site naming no workers
has its one ``worker_id`` (None: the first to register). The choice is kept in the Job's folder
(``PLACEMENT_FILE``) on submit, so status, cancel and collection reach the same worker however the
held objects change later.
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import Operation
from khai.core.errors import ValidationError

PLACEMENT_FILE = "placement.json"  # in a Job folder: the worker its Job was submitted to
LABEL = {"type": "string", "pattern": r"^[a-z][a-z0-9_.-]*$"}
LABELS = {"type": "object", "propertyNames": LABEL, "additionalProperties": {"type": "string", "minLength": 1}}
WORKERS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["id"],
        "properties": {"id": {"type": "string", "minLength": 1}, "labels": LABELS},
    },
}
PLACEMENT_SCHEMA = {"type": "object", "additionalProperties": LABELS}


@dataclass(frozen=True)
class Worker:
    """One worker a site names: its id (as it registers) and its labels."""

    id: str
    labels: Mapping[str, str] = field(default_factory=dict)

    def serves(self, needs: Mapping[str, str]) -> bool:
        """Whether this worker has every label ``needs`` names, with its value."""
        return all(self.labels.get(key) == value for key, value in needs.items())


def site_workers(section: Mapping[str, Any]) -> tuple[Worker, ...]:
    """The workers of a schema-valid ``execution`` section, in config order; ``invalid_config`` for a
    repeated id, for ``workers`` beside ``worker_id`` and for a ``placement`` naming an image the
    section does not have or labels no worker has."""
    named = section.get("workers") or ()
    if named and section.get("worker_id") is not None:
        raise ValidationError(
            "invalid_config", "execution names either workers or one worker_id, not both"
        )
    workers = tuple(Worker(entry["id"], dict(entry.get("labels") or {})) for entry in named)
    ids = [worker.id for worker in workers]
    if len(set(ids)) != len(ids):
        raise ValidationError("invalid_config", "execution.workers repeats a worker id", {"workers": ids})
    placement = section.get("placement") or {}
    unknown = sorted(set(placement) - set(section["images"]))
    if unknown:
        raise ValidationError(
            "invalid_config",
            f"execution.placement names images not in 'images': {', '.join(unknown)}",
            {"unknown_images": unknown},
        )
    if workers:
        homeless = sorted(key for key in section["images"] if not any(w.serves(placement.get(key, {})) for w in workers))
        if homeless:
            raise ValidationError(
                "invalid_config",
                f"No worker has the labels of image(s) {', '.join(homeless)} (execution.placement)",
                {"images": homeless, "placement": {key: placement[key] for key in homeless if key in placement}},
            )
    elif placement:
        raise ValidationError(
            "invalid_config", "execution.placement needs the labelled workers it places images on"
        )
    return workers


def workers_of(execution: Any, image_key: str) -> tuple[str | None, ...]:
    """The ids of the workers ``image_key`` runs on, in config order: those with its labels; the one
    ``worker_id`` (None: the first to register) on a site naming no workers."""
    if not getattr(execution, "workers", ()):
        return (getattr(execution, "worker_id", None),)
    needs = execution.placement.get(image_key) or {}
    return tuple(worker.id for worker in execution.workers if worker.serves(needs))


def all_workers(execution: Any) -> tuple[str | None, ...]:
    """Every worker of the site, in config order (the one ``worker_id`` on a site naming none)."""
    return tuple(worker.id for worker in getattr(execution, "workers", ())) or (getattr(execution, "worker_id", None),)


def images_on(execution: Any, worker_id: str | None) -> tuple[str, ...]:
    """The image keys that run on ``worker_id``, in config order."""
    return tuple(key for key in execution.images if worker_id in workers_of(execution, key))


def choose(
    execution: Any,
    request: Mapping[str, Any],
    image_key: str,
    held: Callable[[str | None], Mapping[str, int]],
    candidates: Iterable[str | None] | None = None,
) -> str | None:
    """The worker the Job ``request`` runs on in image ``image_key``: the only one with the image's
    labels; of several, the first for a ``decide`` Job, else the one ``held`` (worker -> {sha256:
    size} it holds) says holds the most bytes of the Job's ``inputs``, then config order.
    ``candidates``: the workers considered (``workers_of`` when None): the site's GPU eligibility
    narrows it (``workers.eligible``)."""
    candidates = tuple(candidates) if candidates is not None else workers_of(execution, image_key)
    if len(candidates) == 1 or request.get("operation") == Operation.DECIDE.value:
        return candidates[0]
    inputs = [entry["sha256"] for entry in request.get("inputs") or ()]
    return max(candidates, key=lambda worker: (_bytes(held(worker), inputs), -candidates.index(worker)))


def _bytes(held: Mapping[str, int], inputs: Sequence[str]) -> int:
    """The bytes of ``inputs`` that ``held`` (sha256 -> size) holds."""
    return sum(held.get(sha256, 0) for sha256 in set(inputs))


def holder(
    execution: Any,
    request: Mapping[str, Any],
    held: Callable[[str | None], Mapping[str, int]],
) -> str | None:
    """The worker holding the most bytes of the Job's ``inputs`` over all workers, in config order —
    ``evaluate_predictions`` starts from it (its predictions stay put), then picks among the images
    that worker runs (``images_on``)."""
    workers = all_workers(execution)
    inputs = [entry["sha256"] for entry in request.get("inputs") or ()]
    return max(workers, key=lambda worker: (_bytes(held(worker), inputs), -workers.index(worker)))


def kept(folder: Path) -> str | None:
    """The worker the Job of ``folder`` was submitted to; None when it was not (or before workers)."""
    path = folder / PLACEMENT_FILE
    return json.loads(path.read_text())["worker_id"] if path.is_file() else None


def keep(folder: Path, worker_id: str | None) -> None:
    """Record the worker the Job of ``folder`` is submitted to (``PLACEMENT_FILE``)."""
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / PLACEMENT_FILE, {"schema_version": 1, "worker_id": worker_id})


__all__ = [
    "PLACEMENT_FILE",
    "PLACEMENT_SCHEMA",
    "WORKERS_SCHEMA",
    "Worker",
    "all_workers",
    "choose",
    "holder",
    "images_on",
    "keep",
    "kept",
    "site_workers",
    "workers_of",
]
