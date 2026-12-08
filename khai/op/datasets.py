# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable dataset snapshots with explicit roles, in the prepared layouts the packs' tasks define.

A snapshot (``khai.dataset.v1``) binds a manifest and every referenced asset by content. A dataset format is
a task's annotation contract (``khai.op.tasks``): ``annotations.jsonl`` rows plus ``images/`` holding
every referenced file. Tasks that share a format name (metric and relative depth) share its layout.

This is the reading half: indexing, materializing and embedding rows. The dataset services (``probe``,
``profile``, ``snapshot``, the disjointness and embedding checks) are the data stack's.
"""
import shutil
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import numpy as np

from khai.core.cv.schema import canonical_role
from khai.core.cv.schema.packs import DATASET_MANIFEST_FILE, IMAGES_DIR
from khai.core.cv.vocab import ArtifactSchema
from khai.op import tasks
from khai.op.components.data import read_jsonl

Row = Mapping[str, Any]
Snapshot = tuple[dict[str, Any], dict[str, dict[str, Any]], set[str]]   # (bundle, {sample_id: row}, image groups): dataset_index


class Artifacts(Protocol):
    """The synchronous, content-addressed artifact store the runtime is given (a Job's: ``core.runtime.jobs.JobArtifacts``)."""

    def put_file(self, path: Path, schema: str) -> dict[str, Any]:
        """Store a file's bytes under their digest; its artifact reference."""

    def put_json(self, value: Any, schema: str) -> dict[str, Any]:
        """Store a JSON value; its artifact reference."""

    def read_json(self, reference: Mapping[str, Any]) -> Any:
        """The JSON value an artifact holds."""

    def path(self, reference: Mapping[str, Any]) -> Path:
        """The verified local file of a reference."""

    def verify_tree(self, value: Any) -> None:
        """Verify every reference in ``value``, and those nested in container artifacts."""


# Dataset roles (SDD design assumptions; DEFT overview):
#   proxy        the validation set: drives the loop (gaps), the KPI check, checkpoint choice and the winner
#   benchmark    the test set, sealed: only the plan-level final benchmark run reads it
#   mining_pool  raw candidates (real or synthetic) the loop mines from
#   training     a ready training set; only the ``train`` workflow uses it
class DatasetFormat:
    """One prepared layout, shared by the task profiles that declare it: its ``name`` and the ``members`` tasks whose
    annotation contract names it.
    """

    manifest = DATASET_MANIFEST_FILE

    def __init__(self, name: str, members: Iterable[Any]) -> None:
        self.name, self.tasks = name, tuple(members)
        self.task_profiles = tuple(task.id for task in self.tasks)

    def assets(self, row: Row) -> set[str]:
        """Relative paths of the files one row references (besides embeddings)."""
        return {f"{IMAGES_DIR}/{path}" for path in self.tasks[0].assets(row)}

    def identity(self, row: Row) -> tuple[str, str]:
        """``(sample_id, image)`` of an annotated row; raises unless one of the format's tasks accepts the row."""
        errors = []
        for task in self.tasks:
            try:
                task.validate_row(row)
                return task.sample_id(row), f"{IMAGES_DIR}/{row['file_name']}"
            except ValueError as error:
                errors.append(error)
        raise errors[0]


def _formats() -> dict[str, DatasetFormat]:
    """Every task's data format by name, each with the tasks that declare it."""
    members = {}
    for task in tasks.TASKS.values():
        members.setdefault(task.profile.annotation.data_format, []).append(task)
    return {name: DatasetFormat(name, group) for name, group in sorted(members.items())}


FORMATS = _formats()


def get_format(name: str) -> DatasetFormat:
    """The prepared layout named ``name``; raises ValueError for an unknown format."""
    if name not in FORMATS:
        raise ValueError(f"Unknown dataset format: {name}")
    return FORMATS[name]


def _escapes(relative: PurePosixPath) -> bool:
    """True for an empty, absolute or parent-relative path: it does not stay inside its directory."""
    return relative.is_absolute() or ".." in relative.parts or not relative.parts


def _canonical(name: str) -> PurePosixPath:
    """``name`` as a relative path; raises ValueError unless it is canonical and stays inside its directory."""
    relative = PurePosixPath(name)
    if _escapes(relative) or str(relative) != name:
        raise ValueError("Dataset asset paths must be canonical relative paths")
    return relative


def _embedding_file(row: Row) -> str | None:
    """The path of a row's file-backed embedding (``{"embedding": {"path": ...}}``), or None for inline vectors."""
    value = row.get("embedding")
    return value["path"] if isinstance(value, dict) and set(value) == {"path"} else None


@dataclass(frozen=True)
class DatasetKind:
    """What a dataset is for and how it is laid out: its role (``vocab.Role``) and its format (``None``: any)."""

    role: str
    format: str | None = None


@dataclass(frozen=True)
class Placement:
    """Where a snapshot is written for a worker process (a fresh directory), and the kind it must be."""

    destination: str | Path
    kind: DatasetKind


def materialize_dataset(artifacts: Artifacts, reference: Mapping[str, Any], placement: Placement) -> Path:
    """Write a verified snapshot into a fresh directory for a worker process; raises ValueError when its role or
    format differs from the placement's kind or an asset path escapes the bundle.
    """
    bundle, kind = artifacts.read_json(reference), placement.kind
    if reference["schema"] != ArtifactSchema.DATASET or bundle["role"] != canonical_role(kind.role) or bundle["format"] != kind.format:
        raise ValueError("Dataset role/format differs from the component contract")
    destination = Path(placement.destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, file in bundle["files"].items():
        relative = PurePosixPath(name)
        if _escapes(relative):
            raise ValueError("Dataset asset path escapes its bundle")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifacts.path(file), target)
    return destination


def dataset_rows(artifacts: Artifacts, reference: Mapping[str, Any], role: str | None = None) -> Snapshot:
    """Verify a snapshot (every object it references) and index its rows (``dataset_index``)."""
    snapshot = dataset_index(artifacts, reference, role)
    artifacts.verify_tree(reference)
    return snapshot


def dataset_index(artifacts: Artifacts, reference: Mapping[str, Any], role: str | None = None) -> Snapshot:
    """Index a snapshot's rows from its bundle and manifest: ``(bundle, {sample_key: row}, image_groups)``.

    Only the bundle and the manifest are read, so the planning checks need not stage the images. Image groups are the
    content digests the bundle records, so renamed or re-namespaced copies of one image are still detected as the same
    group; ``dataset_rows`` also verifies the bytes.
    """
    bundle = artifacts.read_json(reference)
    if reference["schema"] != ArtifactSchema.DATASET or (role and bundle["role"] != canonical_role(role)):
        raise ValueError(f"Expected a {role or 'declared-role'} dataset snapshot")
    layout = get_format(bundle["format"])
    rows = read_jsonl(artifacts.path(bundle["files"][bundle["manifest"]]))
    if not rows:
        raise ValueError("Dataset cannot be empty")
    indexed, groups = {}, set()
    for row in rows:
        key, image = layout.identity(row)
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError("Dataset requires unique sample IDs")
        if image not in bundle["files"]:
            raise ValueError("Dataset image is missing from its immutable snapshot")
        group = bundle["files"][image]["sha256"]
        if row.get("group_id") is not None and row["group_id"] != group:
            raise ValueError("Dataset group_id differs from image content identity")
        groups.add(group)
        indexed[key] = row
    return bundle, indexed, groups


class DatasetOverlap(ValueError):
    """Two role snapshots share samples or image content: the ``roles`` compared (when known), the
    counts (``samples``, ``images``) and up to five example sample ids and image paths (``examples``).
    """

    def __init__(
        self,
        message: str,
        roles: tuple[str, str] | None = None,
        samples: int = 0,
        images: int = 0,
        examples: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.roles = roles
        self.samples = samples
        self.images = images
        self.examples = examples or {"samples": [], "images": []}


def _overlap_part(count: int, noun: str, examples: list[str]) -> str:
    """``3 samples (e.g. p01_003, p01_004)``: an overlap count with example ids, when there are any."""
    part = f"{count} {noun}{'s' if count != 1 else ''}"
    return f"{part} (e.g. {', '.join(examples)})" if examples else part


def require_disjoint(
    left: Snapshot, right: Snapshot, roles: tuple[str, str] | None = None
) -> None:
    """Two role snapshots must share a format and no sample or image identity (``ValueError`` on
    different formats, ``DatasetOverlap`` naming what overlaps otherwise)."""
    if left[0]["format"] != right[0]["format"]:
        raise ValueError("Dataset formats differ")
    samples = set(left[1]) & set(right[1])
    images = left[2] & right[2]
    if not samples and not images:
        return
    layout = get_format(left[0]["format"])
    image_by_group = {
        left[0]["files"][image]["sha256"]: image
        for row in left[1].values()
        for image in (layout.identity(row)[1],)
    }
    examples = {
        "samples": sorted(samples)[:5],
        "images": sorted(path for group, path in image_by_group.items() if group in images)[:5],
    }
    parts = []
    if samples:
        parts.append(_overlap_part(len(samples), "sample", examples["samples"]))
    if images:
        parts.append(_overlap_part(len(images), "image", examples["images"]))
    who = f"Dataset roles {roles[0]} and {roles[1]}" if roles else "Datasets"
    raise DatasetOverlap(
        f"{who} overlap: {' and '.join(parts)}",
        roles=roles,
        samples=len(samples),
        images=len(images),
        examples=examples,
    )


def load_embeddings(artifacts: Artifacts, bundle: Mapping[str, Any], rows: Mapping[str, Row]) -> dict[str, dict[str, Any]]:
    """Return copies of rows with file-backed embeddings loaded as lists."""
    result = {}
    for key, row in rows.items():
        row = deepcopy(row)
        path = _embedding_file(row)
        if path is not None:
            reference = bundle["files"].get(path)
            if reference is None:
                raise ValueError("Embedding missing from dataset snapshot")
            row["embedding"] = np.load(artifacts.path(reference), allow_pickle=False).tolist()
        result[key] = row
    return result
