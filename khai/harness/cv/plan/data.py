# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data of a plan: where it is, and which of it the plan reads."""

from collections.abc import Collection, Mapping
from pathlib import PurePosixPath
from typing import Any

from khai.core.cv.vocab import PoolSource, Role
from khai.harness.cv.registries.workflows import Workflow

VOCABULARY = "vocab"  # the folder with a data set's PAS vocabulary, beside the folders of its roles
FILE_URI = "file://"


def location(dataset: Any) -> str:
    """A request dataset's location: a bare URI, ``{uri}``, or a mining pool's real source."""
    if isinstance(dataset, str):
        return dataset
    if "uri" in dataset:
        return dataset["uri"]
    return location(dataset.get(PoolSource.REAL.value) or next(iter(dataset.values())))


def vocab_dir(datasets: Mapping[str, Any]) -> str:
    """The PAS vocabulary a dataset carries: ``vocab/`` beside its proxy role's folder."""
    proxy = PurePosixPath(folder(datasets[Role.PROXY.value]))
    return str(proxy.parent / VOCABULARY)


def folder(dataset: Any) -> str:
    """The path of a dataset's folder on the gateway's machine."""
    return location(dataset).removeprefix(FILE_URI)


def sealed(dataset: Any) -> bool:
    """Whether the request says that nothing may learn from this data."""
    return isinstance(dataset, Mapping) and bool(dataset.get("sealed"))


def held_out(role: str, dataset: Any) -> bool:
    """A sealed role (the benchmark): no step of the Data Gear reads it, and nothing that looks like it is
    mined."""
    return role == Role.BENCHMARK.value or sealed(dataset)


def staged_role(workflow: Workflow, role: str, dataset: Any) -> bool:
    """Whether a plan with this workflow uses the data of ``role``: the workflow reads or accepts it, or it is
    held out, so that no other data may share samples with it. Data that the workflow never reads is neither
    frozen nor compared with the rest."""
    return role in {*workflow.dataset_roles, *workflow.optional_roles} or held_out(role, dataset)


def used_data(workflow: Workflow, data: Mapping[str, Any], also: Collection[str] = ()) -> dict[str, Any]:
    """The part of a request's data that a plan with this workflow uses. ``also``: the roles that a gear after
    the workflow reads."""
    return {role: entry for role, entry in data.items() if role in also or staged_role(workflow, role, entry)}


def optional(entry: Any) -> bool:
    """Whether the request takes this data only when its folder is there."""
    return isinstance(entry, Mapping) and bool(entry.get("if_present"))


__all__ = [
    "folder",
    "held_out",
    "location",
    "optional",
    "sealed",
    "staged_role",
    "used_data",
    "vocab_dir",
]
