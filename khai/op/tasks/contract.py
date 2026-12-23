# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task contract layer (L1): the ``TaskProfile`` as data, plus its JSON-Schema gates.

A ``TaskContract`` wraps one task's ``TaskProfile`` (khai.core data) and answers what the
profile declares: identity, scoring protocol, metric ids, the scoring options with their schema
defaults and the annotation-row validation. It reads no files and imports no registries — the
codec layer (``codec.py``/``codecs.py``) and the scorer layer (``scorer.py``/``scoring.py``) both
build on it.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.cv.schema.tasks import TaskProfile
from khai.op.loader import task_profile
from khai.op.tasks.installed import installed_profile

Options = Mapping[str, Any] | None        # scoring options; None means the profile's defaults


def task_profile_of(module: str) -> TaskProfile:
    """The khai.core profile of the task package ``module`` belongs to
    (``[... .]tasks.<category>.<name>[.*]`` or ``[... .]scoring.<category>.<name>[.*]``): ``khai.op.tasks`` for
    the contracts and codecs, the data stack's task packages for the analyzers, the model stack's
    the model stack's scoring modules for the scorers). A scorer-bundle module
    (``khai_bundle_<sha256>.<category>.<name>``) has no anchor: it takes its last two parts, and its
    profile comes from the Job-installed contracts when no package declares it."""
    parts = module.split(".")
    if "tasks" in parts or "scoring" in parts:
        anchor = parts.index("tasks") if "tasks" in parts else parts.index("scoring")
        category, name = parts[anchor + 1], parts[anchor + 2]
    else:
        category, name = parts[-2], parts[-1]
    try:
        return task_profile(category, name)
    except ValueError:
        installed = installed_profile(category, name)
        if installed is not None:
            return installed
        raise ValueError(f"No task profile {category}/{name}.yaml") from None


def _schema_defaults(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The ``default`` of every top-level property of a JSON schema that declares one."""
    return {key: value["default"] for key, value in schema.get("properties", {}).items() if "default" in value}


@dataclass(frozen=True)
class TaskContract:
    """One task's contract: its ``TaskProfile`` and the checks it declares."""

    profile: TaskProfile

    @property
    def id(self) -> str:
        """The task profile's id."""
        return self.profile.id

    @property
    def protocol(self) -> str:
        """The task profile's scoring protocol."""
        return self.profile.protocol

    @property
    def metric_ids(self) -> tuple[str, ...]:
        """The profile's metric ids, primary first."""
        return tuple(metric.id for metric in self.profile.metrics)

    @property
    def data_format(self) -> str:
        """The profile's annotation data format."""
        return self.profile.annotation.data_format

    @property
    def primary_metric(self) -> str:
        """The profile's primary metric id."""
        return self.profile.primary_metric.id

    def options(self, overrides: Options = None) -> dict[str, Any]:
        """Scoring options (e.g. class vocabulary) with defaults, validated against the profile (else ValueError)."""
        value = {**_schema_defaults(self.profile.options_schema), **(overrides or {})}
        errors = list(Draft202012Validator(self.profile.options_schema).iter_errors(value))
        if errors:
            raise ValueError(f"Invalid {self.id} options: {errors[0].message}")
        return value

    def validate_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """``row``, validated against the profile's annotation row schema (else ValueError)."""
        errors = list(Draft202012Validator(self.profile.annotation.row_schema).iter_errors(row))
        if errors:
            raise ValueError(f"Row does not follow {self.data_format}: {errors[0].message}")
        return row
