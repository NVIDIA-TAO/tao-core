# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared operation machinery every Job component builds on: ``Invocation`` (a component call's arguments),
``configured_seeds`` (the recorded seed paths), ``Coverage`` (the data roles a component touches), ``SEED_SCOPE``
and ``ModelOperation`` — the base the stacks' operations (the model stack's predict/evaluate/train
and the data stack's mine) subclass for their native-run plumbing (verify roles, materialize snapshots, run the
bound ``ModelSpec``, record provenance). ``binding`` is a ``binding.PackBinding`` and ``context`` the Job's
context (``jobs.JobContext``: ``artifacts``, ``workspace``).
"""
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.container import LOG_FILE
from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json, digest
from khai.core.cv.vocab import COMPONENT_VERSION, ArtifactSchema, Device, operation_component
from khai.op import flows
from khai.op.datasets import DatasetKind, Placement, materialize_dataset
from khai.op.environment import probe
from khai.op.jobs.binding import OperationIO, PackBinding

SEED_SCOPE = "Recorded explicit native configuration; the framework does not reset global Python or GPU RNG state"


@dataclass(frozen=True)
class Invocation:
    """One accepted component request: the Job's context, the verified checkpoint and the native output directory."""

    request: Mapping[str, Any]
    context: Any
    checkpoint: Path
    output: Path

    @property
    def workspace(self) -> Path:
        """The Job's workspace directory."""
        return self.context.workspace

    @property
    def artifacts(self) -> Any:
        """The Job's artifact store."""
        return self.context.artifacts


def configured_seeds(config: Mapping[str, Any], path: tuple[str, ...] = ()) -> dict[str, Any]:
    """Every configuration value whose key names a seed, keyed by its dotted path."""
    seeds = {}
    for key, value in config.items():
        if "seed" in key.lower():
            seeds[".".join((*path, key))] = value
        elif isinstance(value, dict):
            seeds.update(configured_seeds(value, (*path, key)))
    return seeds


@dataclass(frozen=True)
class Coverage:
    """Which data one operation ran on: the dataset reference, its role and how many samples it covered."""

    dataset: Mapping[str, Any]
    role: str
    sample_count: int


@dataclass(frozen=True)
class ModelOperation:
    """One native operation of a bound pack as a Job component (id ``<operation>.<model>``); subclasses set
    ``operation`` and ``kind`` and implement ``execute``.
    """

    operation = ""
    kind = ""

    def __init__(self, binding: PackBinding) -> None:
        self.binding = binding
        self.descriptor = ComponentDescriptor(
            id=operation_component(self.operation, binding.model), version=COMPONENT_VERSION, kind=self.kind,
            task_profiles=(binding.profile,),
            description=f"{self.operation.capitalize()} using the bound {binding.model} pack.", binding_digest=binding.fingerprint)

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Check the checkpoint (an empty one raises ValueError), then run this operation (``execute``) in a fresh
        native output directory.
        """
        checkpoint = context.artifacts.path(request["checkpoint"])
        if not checkpoint.stat().st_size:
            raise ValueError("Model checkpoint is empty")
        output = context.workspace / OutputFile.NATIVE.value
        output.mkdir()
        return self.execute(Invocation(request, context, checkpoint, output))

    def execute(self, call: Invocation) -> dict[str, Any]:
        """The operation's result for one accepted request."""
        raise NotImplementedError

    def run_native(self, binding: PackBinding, io: OperationIO) -> None:
        """Record the worker environment (``environment.json``), then run the spec's native flow in this process, its
        stdout and stderr in the workspace's ``operation.log``. ``binding`` is the (possibly trial-tuned) binding the
        run records; its fingerprint stays the base binding's.
        """
        environment = {**probe({"modules": [], "device": Device.CPU.value}), "interpreter": sys.executable,
                       "binding_digest": binding.fingerprint, "configured_seeds": configured_seeds(binding.config),
                       "seed_scope": SEED_SCOPE}
        environment["environment_digest"] = digest(environment)
        atomic_json(io.workspace / OutputFile.ENVIRONMENT.value, environment)
        job = binding.spec.job(self.operation, binding, io)
        with (io.workspace / LOG_FILE).open("a") as log, redirect_stdout(log), redirect_stderr(log):
            flows.run(job)

    def provenance(self, call: Invocation, coverage: Coverage) -> dict[str, Any]:
        """The binding, checkpoint, dataset and stored environment / log of one run."""
        return {**self.run_provenance(call), "dataset": coverage.dataset, "dataset_role": coverage.role,
                "sample_count": coverage.sample_count}

    def run_provenance(self, call: Invocation) -> dict[str, Any]:
        """The binding, checkpoint and stored environment / log of one run (an operation without a dataset)."""
        artifacts = call.artifacts
        return {"binding_digest": self.binding.fingerprint, "checkpoint": call.request["checkpoint"],
                "environment": artifacts.put_file(call.workspace / OutputFile.ENVIRONMENT.value, ArtifactSchema.ENVIRONMENT),
                "log": artifacts.put_file(call.workspace / LOG_FILE, ArtifactSchema.OPERATION_LOG)}

    def _materialize(self, call: Invocation, request_key: str, role: str) -> Path:
        """Write the request's ``request_key`` snapshot into the workspace (directory named after the key)."""
        return materialize_dataset(call.artifacts, call.request[request_key],
                                   Placement(call.workspace / request_key, DatasetKind(role, self.binding.format)))
