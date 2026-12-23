# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared plumbing for DEFT components: each component belongs to one ModelPack instance."""
from collections.abc import Callable, Mapping
from typing import Any

from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import COMPONENT_VERSION
from khai.op import registry, tasks
from khai.op.context import ScoringContext, UnsupportedOperation
from khai.op.progress import current as current_progress
from khai.op.resolved import NO_VALUES, Resolved


class Component:
    """Base of every DEFT component. ``self.pack`` gives the configuration, loaded model and siblings.

    ``pack`` is a ``khai.op.ModelPack`` (or any object with its ``manifest``, ``config`` and ``model``).
    """

    def __init__(self, pack: Any) -> None:
        self.pack = pack

    @property
    def config(self) -> dict[str, Any]:
        """The pack's resolved configuration (the manifest's defaults beneath the binding's or the job's)."""
        return self.pack.config

    @property
    def model(self) -> Any:
        """The loaded model; raises until a checkpoint is loaded."""
        if self.pack.model is None:
            raise RuntimeError(f"{self.model_id}: load a checkpoint before using {type(self).__name__}")
        return self.pack.model

    @property
    def resolved(self) -> Resolved:
        """The decision values of the Job this pack runs in (``ModelPack.resolved``; set from the Job by ``flows.run``)."""
        return getattr(self.pack, "resolved", NO_VALUES)

    @property
    def progress(self) -> Any:
        """The running Job's ``runtime.progress.Progress`` (a no-op outside a Job): a loop ticks it once per step,
        which may stop the Job (``Cancelled``).
        """
        return current_progress()

    @property
    def model_id(self) -> str:
        """The pack's model id."""
        return self.pack.manifest["id"]

    @property
    def task(self) -> Any:
        """The pack's primary task (``khai.op.tasks``)."""
        return tasks.get(self.pack.manifest["tasks"][0])


class MethodComponent:
    """One pack-backed Job component of a stack: it runs the Job's method of its module. A stack's plug-in
    creates it with the component's id and its table entry (kind, module) — see ``method_components``.
    """

    def __init__(self, component: str, entry: tuple) -> None:
        kind, self.module = entry
        self.descriptor = ComponentDescriptor(id=component, version=COMPONENT_VERSION, kind=kind, description=str(kind))

    def invoke_with_context(self, request, context):
        """Run the Job's method of this component's module (``context.resolved``) on ``request``, with the Job's
        context.
        """
        choice = context.resolved.method(self.module)
        return registry.get(self.module, choice.name)(choice.params).run(request, context)


def method_components(table: Mapping[str, tuple]) -> Callable[[Mapping[str, Any]], list]:
    """A Job-component provider for one stack's pack-backed method components: ``table`` maps each component id to
    its ``(kind, module)`` entry. A Job's operation offers only the components of the module whose registered
    methods serve it (``registry.module_of``); any other operation offers all of them (the harness's component Jobs).
    """
    def provide(job: Mapping[str, Any]) -> list:
        """The table's components for the Job's operation."""
        module = registry.module_of(job["operation"])
        return [MethodComponent(component, entry) for component, entry in table.items()
                if module is None or entry[1] == module]
    return provide


__all__ = ["Component", "MethodComponent", "ScoringContext", "UnsupportedOperation", "method_components"]
