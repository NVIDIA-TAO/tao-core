# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CvContext: the site's bindings, the task and workflow registries and the CV defaults, injected by the
composition root.

The catalog (``registries.catalog``), the planner and the runner's staging read it. It holds no Job
handle: the runner adds the dataset services where it stages data (``runner.staging``). ``defaults`` is
the CV defaults document (``khai.core.cv.defaults``) with the composition root's overrides applied; every
tunable value is read from it.
"""

from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.defaults import load as load_defaults
from khai.harness.cv.registries.bindings import BindingCatalog, HostBinding
from khai.harness.cv.registries.models import ModelRegistry
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows
from khai.harness.cv.stores import Stores


@dataclass
class CvContext:
    """What the planner, the catalog and the runner's staging read about the site.

    ``bindings``: the model bindings (``registries.bindings.BindingCatalog``: one per built-in model
    configuration, ``catalog_bindings``, when the site file is loaded; its model registry is
    ``models``). ``tasks`` and ``workflows``: the registries, by default the catalog's task profiles and
    the predefined workflows. ``defaults``: a loaded defaults document
    (``khai.core.cv.defaults.load(overrides)``); the shipped one if omitted. ``stores``: where the site
    keeps its datasets and model files (``stores.Stores``); None when the site declares none.
    """

    bindings: BindingCatalog
    tasks: TaskRegistry = field(default_factory=default_tasks)
    workflows: WorkflowRegistry = field(default_factory=default_workflows)
    defaults: dict[str, Any] = field(default_factory=load_defaults)
    stores: Stores | None = None

    @property
    def models(self) -> ModelRegistry:
        """The model registry the site's bindings are registered against."""
        return self.bindings.models

    def host(self, key: str) -> HostBinding:
        """The site binding ``key``: an exact id or a display name (``BindingCatalog.host``)."""
        return self.bindings.host(key)

    def check_fresh(self, host: HostBinding) -> None:
        """Raise ``binding_changed`` when the binding's pack files, its identity or the harness sources
        changed since it was registered (``BindingCatalog.check_fresh``).
        """
        self.bindings.check_fresh(host)
