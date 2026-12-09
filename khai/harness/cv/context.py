# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CvContext: the site's bindings, the task and workflow registries and the CV defaults, injected by the
composition root.

The catalog (``registries.catalog``), the planner and the runner's staging read it. It holds no Job
handle: the runner adds the dataset services where it stages data (``runner.staging``). ``defaults`` is
the CV defaults document (``khai.core.cv.defaults``) with the composition root's overrides applied; every
tunable value is read from it.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.knowledge import Registry, load_registry
from khai.core.errors import ValidationError
from khai.harness.cv.registries.bindings import BindingCatalog, HostBinding
from khai.harness.cv.registries.models import ModelRegistry
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows
from khai.harness.cv.stores import Stores

# The params of a method that calls an LLM endpoint (``gap_analysis.astra_attribute``, whose VLM checks
# the failures): the model, the OpenAI-compatible base URL and the environment variable holding the API key.
# The gateway's own endpoints (``CvContext.endpoints``) are these params too, the model being their default.
ENDPOINT_PARAMS = ("model", "base_url", "api_key_env")


@dataclass
class CvContext:
    """What the planner, the catalog and the runner's staging read about the site.

    ``bindings``: the model bindings (``registries.bindings.BindingCatalog``: one per built-in model
    configuration, ``catalog_bindings``, when the site file is loaded; its model registry is
    ``models``). ``tasks`` and ``workflows``: the registries, by default the catalog's task profiles and
    the predefined workflows. ``defaults``: a loaded defaults document
    (``khai.core.cv.defaults.load(overrides)``); the shipped one if omitted. ``stores``: where the site
    keeps its datasets and model files (``stores.Stores``); None when the site declares none.
    The gateway supplies the DEFT endpoint for plan inference. Standalone callers can supply
    an endpoint through the older ``llm_endpoint`` argument or use their CV defaults.
    """

    bindings: BindingCatalog
    tasks: TaskRegistry = field(default_factory=default_tasks)
    workflows: WorkflowRegistry = field(default_factory=default_workflows)
    defaults: dict[str, Any] = field(default_factory=load_defaults)
    stores: Stores | None = None
    llm_endpoint: Mapping[str, str] | None = None
    vlm_endpoint: Mapping[str, str] | None = None
    knowledge: Registry | None = None  # the CV knowledge registry; read from the defaults when not given

    def registry(self) -> Registry:
        """The CV knowledge facts: the shipped registry plus ``planner.knowledge.registry_dir``, read once.
        ``invalid_config`` for an invalid registry file, raised where a fact is needed (a licence check, a
        catalog row, a model card), so a broken site file does not stop the plans that need none."""
        if self.knowledge is None:
            site_dir = self.defaults["planner"]["knowledge"]["registry_dir"]
            try:
                self.knowledge = load_registry(Path(site_dir) if site_dir else None)
            except ValueError as error:
                raise ValidationError(
                    "invalid_config", f"The site's knowledge registry is invalid: {error}", {"path": site_dir}
                ) from None
        return self.knowledge

    @property
    def models(self) -> ModelRegistry:
        """The model registry the site's bindings are registered against."""
        return self.bindings.models

    @property
    def endpoints(self) -> tuple[Mapping[str, str], ...]:
        """The inference profile available to plan methods."""
        endpoint = self.vlm_endpoint or self.llm_endpoint
        return (endpoint,) if endpoint is not None else ()

    def endpoint(self, base_url: Any) -> Mapping[str, str] | None:
        """The gateway's endpoint (``endpoints``) at ``base_url``, a trailing slash aside: the first
        when both have it; None for any other."""
        wanted = str(base_url).rstrip("/")
        return next((found for found in self.endpoints if found["base_url"].rstrip("/") == wanted), None)

    def vlm(self, module: str, method: Mapping[str, Any]) -> dict[str, str] | None:
        """The VLM that ``method`` (``{name, params}``, with only the params a request gives) of
        ``module`` asks, for the user to check: ``{"model", "base_url", "source"}``. The model and its
        endpoint are those the params name, else the defaults' (``source``: ``request`` when the params
        name the model; ``gateway`` when the defaults are the gateway's own endpoints, ``endpoints``;
        else ``default``). None for a method that calls no LLM endpoint (its params do not name one,
        ``ENDPOINT_PARAMS``) or whose ``verify`` is off."""
        given = method.get("params") or {}
        params = {**self.defaults["methods"].get(module, {}).get(method["name"], {}), **given}
        if not set(ENDPOINT_PARAMS) <= set(params) or params.get("verify") is False:
            return None
        if self.vlm_endpoint is not None:
            return {
                "model": self.vlm_endpoint["model"],
                "base_url": self.vlm_endpoint["base_url"],
                "source": "gateway",
            }
        if "model" in given:
            source = "request"
        else:
            source = "gateway" if self.endpoints else "default"
        return {"model": params["model"], "base_url": params["base_url"], "source": source}

    def host(self, key: str) -> HostBinding:
        """The site binding ``key``: an exact id or a display name (``BindingCatalog.host``)."""
        return self.bindings.host(key)

    def check_fresh(self, host: HostBinding) -> None:
        """Raise ``binding_changed`` when the binding's pack files, its identity or the harness sources
        changed since it was registered (``BindingCatalog.check_fresh``).
        """
        self.bindings.check_fresh(host)
