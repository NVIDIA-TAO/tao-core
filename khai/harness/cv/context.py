# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CvContext: the site's bindings, the task and workflow registries and the CV defaults, injected by the
composition root.

The catalog (``registries.catalog``), the planner and the runner's staging read it. It holds no Job
handle: the runner adds the dataset services where it stages data (``runner.staging``). ``defaults`` is
the CV defaults document (``khai.core.cv.defaults``) with the composition root's overrides applied; every
tunable value is read from it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from khai.core.cv.defaults import load as load_defaults
from khai.harness.cv.registries.bindings import BindingCatalog, HostBinding
from khai.harness.cv.registries.models import ModelRegistry
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows
from khai.harness.cv.stores import Stores

if TYPE_CHECKING:
    from khai.harness.cv.offers import Offers

# The params of a method that calls an LLM endpoint (``gap_analysis.astra_attribute``, whose VLM checks
# the failures): the model, the OpenAI-compatible base URL and the environment variable holding the API key.
# The gateway's own endpoints (``CvContext.endpoints``) are these params too, the model being their default.
ENDPOINT_PARAMS = ("model", "base_url", "api_key_env")
GAP_MODULE, ASTRA_METHOD = "gap_analysis", "astra_attribute"  # the method module whose VLM the session checks


@dataclass
class CvContext:
    """What the planner, the catalog and the runner's staging read about the site.

    ``bindings``: the model bindings (``registries.bindings.BindingCatalog``: one per built-in model
    configuration, ``catalog_bindings``, when the site file is loaded; its model registry is
    ``models``). ``tasks`` and ``workflows``: the registries, by default the declared task profiles and
    the predefined workflows. ``defaults``: a loaded defaults document
    (``khai.core.cv.defaults.load(overrides)``); the shipped one if omitted. ``stores``: where the site
    keeps its datasets and model files (``stores.Stores``); None when the site declares none.
    ``offers``: the joined view of the configured images' describe documents (``Offers``) as the
    describe store held them when the site was loaded; None when the site has no describe store — the
    registries then read the packaged catalog. ``fetch_offers``: how the service fetches the documents
    the store lacks and reads the offers again (``planning_offers``); None when it has nothing to run
    ``khai-op describe`` with. The gateway supplies the DEFT endpoint for plan inference
    (``vlm_endpoint``). Standalone callers can supply an endpoint through the older ``llm_endpoint``
    argument or use their CV defaults.
    """

    bindings: BindingCatalog
    tasks: TaskRegistry = field(default_factory=default_tasks)
    workflows: WorkflowRegistry = field(default_factory=default_workflows)
    defaults: dict[str, Any] = field(default_factory=load_defaults)
    stores: Stores | None = None
    offers: "Offers | None" = None
    fetch_offers: "Callable[[], Offers] | None" = None
    fetched_offers: "Offers | None" = field(default=None, compare=False, repr=False)
    llm_endpoint: Mapping[str, str] | None = None
    vlm_endpoint: Mapping[str, str] | None = None

    def planning_offers(self) -> "Offers | None":
        """The offers planning reads (None: no describe store): ``offers`` when every configured image
        is described, else the offers after ``fetch_offers`` fetched the missing documents — a fresh
        install plans before any worker check filled the store. Fetching is not guessing: an image
        still without a document, or a service that cannot fetch, leaves the offers' queries failing
        ``undescribed_image``, which names the image and how to fetch its document.
        """
        if self.offers is None or self.fetch_offers is None or not self.offers.undescribed:
            return self.offers
        if self.fetched_offers is None:
            self.fetched_offers = self.fetch_offers()
        return self.fetched_offers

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
        return next(
            (found for found in self.endpoints if found["base_url"].rstrip("/") == wanted), None
        )

    def _endpoint_default(self) -> Mapping[str, str] | None:
        """The endpoint methods default to: the gap analysis' VLM endpoint, else the LLM's."""
        return self.vlm_endpoint if self.vlm_endpoint is not None else self.llm_endpoint

    def vlm(self, module: str, method: Mapping[str, Any]) -> dict[str, str] | None:
        """The VLM that ``method`` (``{name, params}``, with only the params a request gives) of
        ``module`` asks, for the user to check: ``{"model", "base_url", "source"}``. The model and
        its endpoint are those the params name, else the defaults' (``source``: ``request`` when the
        params name another model; ``gateway`` when the defaults are the gateway's own endpoints,
        ``endpoints``; else ``default``). None for a method that calls no LLM endpoint (its params do
        not name one, ``ENDPOINT_PARAMS``) or whose ``verify`` is off."""
        given = dict(method.get("params") or {})
        endpoint = self.endpoint(given["base_url"]) if "base_url" in given else None
        if endpoint is not None:  # the fill ``_check_endpoints_filling_keys`` writes into the task
            given = {"model": endpoint["model"], **given, "api_key_env": endpoint["api_key_env"]}
        resolved = self._method_params(module, method["name"])
        params = {**resolved, **given}
        if not set(ENDPOINT_PARAMS) <= set(params) or params.get("verify") is False:
            return None
        if self.vlm_endpoint is not None:
            return {
                "model": self.vlm_endpoint["model"],
                "base_url": self.vlm_endpoint["base_url"],
                "source": "gateway",
            }
        if "model" in given and given["model"] != resolved.get("model"):
            source = "request"
        else:
            source = "gateway" if self.endpoints else "default"
        return {"model": params["model"], "base_url": params["base_url"], "source": source}

    def method_defaults(self) -> dict[str, Any]:
        """``defaults`` with the gateway's LLM endpoint merged under every offered method whose
        contract params name one (``ENDPOINT_PARAMS``): the layer ``endpoint_defaults`` writes at
        ``load_site`` when the methods are described then, computed at use time so a method
        described later gets the same endpoint — below the site's own ``methods`` values, below a
        request's params. ``defaults`` itself when the site has no endpoint to default to."""
        default = self._endpoint_default()
        if default is None:
            return self.defaults
        offers = self.planning_offers()
        chosen: dict[str, dict[str, Any]] = {}
        for key, entry in ((offers.methods() if offers is not None else {}) or {}).items():
            module, _, name = key.partition(".")
            params = (entry or {}).get("defaults")
            if isinstance(params, Mapping) and set(ENDPOINT_PARAMS) <= set(params):
                chosen.setdefault(module, {})[name] = dict(default)
        if not chosen:
            return self.defaults
        sections = {**self.defaults}
        section = dict(sections.get("methods") or {})
        for module, entries in chosen.items():
            own = dict(section.get(module) or {})
            for name, endpoint in entries.items():
                own[name] = {**endpoint, **(own.get(name) or {})}
            section[module] = own
        sections["methods"] = section
        return sections

    def _method_params(self, module: str, name: str) -> dict[str, Any]:
        """The params ``module.name`` runs with before a request's own: its described contract's
        defaults (``Offers.methods()``; none when the site has no offers) with the deployment's
        ``methods.<module>.<name>`` values (the site's and the gateway endpoint's, below the
        site's) on top."""
        offers = self.planning_offers()
        contract = (offers.methods() if offers is not None else {}).get(f"{module}.{name}") or {}
        return {
            **(contract.get("defaults") or {}),
            **(self.method_defaults()["methods"].get(module, {}).get(name) or {}),
        }

    def host(self, key: str) -> HostBinding:
        """The site binding ``key``: an exact id or a display name (``BindingCatalog.host``)."""
        return self.bindings.host(key)

    def check_fresh(self, host: HostBinding) -> None:
        """Raise ``binding_changed`` when the binding's pack files, its identity or the harness sources
        changed since it was registered (``BindingCatalog.check_fresh``).
        """
        self.bindings.check_fresh(host)
