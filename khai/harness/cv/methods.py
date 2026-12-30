# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The methods that a plan's Jobs run (``{module: {name, params}}``) and the servers that they call.

A method that calls a server names it in its params (``ENDPOINT_PARAMS``: the model, the base URL and the name
of the variable that holds the key). The gateway's own servers are pinned into the plan's methods once
(``pin_vlm``, ``pin_sdg``), so all Jobs of a plan call the servers it started with.

Step cards know these servers by a name (``SERVERS``), because a card cannot know the address of a site.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from khai.core.cv.defaults import method_params, with_methods
from khai.core.cv.vocab import Method, Module
from khai.harness.cv.context import (
    ENDPOINT_PARAMS,
    IMAGE_CHECKER,
    IMAGE_GENERATOR,
    VISION_MODEL,
    VLM_GAP_METHODS,
    CvContext,
)
from khai.harness.cv.plan.data import vocab_dir
from khai.harness.workflow.services import Service

# The gap analysis methods that read the dataset's PAS vocabulary (``vocab_dir``).
VOCABULARY_METHODS = (*VLM_GAP_METHODS, Method.DETERMINISTIC_V2)
# (a method's module, the param that says where the server is; None: its params themselves say it) -> the
# server's name on a step card
SERVERS = {
    (Module.GAP_ANALYSIS.value, None): VISION_MODEL,
    (Module.SYNTHETIC.value, "generator"): IMAGE_GENERATOR,
    (Module.SYNTHETIC.value, "verifier"): IMAGE_CHECKER,
    (Module.SYNTHETIC.value, "vlm"): VISION_MODEL,
}
# The params of a method that name a server without which it cannot work
NEEDED_SERVERS = {Method.ZIMAGE_T2I_V2.value: ("generator", "verifier")}


def plan_methods(
    gears: Mapping[str, Any], binding: Any, mining_method: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The methods a plan's runs use and the teacher's configuration, from the plan's ``gears``:

    - methods (``{module: {name, params}}``): ``mining_method``, then the teacher's catalog methods
      (``binding``'s manifest), then the plan's own, each valid over khai.core's params contract and with
      only the params it gives (the run completes them over the site's CV defaults, ``with_methods``: e.g.
      the gateway's VLM for Astra);
    - the configuration (the Data Gear's ``config``), which points a gap analysis that reads the dataset's
      PAS vocabulary at it (``gap_options.vocab_dir``); a synthetic method that writes PAS rows gets the
      same folder (``vocab_dir``).
    """
    config = dict(gears["data_gear"].get("config") or {})
    own = binding.binding.spec.manifest.get("methods") or {}
    chosen = {
        Module.MINING.value: {"name": mining_method},
        **{module: {"name": name} for module, name in own.items()},
        **(gears.get("methods") or {}),
    }
    if chosen.get(Module.GAP_ANALYSIS.value, {}).get("name") in VOCABULARY_METHODS:
        vocab = {"vocab_dir": vocab_dir(gears["datasets"])}
        config = {**config, "gap_options": {**vocab, **config.get("gap_options", {})}}
    synthetic = chosen.get(Module.SYNTHETIC.value)
    if synthetic is not None and synthetic["name"] == Method.ZIMAGE_T2I_V2:
        params = {"vocab_dir": vocab_dir(gears["datasets"]), **(synthetic.get("params") or {})}
        chosen[Module.SYNTHETIC.value] = {**synthetic, "params": params}
    for module, spec in chosen.items():
        method_params(module, spec["name"], spec.get("params"))
    methods = {
        module: {"name": spec["name"], "params": dict(spec.get("params") or {})}
        for module, spec in chosen.items()
    }
    return methods, config


def method_endpoints(params: Mapping[str, Any]) -> list[tuple[str | None, Mapping[str, Any]]]:
    """Every endpoint a method's params name, as ``(param name, endpoint)``: the params themselves when
    they name a ``base_url`` or ``api_key_env`` (name None, as Astra's VLM), and each param that is an
    endpoint object (as the synthetic method's ``generator``, ``verifier`` and ``vlm``)."""
    found: list[tuple[str | None, Mapping[str, Any]]] = []
    if "base_url" in params or "api_key_env" in params:
        found.append((None, params))
    for name, value in params.items():
        if isinstance(value, Mapping) and ("base_url" in value or "api_key_env" in value):
            found.append((name, value))
    return found


def called_servers(module: str, params: Mapping[str, Any]) -> dict[str, tuple[str | None, Mapping[str, Any]]]:
    """The servers that a method of ``module`` with these ``params`` calls, by their name on a step card: the
    param that says where each one is (None: the params themselves) and what it says. A gap analysis whose
    checks are off (``verify: false``) calls none."""
    if params.get("verify") is False:
        return {}
    return {SERVERS[module, name]: (name, endpoint) for name, endpoint in method_endpoints(params)}


def known_groups(defaults: Mapping[str, Any]) -> dict[str, list[str]]:
    """The groups that each synthetic method can make, by its name; without those that can make none."""
    methods = defaults["methods"][Module.SYNTHETIC.value]
    return {name: list(methods[name]["groups"]) for name in NEEDED_SERVERS if name in methods}


def missing_servers(method: str, params: Mapping[str, Any]) -> list[str]:
    """The servers that ``method`` needs and that these ``params`` do not name: a synthetic method has none
    until the user has set them (``/model sdg``)."""
    return [
        SERVERS[Module.SYNTHETIC.value, name]
        for name in NEEDED_SERVERS.get(method, ())
        if not params.get(name)
    ]


def site_servers(context: CvContext) -> dict[str, Service]:
    """The servers of the site, KHAI's own and those that the site has added, by the name that step cards
    use."""
    sdg = context.sdg_endpoint or {}
    found = {
        VISION_MODEL: context.vlm_endpoint,
        IMAGE_GENERATOR: sdg.get("generator"),
        IMAGE_CHECKER: sdg.get("verifier"),
    }
    return {name: as_service(one) for name, one in {**context.own_servers, **found}.items() if one}


def shown_servers(context: CvContext, names: Iterable[str]) -> dict[str, dict[str, Any]]:
    """What the user sees of these servers of the site, by the name that step cards use: the model and the
    address of each. One that the site does not have is left out."""
    known = site_servers(context)
    found = {name: known[name] for name in names if name in known}
    return {name: {"model": server.model, "base_url": server.url} for name, server in found.items()}


def as_service(endpoint: Mapping[str, Any]) -> Service:
    """What a method's params say of a server."""
    return Service(str(endpoint["base_url"]).rstrip("/"), endpoint.get("model"), endpoint.get("api_key_env"))


def pin_vlm(context: CvContext, methods: dict[str, Any]) -> Mapping[str, Any]:
    """Astra's VLM endpoint (the gateway's, else the CV defaults' for the method of the gap analysis), pinned
    into ``methods`` (changed in place) when their gap analysis runs Astra (``VLM_GAP_METHODS``): the
    worker's route and its credential reference then stay the same across gateway restarts."""
    gap = with_methods(context.defaults, methods)["methods"]["gap_analysis"]
    runs_astra = gap["default"] in VLM_GAP_METHODS
    name = Method(gap["default"]) if runs_astra else Method.ASTRA_ATTRIBUTE
    astra = context.vlm_endpoint or gap[name]
    if runs_astra:
        params = methods.get("gap_analysis", {}).get("params", {})
        methods["gap_analysis"] = {
            "name": name.value,
            "params": {**params, **{key: astra[key] for key in ENDPOINT_PARAMS}},
        }
    return astra


def pin_sdg(context: CvContext, methods: dict[str, Any]) -> None:
    """The synthetic method's services pinned into ``methods`` (changed in place) when it runs
    ``zimage_t2i_v2``: the generator and verifier of the gateway's SDG profile (``/model sdg``; left
    out while it has none) and, for the follow-up checks, the DEFT profile's VLM. Endpoints already
    pinned are kept, as Astra's: a plan's Jobs call the services it started with."""
    synthetic = methods.get(Module.SYNTHETIC.value)
    if not isinstance(synthetic, Mapping) or synthetic.get("name") != Method.ZIMAGE_T2I_V2:
        return
    params = dict(synthetic.get("params") or {})
    for name, endpoint in (context.sdg_endpoint or {}).items():
        params.setdefault(name, dict(endpoint))
    if context.vlm_endpoint:
        params.setdefault("vlm", {key: context.vlm_endpoint[key] for key in ENDPOINT_PARAMS})
    methods[Module.SYNTHETIC.value] = {**synthetic, "params": params}


__all__ = [
    "IMAGE_CHECKER",
    "IMAGE_GENERATOR",
    "NEEDED_SERVERS",
    "SERVERS",
    "VISION_MODEL",
    "VOCABULARY_METHODS",
    "as_service",
    "called_servers",
    "known_groups",
    "method_endpoints",
    "missing_servers",
    "pin_sdg",
    "pin_vlm",
    "plan_methods",
    "shown_servers",
    "site_servers",
]
