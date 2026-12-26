# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolved inference generations shared by the conversation and the plan executor."""

import hashlib
import json
import os
import re
import threading
from dataclasses import replace

from khai.core.errors import ValidationError

from khai.apps.bootstrap.llm import vlm_check
from khai.apps.config.llm import SDG_KEYS, DeftModelSettings
from khai.apps.config.workspace import atomic_yaml, read_yaml


def credential_name(role, url):
    digest = hashlib.sha256(url.rstrip("/").encode()).hexdigest()
    return f"KHAI_{role}_KEY_{digest}"


def _sdg_keys(sdg, user):
    """The keys of the synthetic-data services, by URL. Services at one URL share a key."""
    keys = {}
    for endpoint, field in ((sdg.generator, "api_key"), (sdg.verifier, "verifier_api_key")):
        url = endpoint.base_url.rstrip("/")
        keys[url] = user.get(SDG_KEYS[field], "") or keys.get(url, "")
    return keys


class PlanProfiles:
    """Resolve a plan's saved public binding and keep credentials scoped to its original endpoint."""

    def __init__(self, workspace):
        self.file = workspace.path.with_name(".deft-credentials.yaml")
        self.history = read_yaml(self.file)
        self.lock = threading.Lock()
        self.current = None
        self.generations = {}
        self.workspace = None
        self.build = None
        self.listener = None

    def bind(self, llm):
        harness_key = credential_name("HARNESS", llm.base_url)
        profile = llm.deft
        if profile:
            profile = replace(profile, api_key_env_var=credential_name("DEFT", profile.base_url))
        sdg = llm.sdg
        if sdg:  # each service's key is scoped to its URL, as the DEFT profile's
            sdg = replace(
                sdg,
                generator=replace(sdg.generator, api_key_env_var=credential_name("SDG", sdg.generator.base_url)),
                verifier=replace(sdg.verifier, api_key_env_var=credential_name("SDG", sdg.verifier.base_url)),
            )
        return replace(llm, api_key_env_var=harness_key, deft=profile, sdg=sdg)

    def archive_credentials(self, llm, user):
        """Keep approved endpoint credentials available across restarts, including a manual config edit.

        A plan keeps the servers it was approved with. So the key of a DEFT endpoint or of a synthetic-data
        service stays when the user goes on to another one. When the user removes the synthetic-data services,
        all their keys are forgotten."""
        history = dict(self.history)
        if llm.deft is not None:
            url = llm.deft.base_url.rstrip("/")
            history["legacy_endpoint"] = history.get("legacy_endpoint", url)
            history["endpoints"] = {**history.get("endpoints", {}), url: user["KHAI_DEFT_API_KEY"]}
        if llm.sdg is not None:
            history["sdg_endpoints"] = {**history.get("sdg_endpoints", {}), **_sdg_keys(llm.sdg, user)}
        else:
            history.pop("sdg_endpoints", None)
        if history != self.history:
            atomic_yaml(self.file, history)
        return history

    def publish_credentials(self, llm, user, history):
        os.environ[llm.api_key_env_var] = user["KHAI_LLM_API_KEY"]
        for endpoint in self.history.get("sdg_endpoints", {}).keys() - history.get("sdg_endpoints", {}).keys():
            os.environ.pop(credential_name("SDG", endpoint), None)
        self.history = history
        names = set()
        if llm.deft:
            profiles = history["endpoints"]
            for endpoint, key in profiles.items():
                os.environ[credential_name("DEFT", endpoint)] = key
            # Pre-migration Jobs may already be in the worker journal with the old reference.
            legacy = profiles[history["legacy_endpoint"]]
            os.environ["KHAI_DEFT_API_KEY"] = legacy
            os.environ["KHAI_VLM_API_KEY"] = legacy
            names = {credential_name("DEFT", endpoint) for endpoint, key in profiles.items() if key}
            if legacy:
                names.update(("KHAI_DEFT_API_KEY", "KHAI_VLM_API_KEY"))
        # the generate Jobs' keys (/model sdg), each under its scoped reference
        for endpoint, key in history.get("sdg_endpoints", {}).items():
            os.environ[credential_name("SDG", endpoint)] = key
            if key:
                names.add(credential_name("SDG", endpoint))
        if self.listener is not None:
            self.listener.credentials = frozenset(names)

    def install(self, llm, cv, agents, build, workspace):
        with self.lock:
            self.current = (llm, cv, agents)
            self.build = build
            self.generations.clear()
            self.workspace = workspace

    def for_plan(self, plan_id):
        with self.lock:
            return self._for_plan(plan_id)

    def _for_plan(self, plan_id):
        if not plan_id or self.workspace is None:
            return self.current
        if not re.fullmatch(r"[A-Za-z0-9_-]+", plan_id):
            raise ValidationError("invalid_plan_id", "Invalid plan ID")
        try:
            record = json.loads((self.workspace / plan_id / "plan.json").read_bytes())
        except FileNotFoundError:
            return self.current
        binding = record["resolved"].get("vlm_endpoint")
        if not binding:
            return self.current  # legacy plans created before the DEFT profile existed
        llm, cv, _ = self.current
        if llm.deft and llm.deft.method_params() == binding:
            return self.current
        ident = (binding["model"], binding["base_url"], binding["api_key_env"])
        if ident not in self.generations:
            model, url, ref = ident
            endpoint = url.rstrip("/")
            endpoints = self.history.get("endpoints", {})
            if endpoint not in endpoints or (
                ref != credential_name("DEFT", endpoint) and not (
                    endpoint == self.history.get("legacy_endpoint") and ref in ("KHAI_VLM_API_KEY", "KHAI_DEFT_API_KEY")
                )
            ):
                raise ValidationError("deft_profile_unavailable", "The approved plan's DEFT endpoint credentials are unavailable")
            profile = DeftModelSettings(model=model, base_url=url, api_key_env_var=ref, api_key_set=bool(endpoints[endpoint]))
            pinned = replace(llm, deft=profile)
            sdg = llm.sdg.credentials() if llm.sdg else {}
            settings = replace(cv, vlm_endpoint=profile.method_params(), vlm_check=vlm_check(pinned),
                               credentials={**sdg, **({ref: url} if profile.api_key_set else {})})
            self.generations[ident] = (pinned, settings, self.build(pinned, settings))
        return self.generations[ident]
