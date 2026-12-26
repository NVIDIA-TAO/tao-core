# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated, serialized changes to the gateway's persistent and live configuration."""

import asyncio
import os
from dataclasses import replace

from khai.core.errors import ValidationError
from khai.integrations.llm.config_probe import check_setting

from khai.apps.bootstrap.llm import resolve_llm_settings
from khai.apps.bootstrap.profiles import PlanProfiles
from khai.apps.config.app import AppConfig
from khai.apps.config.llm import LLM_EFFORTS, SDG_KEYS, LLMSettings, SdgSettings
from khai.apps.config.workspace import PROFILES, RESTART, SYSTEM_DEFAULTS, TOKENS, atomic_text

# The launchers read these from config.yaml too, so they are saved as plain decimal numbers.
WHOLE_NUMBERS = frozenset({
    "KHAI_LLM_MAX_CONTEXT_TOKENS", "KHAI_LLM_MAX_OUTPUT_TOKENS", "KHAI_GATEWAY_PORT",
    "KHAI_WORKER_LISTENER_PORT", "KHAI_TELEMETRY_QUEUE_CAPACITY",
})


def _canonical(name, value):
    """One spelling per value, so the launchers can parse what the gateway accepted and an unchanged
    value never reads as a pending restart."""
    text = str(value).lower() if type(value) is bool else str(value).strip()
    if name in WHOLE_NUMBERS:
        if not text.isascii() or not text.isdigit():
            raise ValidationError("invalid_config", f"{name} must be a whole number")
        return str(int(text))
    return text.lower() if name == "KHAI_TELEMETRY_ENABLED" else text


class GatewayConfiguration:
    def __init__(self, store, environment):
        self.store = store
        self.active = dict(environment)
        self.mode = environment.get("KHAI_DEPLOY_MODE") or "host"
        if self.mode not in RESTART:
            raise ValidationError("invalid_config", "Unknown gateway deployment mode")
        self.profiles = PlanProfiles(store)
        self.prepare = None
        self.chat = self.plans = None
        self.started = False
        self.lock = asyncio.Lock()

    def public(self):
        return {"api_version": 1, **self.store.public(self.active, self.mode)}

    def start(self):
        self.started = True
        ports = ("KHAI_GATEWAY_PORT", "KHAI_WORKER_LISTENER_PORT")
        atomic_text(self.store.path.with_name(".gateway-address.env"), "".join(f"{k}={self.active[k]}\n" for k in ports))

    async def update(self, kind, body):
        async with self.lock:
            if kind == "system":
                self._stage_system(body)
            elif kind == "effort":
                await self._update_effort(body)
            elif kind == "sdg":
                await self._update_sdg(body)
            else:
                await self._update_user(kind, body)
            return self.public()

    def _stage_system(self, body):
        if not body or body.keys() - SYSTEM_DEFAULTS.keys():
            raise ValidationError("invalid_config", "Choose an editable system setting")
        patch = {k: _canonical(k, v) for k, v in body.items()}
        env = {**self.active, **self.store.environment(self.store.read()), **patch}
        # Validate model and listener limits even on a gateway without either configured.
        checked = AppConfig.from_environment({
            **env,
            "KHAI_LLM_MODEL": env.get("KHAI_LLM_MODEL") or "check",
            "KHAI_LLM_BASE_URL": env.get("KHAI_LLM_BASE_URL") or "https://localhost",
            "KHAI_WORKER_LISTENER_ENABLED": "true",
        })
        if checked.worker_listener.port == checked.server.port:
            raise ValidationError("invalid_config", "The gateway and worker listener need different ports")
        if self.mode == "openshell" and checked.worker_listener.port == 0:
            raise ValidationError("invalid_config", "OpenShell needs a fixed port to forward the worker listener")
        self.store.update("systemconfig", patch)

    async def _update_effort(self, body):
        """Save Intake's reasoning effort and apply it at once: the agents are rebuilt with it from the
        current model settings, so the next turn uses it (no restart, no endpoint check)."""
        if set(body) != {"effort"} or body["effort"] not in LLM_EFFORTS:
            raise ValidationError("invalid_config", "Choose effort high or low")
        patch = {"KHAI_LLM_EFFORT": body["effort"]}
        activate = None
        if self.profiles.current is not None and self.prepare is not None:
            llm = replace(self.profiles.current[0], effort=body["effort"])
            activate = await self.prepare(llm)
        self.store.update("userconfig", patch)
        self.active.update(patch)
        if activate:
            activate()

    async def _update_sdg(self, body):
        """Save the synthetic-data services (``/model sdg``: the image generator's URL, model and key, the
        PAS verifier's URL, model (empty: a PAS verify service; else a chat VLM asked for the attributes) and
        key; a key may be empty, and both URLs empty remove the profile) and apply
        them at once: the agents are rebuilt with them from the current model settings, so the next
        segment's generate step uses them. A plan that runs as workflows keeps the services that it was
        approved with. The services are not called here: a generate Job checks them before it spends
        anything."""
        if set(body) != set(SDG_KEYS) or any(type(v) is not str for v in body.values()):
            raise ValidationError("invalid_config", "Supply all fields for this configuration group")
        body = {k: v.strip() for k, v in body.items()}
        for name in ("api_key", "verifier_api_key"):
            key = body[name]
            if key and (not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key)):
                raise ValidationError("invalid_credential", "The credential contains unsupported characters")
        patch = {SDG_KEYS[name]: value for name, value in body.items()}
        candidate = {**self.active, **patch}
        sdg = SdgSettings.from_environment(candidate)
        activate = llm = history = None
        if self.profiles.current is not None and self.prepare is not None:
            llm = self.profiles.bind(replace(self.profiles.current[0], sdg=sdg))
            activate = await self.prepare(llm)
            history = self.profiles.archive_credentials(llm, candidate)
        self.store.update("userconfig", patch)
        self.active.update(patch)
        if activate:
            self.profiles.publish_credentials(llm, candidate, history)
            activate()

    async def _update_user(self, kind, body):
        if kind not in {*PROFILES, *TOKENS}:
            raise ValidationError("invalid_config", "Unknown configuration group")
        fields = {"api_key", "base_url", "model"} if kind in PROFILES else {"api_key"}
        if set(body) != fields or any(type(v) is not str for v in body.values()):
            raise ValidationError("invalid_config", "Supply all fields for this configuration group")
        if kind in PROFILES:
            body = {**body, "model": body["model"].strip(), "base_url": body["base_url"].strip()}
            if not body["model"] or not body["base_url"]:
                raise ValidationError("invalid_config", "An endpoint and model are required")
            patch = {PROFILES[kind] + k.upper(): v for k, v in body.items()}
        else:
            patch = {TOKENS[kind]: body["api_key"]}
        candidate = {**self.active, **patch}
        llm = LLMSettings.from_environment(candidate)
        output_limit = candidate["KHAI_LLM_MAX_OUTPUT_TOKENS"] or SYSTEM_DEFAULTS["KHAI_LLM_MAX_OUTPUT_TOKENS"]
        await check_setting(
            kind,
            {**body, "token_parameter": candidate.get("KHAI_LLM_OUTPUT_TOKEN_PARAMETER", "max_completion_tokens")},
            float(candidate["KHAI_LLM_TIMEOUT_SECONDS"]),
            int(output_limit),
        )
        if kind in PROFILES and llm is not None:
            llm = await resolve_llm_settings(llm, credential=candidate["KHAI_LLM_API_KEY"])
            llm = self.profiles.bind(llm)
            activate = await self.prepare(llm)
            history = self.profiles.archive_credentials(llm, candidate)
        else:
            activate = None
        self.store.update("userconfig", patch)
        self.active.update(patch)
        if activate:
            self.profiles.publish_credentials(llm, candidate, history)
            activate()
        if kind in TOKENS:
            os.environ[TOKENS[kind]] = body["api_key"]
