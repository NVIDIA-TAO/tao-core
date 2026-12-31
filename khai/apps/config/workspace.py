# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import, persist and redact the user and system configuration for one gateway workspace."""

import fcntl
import os
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import yaml

from khai.core.errors import ValidationError

from khai.apps.config.llm import SDG_KEYS

PROFILES = {"khai": "KHAI_LLM_", "deft": "KHAI_DEFT_"}
TOKENS = {"hugging_face": "HF_TOKEN", "ngc_api": "NGC_API_KEY"}
# KHAI_LLM_EFFORT: Intake's reasoning effort (high or low; empty means high), set with /effort.
USER_KEYS = (
    {prefix + field for prefix in PROFILES.values() for field in ("BASE_URL", "MODEL", "API_KEY")}
    | set(TOKENS.values())
    | {"KHAI_LLM_EFFORT"}
    | set(SDG_KEYS.values())
)
SECRETS = {"KHAI_LLM_API_KEY", "KHAI_DEFT_API_KEY", SDG_KEYS["api_key"], SDG_KEYS["verifier_api_key"], *TOKENS.values()}
SYSTEM_DEFAULTS = {
    "KHAI_LLM_MAX_CONTEXT_TOKENS": "1000000", "KHAI_LLM_MAX_OUTPUT_TOKENS": "16384",
    "KHAI_LLM_TIMEOUT_SECONDS": "240", "KHAI_GATEWAY_PORT": "8650",
    "KHAI_WORKER_LISTENER_ADDRESS": "0.0.0.0", "KHAI_WORKER_LISTENER_PORT": "2333",
    "KHAI_TELEMETRY_QUEUE_CAPACITY": "10000", "KHAI_TELEMETRY_ENABLED": "true",
}
BOOTSTRAP = {"KHAI_WORK_DIR", "KHAI_DEPLOY_MODE", "KHAI_ENV_FILE", "KHAI_MODEL_CREDENTIALS_FILE"}
# Settings only the launcher reads (scripts/lib/common.sh DEPLOY_SETTING_PREFIXES): never gateway settings.
LAUNCHER_PREFIXES = ("KHAI_DEPLOY_", "KHAI_SANDBOX_", "KHAI_CONTAINER_")
RETIRED = {"KHAI_DEFT_ALLOW_HTTP", "KHAI_VLM_ALLOW_HTTP", "KHAI_NEMO_RELAY_BIN", "KHAI_NEMO_RELAY_MODE"}
# Read from the gateway's environment (or its .env file) at each start, never saved to config.yaml:
# KHAI_LLM_ALLOW_HTTP=false refuses a plain-http harness endpoint, KHAI_LLM_TRACE_HEADERS=true sends
# each model request's correlation headers for a tracing gateway, and KHAI_NEMO_RELAY* trace the
# gateway in process with NeMo Relay (khai.apps.config.llm.LLMSettings, NemoRelaySettings). Relay reads
# the trace backend's credential from AURA_OTLP_AUTHORIZATION; a .env file must not copy it into config.yaml.
# The certificate of the worker channel (khai.apps.config.worker_listener): the empty values of the first
# start, once saved, would win over the later ones, and the channel would stay plain text.
ENVIRONMENT_ONLY = {
    "KHAI_LLM_ALLOW_HTTP", "KHAI_LLM_TRACE_HEADERS", "KHAI_NEMO_RELAY",
    "KHAI_NEMO_RELAY_OTLP_ENDPOINT", "KHAI_NEMO_RELAY_SERVICE_NAME", "AURA_OTLP_AUTHORIZATION",
    "KHAI_WORKER_LISTENER_CERTIFICATE", "KHAI_WORKER_LISTENER_KEY",
}
RESTART = {
    "host": "systemctl --user restart khai-gateway.service",
    "docker": "./scripts/container.sh stop && ./scripts/container.sh start",
    "openshell": "./scripts/sandbox.sh stop && ./scripts/sandbox.sh start",
}


def workspace_directory(environment: Mapping[str, str]) -> Path:
    """The gateway's working folder: ``KHAI_WORK_DIR``, else ``.khai/working_directory`` in the home folder."""
    given = environment.get("KHAI_WORK_DIR")
    return Path(given) if given else Path(environment.get("HOME", Path.home())) / ".khai" / "working_directory"


def atomic_text(path, text):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".khai-config-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def atomic_yaml(path, values):
    atomic_text(path, yaml.safe_dump(values, sort_keys=True))


def read_yaml(path):
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, yaml.YAMLError):
        raise ValidationError("invalid_gateway_config", f"Cannot read {path.name}") from None
    if not isinstance(document, dict):
        raise ValidationError("invalid_gateway_config", f"Expected a mapping in {path.name}")
    return document


class WorkspaceConfig:
    def __init__(self, directory):
        self.path = Path(directory) / "config.yaml"

    @contextmanager
    def locked(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path.with_name(".config.lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def read(self):
        doc = read_yaml(self.path)
        if doc.keys() - {"userconfig", "systemconfig"}:
            raise ValidationError("invalid_gateway_config", "Unknown gateway configuration section")
        for section in ("systemconfig", "userconfig"):
            values = doc.setdefault(section, {})
            if not isinstance(values, dict) or any(
                not isinstance(k, str) or type(v) not in (str, int, float, bool) for k, v in values.items()
            ):
                raise ValidationError("invalid_gateway_config", f"Invalid values in {section}")
        if doc["userconfig"].keys() - USER_KEYS or doc["systemconfig"].keys() & (USER_KEYS | BOOTSTRAP):
            raise ValidationError("invalid_gateway_config", "A setting is in the wrong configuration section")
        return doc

    def migrate(self, environment: Mapping[str, str], file_keys, *, validate=None):
        with self.locked():
            if self.path.is_symlink():
                raise ValidationError("invalid_gateway_config", "config.yaml must be a regular workspace file")
            doc = self.read()
            previous = {s: dict(doc[s]) for s in ("systemconfig", "userconfig")}
            system, user = doc["systemconfig"], doc["userconfig"]
            source = dict(environment)
            custom = source.get("KHAI_LLM_API_KEY_ENV", "KHAI_LLM_API_KEY")
            if custom in source:
                source["KHAI_LLM_API_KEY"] = source[custom]
            if not any(source.get("KHAI_DEFT_" + k) for k in ("BASE_URL", "MODEL", "API_KEY")):
                for field in ("BASE_URL", "MODEL", "API_KEY"):
                    if "KHAI_VLM_" + field in source:
                        source["KHAI_DEFT_" + field] = source["KHAI_VLM_" + field]
            for k in USER_KEYS & source.keys():
                user.setdefault(k, source[k])
            candidates = set(file_keys) | {name for name in source if name.startswith("KHAI_")}
            for k in candidates - USER_KEYS - BOOTSTRAP - RETIRED - ENVIRONMENT_ONLY:
                if not k.startswith((
                    "KHAI_VLM_", "KHAI_HARNESS_KEY_", "KHAI_DEFT_KEY_", "KHAI_SDG_KEY_", *LAUNCHER_PREFIXES,
                )) and k not in (custom, "KHAI_LLM_API_KEY_ENV"):
                    system.setdefault(k, source[k])
            # An earlier import also copied the launcher's own settings; the launcher never reads them here.
            for k in [k for k in system if k.startswith(LAUNCHER_PREFIXES)]:
                del system[k]
            for k, default in SYSTEM_DEFAULTS.items():
                system.setdefault(k, default)
            if validate is not None:
                validate(self.environment(doc))
            if previous != doc or not self.path.exists():
                atomic_yaml(self.path, doc)
            elif self.path.stat().st_mode & 0o077:
                self.path.chmod(0o600)
            return self.environment(doc)

    @staticmethod
    def environment(doc):
        values = {**dict.fromkeys(USER_KEYS, ""), **doc["systemconfig"], **doc["userconfig"]}
        return {k: str(v).lower() if type(v) is bool else str(v) for k, v in values.items()}

    def update(self, section, patch):
        with self.locked():
            doc = self.read()
            doc[section].update(patch)
            atomic_yaml(self.path, doc)

    def public(self, active, mode):
        settings = self.environment(self.read())
        return {
            "userconfig": {
                k: bool(settings.get(k)) if k in SECRETS else settings.get(k, "") for k in sorted(USER_KEYS)
            },
            "systemconfig": {k: settings[k] for k in SYSTEM_DEFAULTS},
            "restart_required": any(settings[k] != active.get(k) for k in SYSTEM_DEFAULTS),
            "deploy_mode": mode,
            "restart_command": RESTART[mode],
        }
