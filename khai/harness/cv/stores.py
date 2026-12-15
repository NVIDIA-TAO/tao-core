# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The site's stores (``stores`` in the site file) and how a Job's container sees them.

``data`` holds the requests' datasets, ``models`` the releases downloaded from the catalog's sources;
each names its backend (only ``local`` runs: else ``unsupported_store``) and a root (relative to the
site file's folder). ``sources`` holds the model sources' local mirrors (``mirror``); the providers
read their keys from the gateway's environment, never from the site file. The retired ``ngc`` and
``hf`` entries named those variables: one that names the variable the gateway reads (as onboarding
wrote) is accepted and dropped, one that names another is refused (``invalid_config``).
``ContainerPaths`` mounts the stores read-only at the container's ``data`` and ``models`` roots and
rewrites a Job request's host paths onto them (``path_outside_stores`` otherwise).
"""

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.contracts.jobs import BindMount
from khai.core.cv.container import Root
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

LOCAL_BACKEND = "local"
PACKS_FOLDER = "packs"  # research pack folders, read-only, beside the container's roots
LINK_DEPTH = 2  # how deep a dataset folder is searched for absolute symlinks
# The retired ``sources`` entries that named the model sources' key variables: source -> (setting, the
# variable the gateway reads).
RETIRED_KEY_SETTINGS = {"ngc": ("api_key_env", "NGC_API_KEY"), "hf": ("token_env", "HF_TOKEN")}
_TEXT = {"type": "string", "minLength": 1}


def _closed(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    schema = {"type": "object", "additionalProperties": False, "properties": properties}
    return {**schema, "required": list(required)} if required else schema


_STORE = _closed({"backend": _TEXT, "root": _TEXT}, "backend", "root")
STORES_SCHEMA = _closed(
    {
        "data": _STORE,
        "models": _STORE,
        "sources": _closed(
            {
                "mirror": {"type": "object", "additionalProperties": _TEXT},
                "ngc": _closed({"api_key_env": _TEXT}),  # retired: RETIRED_KEY_SETTINGS
                "hf": _closed({"token_env": _TEXT}),  # retired: RETIRED_KEY_SETTINGS
            }
        ),
    },
    "data",
    "models",
)


@dataclass(frozen=True)
class Stores:
    """The site's stores: the data and models roots (local folders), the sources' configuration and ``base``,
    the folder relative paths in the site file and in a request are resolved against (the site file's)."""

    data: Path
    models: Path
    sources: Mapping[str, Any] = field(default_factory=dict)
    base: Path | None = None

    @classmethod
    def load(cls, raw: Mapping[str, Any], base: Path) -> "Stores":
        """The stores of a (schema-checked) ``stores`` section, relative roots resolved against ``base``,
        and its sources without the retired key settings (``invalid_config`` for one that names a
        variable the gateway does not read)."""
        roots = {}
        for name in ("data", "models"):
            store = raw[name]
            if store["backend"] != LOCAL_BACKEND:
                raise ValidationError(
                    ErrorCode.UNSUPPORTED_STORE.value,
                    f"The {name} store's backend {store['backend']!r} is not supported yet; use"
                    f" {LOCAL_BACKEND!r}",
                    {"store": name, "backend": store["backend"]},
                )
            roots[name] = (base / store["root"]).resolve()
        sources = dict(raw.get("sources") or {})
        for source, (setting, variable) in RETIRED_KEY_SETTINGS.items():
            named = (sources.pop(source, None) or {}).get(setting, variable)
            if named != variable:
                raise ValidationError(
                    "invalid_config",
                    f"stores.sources.{source}.{setting} names {named}, which is no longer read: the gateway"
                    f" reads {variable} from its .env. Put the key in {variable} and remove"
                    f" stores.sources.{source} from the site file.",
                    {"setting": f"stores.sources.{source}.{setting}", "variable": named},
                )
        return cls(roots["data"], roots["models"], sources, base.resolve())

    def absolute_links(self, location: str) -> list[str]:
        """The symlinks within ``LINK_DEPTH`` levels of a dataset folder that have an absolute target
        (which breaks where the container mounts the store)."""
        root = Path(location.removeprefix("file://"))
        found, level = [], [root] if root.is_dir() and not root.is_symlink() else []
        for depth in range(LINK_DEPTH):
            children = []
            for folder in level:
                with os.scandir(folder) as entries:  # file types from the listing: no stat per entry
                    for entry in entries:
                        if entry.is_symlink():
                            if os.path.isabs(os.readlink(entry.path)):
                                found.append(entry.path)
                        elif depth + 1 < LINK_DEPTH and entry.is_dir(follow_symlinks=False):
                            children.append(Path(entry.path))
            level = children
        return sorted(found)

    def located(self, location: str) -> str:
        """``location`` as an absolute path when it is a relative one (no scheme), resolved against ``base``
        like the store roots, so ``data/pas`` names the same folder in a request as in the site file;
        anything else as it is."""
        if self.base is None or "://" in location or Path(location).is_absolute():
            return location
        return str((self.base / location).resolve())

    def holds_dataset(self, location: str) -> bool:
        """Whether a dataset location (a path or ``file://`` URI) sits under the data store."""
        path = Path(location.removeprefix("file://"))
        return path.is_absolute() and path.resolve().is_relative_to(self.data)


@dataclass(frozen=True)
class ContainerPaths:
    """An operation container's read-only store mounts and the host-to-container rewrite of its Jobs."""

    mounts: tuple[BindMount, ...]  # read-only

    @classmethod
    def of(cls, stores: Stores, roots: Mapping[str, str], packs: tuple[str, ...] = ()) -> "ContainerPaths":
        """The stores at the container's ``data`` and ``models`` roots, and each absolute research pack
        folder of ``packs`` at ``<roots parent>/packs/<name>-<digest>``."""
        mounts = [
            BindMount(source=str(stores.data), target=roots[Root.DATA.value]),
            BindMount(source=str(stores.models), target=roots[Root.MODELS.value]),
        ]
        folder = PurePosixPath(roots[Root.JOBS.value]).parent / PACKS_FOLDER
        for pack in sorted({pack for pack in packs if Path(pack).is_absolute()}):
            name = f"{Path(pack).name}-{hashlib.sha256(pack.encode()).hexdigest()[:8]}"
            mounts.append(BindMount(source=pack, target=str(folder / name)))
        return cls(tuple(mounts))

    def translate(self, value: Any) -> Any:
        """``value`` (a Job request) with each absolute host path rewritten to its container path. Host
        sources match first (a store under a container root is still rewritten); a path already under a
        container root is kept; artifact references (mappings with a ``sha256``) are kept as they are."""
        if isinstance(value, Mapping):
            return dict(value) if "sha256" in value else {k: self.translate(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.translate(item) for item in value]
        if not (isinstance(value, str) and value.startswith("/")):
            return value
        path = PurePosixPath(value)
        for mount in self.mounts:
            if path.is_relative_to(PurePosixPath(mount.source)):
                return str(PurePosixPath(mount.target) / path.relative_to(PurePosixPath(mount.source)))
        if any(path.is_relative_to(PurePosixPath(mount.target)) for mount in self.mounts):
            return value
        raise ValidationError(
            ErrorCode.PATH_OUTSIDE_STORES.value,
            "A Job names a host path outside the site's data and models stores and its pack folders",
            {"path": value, "stores": [mount.source for mount in self.mounts]},
        )
