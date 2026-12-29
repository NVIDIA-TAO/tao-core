# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find, validate and load model packs (code; the pack contract itself is ``khai.core.cv.schema.packs``).

A built-in pack combines catalog metadata with defaults and schema through ``khai.core.cv.catalog.reader``;
its folder here holds code only. A pack outside ``models/`` (a user's own, or a test copy) carries its own
``manifest.json``.

``discover`` lists the built-in packs, ``load_manifest`` validates one pack's manifest, ``pack_config`` resolves a
pack's configuration, ``load_entry`` imports a pack's entry class (worker side only) and ``layout_issues`` checks the
standard pack layout.
"""
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar

from jsonschema import Draft202012Validator, validators

from khai.core.cv import catalog
from khai.core.cv.catalog import reader as catalog_reader
from khai.core.cv.config import config_dirs
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema import LAYOUT, PackManifest
from khai.core.cv.schema import packs as contract
from khai.core.cv.schema.packs import (
    PACK_MANIFEST_FILE,
    PACK_MODULE_PREFIX,
)
from khai.core.cv.schema.tasks import TaskProfile
from khai.op import plugins

TASKS_DIR = Path(catalog.__file__).resolve().parent / "tasks"

PACKS_ROOT = Path(__file__).resolve().parent
# Shared worker code and khai.core data (model manifests, task profiles) included in every binding's source identity.
def shared_sources() -> tuple:
    """The sources every binding's identity covers: khai.core's contract, this file, the runtime's own code,
    the declared model configuration folders and every active plug-in's ``shared_sources``."""
    return (*_OWN_SOURCES, *config_dirs(),
            *(source for plugin in plugins.active() for source in plugin.shared_sources))


_OWN_SOURCES = (
    Path(contract.__file__).resolve(), Path(__file__).resolve(),
    # the former core/ and tasks/ sources at their step-0 places
    *(PACKS_ROOT / f"{name}.py" for name in (
        "cli", "container", "datasets", "documents", "environment", "flows", "registry",
        "resolved", "scripts", "vectors")),
    PACKS_ROOT / "components", PACKS_ROOT / "jobs", PACKS_ROOT / "tasks",
    TASKS_DIR)

Value = TypeVar("Value")


def _config_properties(validator: Any, properties: dict, instance: Any, schema: dict) -> Any:
    """Apply schema-owned defaults, including fields inside newly supplied dataset entries."""
    if isinstance(instance, dict):
        for name, definition in properties.items():
            if name not in instance and "default" in definition:
                instance[name] = deepcopy(definition["default"])
    yield from Draft202012Validator.VALIDATORS["properties"](validator, properties, instance, schema)


ConfigValidator = validators.extend(Draft202012Validator, {"properties": _config_properties})


def model_metadata() -> dict[str, dict[str, Any]]:
    """Return fresh metadata keyed by public model ID; the catalog reader rejects duplicate or
    misplaced entries."""
    return {entry["id"]: entry for entry in catalog_reader.model_metadata().values()}


def task_profiles() -> dict[str, TaskProfile]:
    """Return fresh task profiles keyed by public task ID (each call parses its own copies, as the
    file-reading reader did)."""
    return {profile.id: deepcopy(profile) for profile in catalog_reader.task_profiles().values()}


def task_profile(category: str, name: str) -> TaskProfile:
    """Return the registered profile in ``tasks/<category>/<name>.yaml`` (a fresh copy)."""
    return deepcopy(catalog_reader.task_profile(category, name))


def model_manifests() -> dict[str, dict[str, Any]]:
    """Return independent worker manifests keyed by pack folder name."""
    return catalog_reader.model_manifests()


def _has_part(root: Path, name: str) -> bool:
    """A layout entry ending in ``/`` is a package directory; any other entry is a file."""
    if name.endswith("/"):
        return (root / name).is_dir() and (root / name / "__init__.py").is_file()
    return (root / name).is_file()


def layout_issues(pack: str | Path) -> list[str]:
    """Missing local files or components shared with the folder of a built-in pack's family.

    Family layout reuse is informational; the pack's entry class still determines
    its runtime components. Documentation and the entry file must remain local. The family is a
    sibling pack folder of the same packs root (a plain package name with its own ``pack.py``),
    shared whether or not the family's own model is declared (``siglip2_pas`` reuses ``siglip2/``,
    which is not a catalog model); family metadata can never point the check anywhere else.
    """
    root = Path(pack)
    builtin = _builtin(root)
    manifests = model_manifests() if builtin else {}
    family = (manifests.get(root.name, {}).get("family") or "").replace("-", "_")
    folder = root.parent / family   # the sibling family folder of a built-in pack
    shared = folder if family.isidentifier() and (folder / "pack.py").is_file() else None
    issues = []
    for name, purpose in LAYOUT.items():
        if _has_part(root, name) or (name == PACK_MANIFEST_FILE and builtin):
            continue
        if shared is not None and "/" in name and _has_part(shared, name):
            continue
        issues.append(f"{name} ({purpose})")
    return issues


def validate(schema: Mapping[str, Any], value: Value, name: str) -> Value:
    """Return ``value`` when it satisfies the JSON ``schema``; otherwise raise ValueError naming its first error."""
    return _validated(Draft202012Validator(schema), value, name)


def _validated(validator: Any, value: Value, name: str) -> Value:
    """Report the first validation error consistently for plain and default-resolving schemas."""
    errors = sorted(validator.iter_errors(value), key=lambda e: list(e.path))
    if errors:
        where = "/".join(str(p) for p in errors[0].path)
        raise ValueError(f"Invalid {name}{' at ' + where if where else ''}: {errors[0].message}")
    return value


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge configuration dictionaries; ``override`` wins (nested objects merge, other values replace)."""
    result = deepcopy(dict(base))
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def pack_config(manifest: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the recipe and overrides, apply schema field defaults, and validate an independent result."""
    merged = merge(manifest.get("defaults", {}), config)
    try:
        json.dumps(merged, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {manifest['id']} configuration: expected finite JSON values") from error
    if manifest.get("config_schema"):
        _validated(ConfigValidator(manifest["config_schema"]), merged, f"{manifest['id']} configuration")
    return merged


def _builtin(pack: str | Path) -> bool:
    """Whether ``pack`` is a folder of an active plug-in's built-ins (its manifest is the declared catalog's)."""
    return Path(pack).resolve().parent in _builtin_roots()


def load_manifest(pack: str | Path) -> dict[str, Any]:
    """A pack's validated manifest: ``<pack>/manifest.json`` when present, else the declared catalog's
    for a built-in pack. Raises ValueError when there is none or it is invalid.
    """
    path = Path(pack) / PACK_MANIFEST_FILE
    if path.is_file():
        raw = json.loads(path.read_text())
        source = str(path)
    else:
        raw = model_manifests().get(Path(pack).name) if _builtin(pack) else None
        if raw is None:
            raise ValueError(f"Model pack has no manifest: {pack} (built-in: a catalog entry in the model "
                             f"configurations of khai or of its stack; other packs: {PACK_MANIFEST_FILE})")
        source = f"declared catalog entry {Path(pack).name}"
    manifest = PackManifest.check(raw, f"manifest {source}")
    if manifest.get("config_schema"):
        Draft202012Validator.check_schema(manifest["config_schema"])
    return manifest


def discover(root: str | Path = None) -> dict[str, Path]:
    """Pack directories by model id: under ``root`` every folder with a ``manifest.json`` (a pack outside the
    built-ins keeps its manifest in full); without ``root``, the built-in packs of every active plug-in's
    ``packs_root`` (khai.core's catalog lists them). Folders starting with ``_`` (templates) or ``.`` are
    skipped; a repeated id raises ValueError.
    """
    if root is not None:
        roots = [Path(root)]
        builtins = {root: Path(root).resolve() in _builtin_roots() for root in roots}
    else:
        roots = [root for root in _builtin_roots()]
        builtins = {root: True for root in roots}
    packs = {}
    for each in roots:
        registered = model_manifests() if builtins[each] else {}
        for directory in sorted(Path(each).iterdir()):
            listed = directory.name in registered if builtins[each] else (directory / PACK_MANIFEST_FILE).is_file()
            if directory.is_dir() and not directory.name.startswith(("_", ".")) and listed:
                manifest = load_manifest(directory)
                if manifest["id"] in packs:
                    raise ValueError(f"Duplicate model pack id: {manifest['id']}")
                packs[manifest["id"]] = directory
    return packs


def _builtin_owner(pack: str | Path) -> Any:
    """The active stack plug-in whose ``packs_root`` the pack's folder is under (the pack is a built-in of that
    stack), or ``None``."""
    for plugin in plugins.active():
        if plugin.packs_root is not None and Path(pack).resolve().parent == plugin.packs_root.resolve():
            return plugin
    return None


def load_entry(pack: str | Path, manifest: Mapping[str, Any]) -> type:
    """Import the pack class named by ``manifest['entry']`` (worker side only).

    The entry is ``module:Class`` (an importable module), ``file.py:Class`` inside the pack, or — for a pack built
    into an installed stack (its folder's parent is the plug-in's ``packs_root``) — ``pack:Class``, resolved to the
    plug-in's ``packs_package`` plus the pack's folder name. A plug-in with ``packs_root`` but no ``packs_package``
    is a ``ValueError`` naming the stack. A pack file is imported under a name unique to the pack's location;
    ``ValueError`` when the file is missing or outside the pack.
    """
    target, name = manifest["entry"].rsplit(":", 1)
    if not target.endswith(".py"):
        owner = _builtin_owner(pack)
        if owner is not None:
            if owner.packs_package is None:
                raise ValueError(f"Stack {owner.name!r} declares built-in packs but no packs_package")
            target = f"{owner.packs_package}.{Path(pack).name}.{target}"
        return getattr(importlib.import_module(target), name)
    root = Path(pack).resolve()
    path = (root / target).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Pack entry file is missing or outside the pack: {target}")
    # Unique per location: two copies of one pack (e.g. in tests) never share cached modules. The digest length is a
    # worker-local setting of this image (``packs.module_digest_chars``), not a host decision.
    location = hashlib.sha1(str(root).encode()).hexdigest()[:load_defaults()["packs"]["module_digest_chars"]]
    package = f"{PACK_MODULE_PREFIX}{manifest['id'].replace('-', '_')}_{location}"
    if (root / "__init__.py").is_file():
        module = _import_from_package(root, path, package)
    else:
        module = _import_single_file(root, path, package)
    return getattr(module, name)


def _import_from_package(root: Path, path: Path, package: str) -> ModuleType:
    """The module at ``path`` of a pack folder imported as the package ``package``, so pack.py can use relative
    imports (``from .model import ...``) without putting dataloader/, model/, utils/ on sys.path.
    """
    if package not in sys.modules:
        spec = importlib.util.spec_from_file_location(package, root / "__init__.py", submodule_search_locations=[str(root)])
        sys.modules[package] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[package])
    return importlib.import_module(f"{package}.{'.'.join(path.relative_to(root).with_suffix('').parts)}")


def _import_single_file(root: Path, path: Path, package: str) -> ModuleType:
    """A single-file pack's module, imported as ``package``; the pack folder goes on sys.path so its helper modules
    import normally.
    """
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(package, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    return module


def _builtin_roots() -> tuple:
    """The packs roots of the active plug-ins (what "built-in" means for ``discover``/pack lookup)."""
    return tuple(plugin.packs_root for plugin in plugins.active() if plugin.packs_root is not None)
