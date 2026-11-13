# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The binding catalog: which model bindings the host can plan with.

A binding is a model id bound to its pack and configuration (``ModelRegistry.bind``), with its
permitted operations and worker requirements. The composition root (khai-apps; the dev host before it
exists) builds the catalog from configuration and injects it into the CV context (``CvContext``). In
the full system the catalog follows the registry release the GPU image serves (D103). Staging reads it
(``runner.staging``: candidates, an experiment's binding); running a revision binds the run spec's own
model (``runner.run_spec.bind_model``) and does not read it.
"""

import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import khai.harness.cv
from khai.core.cv.schema import PackManifest
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.packs import PACK_MANIFEST_FILE, Requirements
from khai.core.cv.schema.plan import Experiment
from khai.core.cv.validation import digest, json_schema
from khai.core.cv.vocab import BINDING_OPERATIONS, DEFT_OPERATIONS, ErrorCode, Operation
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.models import (
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    ModelSpec,
    source_files,
)
from khai.harness.cv.schema import merged

# A binding id has the canonical identifier form of an experiment id (the experiment that names the
# binding).
IDENTIFIER = json_schema(Experiment)["properties"]["id"]["pattern"]
PACKAGES = {"khai.harness.cv": Path(khai.harness.cv.__file__).parent}


def framework_identity(defaults: Mapping[str, Any]) -> str:
    """Identity of the installed CV harness sources (``khai.harness.cv``; ``defaults``' binding identity
    says which files count): bound into every binding, so upgrading them invalidates plans made with the
    old release.
    """
    return digest(
        {
            f"{name}/{relative}": sha256
            for name, root in PACKAGES.items()
            for relative, sha256 in source_files(root.resolve(), defaults).items()
        }
    )


@dataclass(frozen=True)
class HostBinding:
    """One registered binding: identity, display name, the bound model, whether it is synthetic
    (``simulation``), permitted operations and worker requirements, its identity digest (``digest``)
    and the site's starting ``checkpoint`` for it (a staged artifact reference) when the site declares
    one: a CV request that names no checkpoint starts from it (W1). ``priority``: the site's preference
    among teachers (larger first; ``None``: after every binding that has one).
    """

    id: str
    name: str
    binding: ModelBinding
    simulation: bool
    operations: tuple[str, ...]
    requirements: dict[str, Any]
    digest: str
    checkpoint: Mapping[str, Any] | None = None
    priority: float | None = None


def starting_checkpoint(host: HostBinding) -> dict[str, Any] | None:
    """Where a teacher starts: the site's checkpoint, else its catalog checkpoint source, else None."""
    if host.checkpoint is not None:
        return dict(host.checkpoint)
    source = host.binding.spec.sources.get("checkpoint")
    return dict(source) if source else None


def weight_source(host: HostBinding, overrides: Mapping[str, Any] | None = None) -> tuple[str, str] | None:
    """The ``sources.weights`` URI of the variant a session runs (binding config with ``overrides`` over
    it) and the config key for its folder; None when there are none or the config already names a folder.
    """
    weights = host.binding.spec.sources.get("weights")
    if not weights:
        return None
    config = merged(host.binding.config, overrides or {})
    if config_value(config, weights["config"]):
        return None
    variant = config_value(config, weights["variant"])
    if variant not in weights["variants"]:
        fail(
            ErrorCode.MODEL_SOURCE_MISSING,
            f"Model {host.binding.model} declares no weight source for variant {variant!r}",
        )
    return weights["variants"][variant], weights["config"]


def config_value(config: Mapping[str, Any], key: str) -> Any:
    """The value at a dotted ``key`` of a configuration, or None."""
    value: Any = config
    for part in key.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _binding_id(value: dict[str, Any], taken: Mapping[str, HostBinding]) -> str:
    """Pop the binding's ``id``: a canonical identifier no binding in ``taken`` has; ``invalid_binding``
    otherwise.
    """
    key = value.pop("id", None)
    if not isinstance(key, str) or not re.fullmatch(IDENTIFIER, key) or key in taken:
        fail(ErrorCode.INVALID_BINDING, "Binding IDs must be unique canonical identifiers")
    return key


def _operations(value: dict[str, Any], models: ModelRegistry) -> tuple[str, ...]:
    """Pop the binding's permitted operations; by default what the model implements (frozen encoders
    have no train). ``invalid_binding`` for an empty or duplicate list, or one naming an operation a
    binding cannot register (``BINDING_OPERATIONS``).
    """
    operations = value.pop("operations", None)
    if operations is None:
        spec = models.get(value["model"]) if value.get("model") in models.ids() else None
        operations = [Operation(name).value for name in (spec.operations if spec else DEFT_OPERATIONS)]
    if (
        not isinstance(operations, list)
        or not operations
        or set(operations) - set(BINDING_OPERATIONS)
        or len(set(operations)) != len(operations)
    ):
        fail(ErrorCode.INVALID_BINDING, "Unsupported or duplicate operations")
    return tuple(sorted(operations))


class BindingCatalog(Mapping):
    """Bindings by id. ``bindings`` is a list of dictionaries: ``id``, optional ``name``, the
    ``BindingRequest`` fields (``model``, optional ``pack``, ``config``, ``options``,
    ``timeout_seconds``), and optional ``operations``, ``requirements``, ``simulation``,
    ``checkpoint`` (the site's starting checkpoint: an artifact reference ``{uri, sha256, schema}``
    already in the artifact store) and ``priority`` (a finite number: which teacher the plan tries
    first; larger first). Several configurations of one architecture can coexist under
    different ids. ``defaults``: the CV defaults (the model registry's when omitted).
    """

    def __init__(
        self,
        models: ModelRegistry,
        bindings: Iterable[Mapping[str, Any]] = (),
        *,
        defaults: Mapping[str, Any] | None = None,
    ):
        self._defaults = defaults if defaults is not None else models.defaults
        self.models = models
        self.runtime = framework_identity(self._defaults)
        self._bindings = {}
        for supplied in bindings:
            host = self._register(deepcopy(dict(supplied)))
            self._bindings[host.id] = host

    def _register(self, value: dict[str, Any]) -> HostBinding:
        """A HostBinding from one binding dictionary (consumed), signed with its identity digest;
        ``requirements`` default to ``planner.bindings.requirements``. ``invalid_binding`` for a
        malformed entry.
        """
        key = _binding_id(value, self._bindings)
        name = value.pop("name", key)
        simulation = value.pop("simulation", False)
        requirements = (
            value.pop("requirements", None) or self._defaults["planner"]["bindings"]["requirements"]
        )
        Requirements.check(requirements, "requirements")
        if type(simulation) is not bool or not isinstance(name, str) or not name.strip():
            fail(ErrorCode.INVALID_BINDING, "Binding name and simulation flag have invalid types")
        operations = _operations(value, self.models)
        priority = value.pop("priority", None)
        if priority is not None and (type(priority) not in (int, float) or not math.isfinite(priority)):
            fail(ErrorCode.INVALID_BINDING, f"Binding {key} priority must be a finite number")
        checkpoint = value.pop("checkpoint", None)
        if checkpoint is not None:
            try:
                Ref.check(checkpoint, f"bindings[{key}].checkpoint")
            except ValueError as error:
                fail(
                    ErrorCode.INVALID_BINDING,
                    f"Binding {key} checkpoint is not an artifact reference: {error}",
                )
        unsigned = HostBinding(
            key,
            name,
            self.models.bind(BindingRequest(**value)),
            simulation,
            operations,
            requirements,
            digest="",
            checkpoint=checkpoint,
            priority=priority,
        )
        return replace(unsigned, digest=digest(self._identity(unsigned)))

    def _identity(self, host: HostBinding) -> dict[str, Any]:
        """What a binding's digest covers: the model binding's fingerprint, the operations, requirements
        and simulation flag, and the harness sources' identity.
        """
        return {
            "binding": host.binding.fingerprint,
            "operations": sorted(host.operations),
            "requirements": host.requirements,
            "simulation": host.simulation,
            "runtime": self.runtime,
        }

    def __getitem__(self, key: str) -> HostBinding:
        """The binding ``key``, by exact id."""
        return self._bindings[key]

    def __iter__(self) -> Iterator[str]:
        """The binding ids."""
        return iter(self._bindings)

    def __len__(self) -> int:
        """How many bindings the site has."""
        return len(self._bindings)

    def host(self, key: str) -> HostBinding:
        """A binding by exact id, or by case-insensitive display name; ``ambiguous_name`` when several
        bindings have that name, ``unknown_model`` when none has.
        """
        if key in self._bindings:
            return self._bindings[key]
        matches = [
            identifier
            for identifier, host in self._bindings.items()
            if host.name.casefold() == key.casefold()
        ]
        if len(matches) > 1:
            fail(
                ErrorCode.AMBIGUOUS_NAME,
                "Display name matches multiple bindings",
                details={"candidates": sorted(matches)},
            )
        if not matches:
            fail(ErrorCode.UNKNOWN_MODEL, f"Unknown model binding: {key}")
        return self._bindings[matches[0]]

    def check_fresh(self, host: HostBinding) -> None:
        """Raise ``binding_changed`` if the pack's files, the binding's identity or the harness sources
        (``framework_identity``) changed since registration.
        """
        if (
            not host.binding.is_fresh()
            or framework_identity(self._defaults) != self.runtime
            or digest(self._identity(host)) != host.digest
        ):
            fail(ErrorCode.BINDING_CHANGED, "Host model binding changed after registration")


def register_external_packs(models: ModelRegistry, bindings: Iterable[Mapping[str, Any]]) -> None:
    """Register the model spec of each binding whose ``pack`` is a folder outside the catalog with a
    manifest: the manifest is enough (data only; its code runs in Jobs). Registered models are skipped.
    """
    for supplied in bindings:
        pack, model = supplied.get("pack"), supplied.get("model")
        if (
            isinstance(model, str)
            and model not in models.ids()
            and isinstance(pack, str)
            and (Path(pack) / PACK_MANIFEST_FILE).is_file()
        ):
            manifest = PackManifest.check(
                json.loads((Path(pack) / PACK_MANIFEST_FILE).read_text()), f"{pack} manifest"
            )
            models.register(ModelSpec.from_manifest(manifest, models.tasks))


def by_priority(bindings: Mapping[str, HostBinding]) -> list[HostBinding]:
    """The bindings in the order the site prefers them as teachers: larger ``priority`` first, the
    ones without one after, then by binding id.
    """
    return sorted(
        bindings.values(),
        key=lambda host: (host.priority is None, -(host.priority or 0), host.id),
    )
