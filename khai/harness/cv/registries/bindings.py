# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The binding catalog: which model bindings the host can plan with.

A binding is a model id bound to its pack and configuration (``ModelRegistry.bind``), with its
permitted operations and worker requirements. The composition root (khai-apps; the dev host before it
exists) builds the catalog from khai's model configurations (``catalog_bindings``: one binding per
model, whatever the site file says) and injects it into the CV context (``CvContext``). In
the full system the catalog follows the registry release the GPU image serves (D103). Staging reads it
(``runner.staging``: candidates, an experiment's binding); running a revision binds the run spec's own
model (``runner.run_spec.bind_model``) and does not read it.
"""

import logging
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import khai.harness.cv
from khai.core.cv.schema.common import Ref
from khai.core.cv.schema.packs import Requirements
from khai.core.cv.schema.plan import Experiment
from khai.core.cv.validation import digest, json_schema
from khai.core.cv.vocab import ErrorCode
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.models import (
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    source_files,
)
from khai.harness.cv.schema import merged
from khai.harness.logs import log_event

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
    and its starting ``checkpoint`` (a staged artifact reference) when the binding declares one (a
    catalog binding does not: it starts from its catalog entry's checkpoint source,
    ``starting_checkpoint``): a CV request that names no checkpoint starts from it (W1). ``priority``:
    a preference among teachers (larger first; ``None``, as for every catalog binding: after every
    binding that has one).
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
    """Where a teacher starts: the binding's checkpoint, else its catalog checkpoint source, else None."""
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


def refused_operations(host: HostBinding, operations: Iterable[str], bound: Iterable[str]) -> list[str]:
    """The model operations among ``operations`` (a workflow's) that binding ``host`` cannot run: one a
    component registers bound to its model (``bound`` — the described components' ``bound:
    model|binding`` operations, ``Declarations.bound_operations``) that the site does not permit for
    it. A binding may permit only operations its model's manifest declares, so ``infer`` is refused
    like any other: undeclared and never permitted. Every other operation of a workflow (a gear's own:
    quantizing, measuring, augmenting, ...) is a component's Job in the image that offers it: a binding
    neither permits nor refuses it (the planner refuses one no configured image offers).
    """
    return sorted(set(operations) & set(bound) - set(host.operations))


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


# The operations a binding's ``operations`` list could name at v0.1: the key keeps that meaning —
# it restricts just those, and every other operation the manifest declares stays permitted. The
# exact permitted set goes under ``permitted_operations``.
V01_BINDING_OPERATIONS = frozenset({"predict", "evaluate", "train", "export"})

_LOGGER = logging.getLogger(__name__)

# The deprecated binding keys this process already warned about (``site.deprecated_key``).
_deprecated_keys_warned: set[str] = set()


def _operations(value: dict[str, Any], models: ModelRegistry) -> tuple[str, ...]:
    """Pop the binding's permitted operations; by default what the model implements (its manifest's;
    frozen encoders have no train). A model no catalog offers has none to default to: its binding
    is refused when it is bound (``ModelRegistry.bind``: ``unknown_model``). ``invalid_binding`` for
    an empty or duplicate list.

    ``permitted_operations`` is the exact permitted set, a subset of the model's manifest
    ``operations`` (the describe document's ``capabilities.catalog``). ``operations`` (deprecated;
    warned once a process) keeps its v0.1 meaning: it may name only ``V01_BINDING_OPERATIONS`` —
    it restricts just those, every other manifest operation stays permitted.
    """
    model = value.get("model")
    permitted = value.pop("permitted_operations", None)
    operations = value.pop("operations", None)
    if operations is not None:
        if permitted is not None:
            fail(
                ErrorCode.INVALID_BINDING,
                "A binding takes 'permitted_operations' or 'operations', not both",
            )
        if "operations" not in _deprecated_keys_warned:
            _deprecated_keys_warned.add("operations")
            log_event(
                _LOGGER,
                "site.deprecated_key",
                level=logging.WARNING,
                key="operations",
                replacement="permitted_operations",
                message="rename 'operations' to 'permitted_operations'; the old key will be removed in a later release",
            )
        if (
            not isinstance(operations, list)
            or not operations
            or len(set(operations)) != len(operations)
        ):
            fail(ErrorCode.INVALID_BINDING, "Unsupported or duplicate operations")
        if set(operations) - V01_BINDING_OPERATIONS:
            fail(
                ErrorCode.INVALID_BINDING,
                "'operations' may name only predict, evaluate, train, export (its legacy meaning);"
                " use 'permitted_operations' for the exact permitted set",
            )
        manifest = set(models.get(model).operations) if model in models.ids() else set()
        return tuple(sorted(set(operations) | (manifest - V01_BINDING_OPERATIONS)))
    if permitted is None:
        if model not in models.ids():
            return ()
        permitted = list(models.get(model).operations)
    if (
        not isinstance(permitted, list)
        or not permitted
        or len(set(permitted)) != len(permitted)
    ):
        fail(ErrorCode.INVALID_BINDING, "Unsupported or duplicate operations")
    if model in models.ids() and set(permitted) - set(models.get(model).operations):
        fail(ErrorCode.INVALID_BINDING, "Unsupported or duplicate operations")
    return tuple(sorted(permitted))


class BindingCatalog(Mapping):
    """Bindings by id. ``bindings`` is a list of dictionaries: ``id``, optional ``name``, the
    ``BindingRequest`` fields (``model``, optional ``pack``, ``config``, ``options``,
    ``timeout_seconds``), and optional ``operations``, ``requirements``, ``simulation``,
    ``checkpoint`` (a starting checkpoint: an artifact reference ``{uri, sha256, schema}``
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
        """How many bindings the catalog has."""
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


def catalog_bindings(models: ModelRegistry) -> list[dict[str, Any]]:
    """One binding per model of ``models`` (the declared model configurations,
    ``khai/core/cv/config``), with the model id as its id: the model's default configuration and
    operations, and the checkpoint and weight sources of its catalog entry."""
    return [{"id": model, "model": model} for model in sorted(models.ids())]


def by_priority(bindings: Mapping[str, HostBinding]) -> list[HostBinding]:
    """The bindings in the order they are tried as teachers: larger ``priority`` first, the ones
    without one after (every catalog binding), then by binding id.
    """
    return sorted(
        bindings.values(),
        key=lambda host: (host.priority is None, -(host.priority or 0), host.id),
    )
