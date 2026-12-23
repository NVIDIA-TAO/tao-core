# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model registry and host-owned bindings.

The registry holds a ``ModelSpec`` per model of the khai.core catalog
(``registries.packaged.model_manifests``): its task profile, data format, metrics, operations and
analyzer, read as data. A ``ModelBinding`` binds one spec to a pack location the worker resolves (a
built-in model id, or a research pack directory), a validated configuration and an operation timeout.
Bindings are host decisions; JSON requests can select them but never create them. The pack's code runs
only in the operation container (``khai-op``); the host never imports it.
"""

import hashlib
import logging as logger
import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from khai.core.cv.config.loader import merge as _merge_config
from khai.core.cv.config.paths import upgrade_config
from khai.core.cv.config.tuning import tunable_map
from khai.core.cv.validation import digest, schema_at
from khai.core.cv.vocab import ErrorCode, operation_component
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks, manifest_tasks

if TYPE_CHECKING:
    from khai.harness.cv.offers import Offers

# The model stack's evaluator operation (tao-pytorch's ``model.evaluate`` component, ``bound:
# binding``): the ``evaluate.<model>`` component composed for every bound model.
EVALUATE_OPERATION = "evaluate"

__all__ = [
    "BindingRequest",
    "ModelBinding",
    "ModelRegistry",
    "EVALUATE_OPERATION",
    "ModelSpec",
    "catalog_specs",
    "merge",
    "source_digest",
    "source_files",
]


def merge(base: Mapping[str, Any], override: Mapping[str, Any],
          schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply the shared model configuration merge (``schema``: the configuration's JSON Schema, so
    composite fields stay whole)."""
    return _merge_config(base, override, schema)


def source_files(root: str | Path, defaults) -> dict[str, str]:
    """``{relative path: sha256}`` of the source files under ``root`` (or of ``root`` itself when it is a
    file).

    ``planner.bindings.identity`` says which files count: their suffixes and the excluded directories.
    Only the path below ``root`` decides what is excluded, so a checkout under a ``data`` directory
    still counts.
    """
    root = Path(root)
    if root.is_file():
        return {root.name: hashlib.sha256(root.read_bytes()).hexdigest()}
    identity = defaults["planner"]["bindings"]["identity"]
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix in identity["suffixes"]
        and not set(identity["excluded_dirs"]) & set(p.relative_to(root).parts)
    }


def without_paths(config: Mapping[str, Any], paths: Iterable[str]) -> dict[str, Any]:
    """A copy of ``config`` without the settings at the dotted ``paths`` (a path it lacks is skipped)."""
    kept = deepcopy(dict(config))
    for path in paths:
        *parents, leaf = path.split(".")
        node = kept
        for key in parents:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(leaf, None)
    return kept


def source_digest(pack: str, defaults) -> str:
    """Identity of a pack location: a research pack directory's source/config files (not data or
    caches); a built-in model id names the image's copy, whose identity is the image itself (pinned
    with the plan).
    """
    return digest(source_files(pack, defaults)) if Path(pack).is_dir() else digest({"builtin": pack})


@dataclass(frozen=True)
class ModelSpec:
    """One model as its pack manifest and task profile describe it (data only).

    ``operations`` are the DEFT operations the pack implements; ``metric`` is the metric the evaluator
    reports first (with the task's protocol); ``metrics`` lists all of them; ``failure_kinds`` is the
    task's gap-analysis vocabulary; ``analyzer`` is the component id of the model's task analyzer;
    ``supports_epochs``: ``train`` honors a per-experiment epoch count.
    ``configuration``: the model's ``{"schema", "defaults", "tunable"}`` — the describe document's
    ``capabilities.configurations`` entry when the site has one, else resolved from the manifest's
    ``config_schema``/``defaults``; ``sources``: where the model's files are downloaded from (kept
    out of ``manifest``).
    """

    id: str
    title: str
    task_profile: str
    data_format: str
    operations: tuple
    metric: dict
    metrics: tuple
    failure_kinds: tuple
    analyzer: str
    supports_epochs: bool
    manifest: dict = field(compare=False, repr=False)
    configuration: dict = field(default_factory=dict, compare=False, repr=False)
    sources: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_manifest(
        cls,
        manifest: Mapping[str, Any],
        tasks: TaskRegistry,
        configuration: Mapping[str, Any] | None = None,
    ) -> "ModelSpec":
        """The spec of a validated pack manifest (``khai.core.cv.schema.PackManifest``) over
        ``tasks``; ``configuration`` is the describe document's ``capabilities.configurations``
        entry for the model (``Offers.configuration``), resolved from the manifest's
        ``config_schema``/``defaults`` when omitted; ``ValueError`` when the pack's data format is
        not its primary task's.
        """
        profile = tasks.describe(manifest_tasks(manifest)[0])
        if manifest["data_format"] != profile["annotation"]["data_format"]:
            raise ValueError(
                f"Pack data format {manifest['data_format']} differs from task format "
                f"{profile['annotation']['data_format']}"
            )
        configuration = _configuration(manifest, configuration)
        epochs_path = manifest.get("epochs_path")
        if epochs_path and schema_at(configuration.get("schema") or {}, epochs_path) is None:
            raise ValueError(
                f"Pack {manifest['id']} names epochs_path {epochs_path}, not a field of its "
                "config schema"
            )
        primary = profile["metrics"][0]
        return cls(
            manifest["id"],
            manifest["title"],
            profile["id"],
            manifest["data_format"],
            tuple(manifest["operations"]),
            {
                "id": primary["id"],
                "direction": primary["direction"],
                "unit": primary["unit"],
                "bounds": list(primary["bounds"]),
                "protocol": profile["protocol"],
                "task_contract": tasks.contract_digest(profile["id"]),
                **({"scorer": tasks.scorer_digest(profile["id"])}
                   if tasks.scorer_digest(profile["id"]) else {}),
            },
            tuple(m["id"] for m in profile["metrics"]),
            tuple(profile["gap_analyzer"]["failure_kinds"]),
            operation_component(
                tasks.analyzer_operation(), f"{manifest['id']}.{profile['id'].split('.')[1]}"
            ),
            bool(manifest.get("supports_epochs")),
            deepcopy({key: value for key, value in manifest.items() if key != "sources"}),
            configuration,
            deepcopy(dict(manifest.get("sources") or {})),
        )

    def configure(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """The configuration's ``defaults`` beneath ``config``, validated against its ``schema``
        (the describe document's entry, or the manifest's own for a spec built without one);
        ``ValueError`` when invalid. Keys the configuration's ``legacy`` declares are dropped
        (logged once) before merging — a stored config written while they were fields still loads.
        """
        configuration = self.configuration or {}
        config, dropped = upgrade_config(config, configuration.get("legacy"))
        if dropped:
            logger.getLogger(__name__).info(
                "Dropped legacy %s config keys: %s", self.id, ", ".join(dropped)
            )
        schema = configuration.get("schema") or self.manifest.get("config_schema")
        merged = merge(configuration.get("defaults") or {}, config, schema)
        error = next(Draft202012Validator(schema).iter_errors(merged), None) if schema else None
        if error:
            raise ValueError(f"Invalid {self.id} configuration: {error.message}")
        return merged


def _configuration(
    manifest: Mapping[str, Any], configuration: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The ``{"schema", "defaults", "tunable", "legacy"}`` a spec carries: the describe document's
    ``capabilities.configurations`` entry when given, else the manifest's own ``config_schema``,
    ``defaults`` and ``legacy`` with the ``Tunable`` marks resolved by ``tunable_map`` (the
    packaged catalog and research packs, for callers with no describe store)."""
    if configuration is not None:
        return deepcopy(dict(configuration))
    schema = manifest.get("config_schema")
    return {
        "schema": schema,
        "defaults": manifest.get("defaults") or {},
        "tunable": tunable_map(schema) if schema else {},
        "legacy": list(manifest.get("legacy") or []),
    }


def catalog_specs(
    tasks: TaskRegistry | None = None, offers: "Offers | None" = None
) -> tuple[ModelSpec, ...]:
    """One spec per model of the catalog: the site's joined describe documents (``offers``) when given,
    else the packaged khai.core catalog; each spec's ``configuration`` is the document's
    ``capabilities.configurations`` entry (``Offers.configurations``), resolved from the manifest
    when the document declares none.
    """
    if tasks is None:
        tasks = TaskRegistry(offers=offers) if offers is not None else default_tasks()
    configurations = offers.configurations() if offers is not None else {}
    return tuple(
        ModelSpec.from_manifest(manifest, tasks, configurations.get(manifest["id"]))
        for _, manifest in sorted(model_manifests(offers).items())
    )


@dataclass(frozen=True)
class BindingRequest:
    """What to bind: the binding fields of a host binding dictionary (``BindingCatalog``) or of a
    run spec's model (``runner.run_spec.bind_model``). ``pack`` is a research pack directory the worker
    can read (default: the image's built-in pack of ``model``); ``config`` overrides the manifest
    defaults; ``options`` are the binding's own options (shown in its catalog row, part of its
    identity); ``timeout_seconds`` (one model operation) defaults to ``runner.operations.timeout_s`` in
    the CV defaults.
    """

    model: str
    pack: str | Path | None = None
    config: dict | None = None
    options: dict | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class ModelBinding:
    """One spec bound to a pack location, a configuration, options and an operation timeout, with the
    pack location's identity (``source_digest``).
    """

    model: str
    pack: str
    config: dict
    options: dict
    timeout_seconds: float
    source_digest: str
    spec: ModelSpec = field(compare=False, repr=False)
    _defaults: Any = field(compare=False, repr=False, default=None)
    tasks: Any = field(compare=False, repr=False, default=None)  # the registry its spec was checked against

    @property
    def profile(self) -> str:
        """The task profile the model serves."""
        return self.spec.task_profile

    @property
    def format(self) -> str:
        """The annotation format the model reads."""
        return self.spec.data_format

    @property
    def fingerprint(self) -> str:
        """The binding's component identity: a digest of its model, pack and configuration (not the
        spec's ``sources``: a run's files are pinned by their own digests; not the settings its manifest
        names ``runtime_config``: they change only how the work runs)."""
        return digest(
            {
                "model": self.model,
                "pack": self.pack,
                "config": without_paths(self.config, self.spec.manifest.get("runtime_config") or ()),
                "options": self.options,
                "timeout_seconds": self.timeout_seconds,
                "source_digest": self.source_digest,
                "manifest": digest(self.spec.manifest),
            }
        )

    def is_fresh(self) -> bool:
        """The bound pack location's files are unchanged since binding."""
        return source_digest(self.pack, self._defaults) == self.source_digest


class ModelRegistry:
    """Model specs by id, each checked against its task profile's metric definition when registered."""

    def __init__(
        self,
        specs: Iterable[ModelSpec] = (),
        *,
        defaults: Mapping[str, Any],
        tasks: TaskRegistry | None = None,
    ):
        self._defaults = defaults
        self.tasks = tasks if tasks is not None else default_tasks()
        self._specs = {}
        for spec in specs:
            self.register(spec)

    @property
    def defaults(self) -> Mapping[str, Any]:
        """The CV defaults the registry binds with."""
        return self._defaults

    def register(self, spec: ModelSpec) -> None:
        """Add a model spec; ``ValueError`` unless its id is new and its reported metric (its first) is
        one its task profile declares, with the same direction and unit.
        """
        if not spec.id or spec.id in self._specs:
            raise ValueError(f"Model spec needs a unique id: {spec.id!r}")
        declared = self.tasks.metric(spec.task_profile, spec.metric["id"])
        if not declared or (declared["direction"], declared["unit"]) != (
            spec.metric["direction"],
            spec.metric["unit"],
        ):
            raise ValueError("Model metric contradicts the task registry definition")
        if spec.metrics[0] != spec.metric["id"]:
            raise ValueError("The reported metric must be the model's first evaluator metric")
        self._specs[spec.id] = spec

    def get(self, model_id: str) -> ModelSpec:
        """The spec of ``model_id``; ``unknown_model`` otherwise."""
        if model_id not in self._specs:
            fail(ErrorCode.UNKNOWN_MODEL, f"Supported models are {', '.join(self.ids())}")
        return self._specs[model_id]

    def ids(self) -> list[str]:
        """Every registered model id, sorted."""
        return sorted(self._specs)

    def describe(self, model_id: str) -> dict[str, Any]:
        """One model's catalog description."""
        spec = self.get(model_id)
        return {
            "id": spec.id,
            "title": spec.title,
            "task_profile": spec.task_profile,
            "data_format": spec.data_format,
            "metric": deepcopy(spec.metric),
            "metrics": list(spec.metrics),
            "operations": list(spec.operations),
            "analyzer": spec.analyzer,
            "failure_kinds": list(spec.failure_kinds),
        }

    def bind(self, request: BindingRequest) -> ModelBinding:
        """Bind a pack location (default: the image's built-in pack) and a configuration over the
        manifest defaults; ``ValueError`` for an invalid configuration or timeout. Loads no model and
        imports no pack code.
        """
        spec = self.get(request.model)
        pack = str(Path(request.pack).resolve()) if request.pack is not None else spec.id
        timeout_seconds = request.timeout_seconds
        if timeout_seconds is None:
            timeout_seconds = self._defaults["runner"]["operations"]["timeout_s"]
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Model timeout must be finite and positive")
        return ModelBinding(
            spec.id,
            pack,
            spec.configure(deepcopy(request.config or {})),
            deepcopy(request.options or {}),
            timeout_seconds,
            source_digest(pack, self._defaults),
            spec,
            self._defaults,
            self.tasks,
        )
