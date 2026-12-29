# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model registry and host-owned bindings.

The registry holds a ``ModelSpec`` per model that the site knows: those of the khai.core catalog
(``registries.packaged.model_manifests``), and those that the site adds with an image
(``khai.harness.cv.site_models``). A spec has the model's task profile, data format, metrics, operations and
analyzer, read as data. A ``ModelBinding`` binds one spec to a pack location the worker resolves (a
built-in model id, or a research pack directory), a validated configuration and an operation timeout.
Bindings are host decisions; JSON requests can select them but never create them. The pack's code runs
only in the operation container (``khai-op``); the host never imports it.
"""

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, Protocol

from jsonschema import Draft202012Validator

from khai.core.cv.validation import digest
from khai.core.cv.vocab import BINDING_OPERATIONS, ErrorCode, analyzer_component
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks, manifest_tasks

__all__ = [
    "BindingRequest",
    "KnownModels",
    "ModelBinding",
    "ModelRegistry",
    "ModelSource",
    "ModelSpec",
    "catalog_specs",
    "merge",
    "source_digest",
    "source_files",
]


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


def source_digest(pack: str, defaults) -> str:
    """Identity of a pack location: a research pack directory's source/config files (not data or
    caches); a built-in model id names the image's copy, whose identity is the image itself (pinned
    with the plan).
    """
    return digest(source_files(pack, defaults)) if Path(pack).is_dir() else digest({"builtin": pack})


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


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge configuration dictionaries; ``override`` wins (nested objects merge, other values
    replace).
    """
    result = deepcopy(dict(base))
    for key, value in override.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else deepcopy(value)
        )
    return result


@dataclass(frozen=True)
class ModelSpec:
    """One model as its pack manifest and task profile describe it (data only).

    ``operations`` are the DEFT operations the pack implements; ``metric`` is the metric the evaluator
    reports first (with the task's protocol); ``metrics`` lists all of them; ``failure_kinds`` is the
    task's gap-analysis vocabulary; ``analyzer`` is the component id of the model's task analyzer;
    ``supports_epochs``: ``train`` honors a per-experiment epoch count.
    ``sources``: where the model's files are downloaded from (kept out of ``manifest``).
    ``image``: the name of the image that runs the model's own operations; None: the one that the step cards
    name.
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
    sources: dict = field(default_factory=dict, compare=False, repr=False)
    image: str | None = field(default=None, compare=False)

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any], tasks: TaskRegistry) -> "ModelSpec":
        """The spec of a validated pack manifest (``khai.core.cv.schema.PackManifest``) over
        ``tasks``; ``ValueError`` when the pack's data format is not its primary task's.
        """
        profile = tasks.describe(manifest_tasks(manifest)[0])
        if manifest["data_format"] != profile["annotation"]["data_format"]:
            raise ValueError(
                f"Pack data format {manifest['data_format']} differs from task format "
                f"{profile['annotation']['data_format']}"
            )
        primary = profile["metrics"][0]
        return cls(
            manifest["id"],
            manifest["title"],
            profile["id"],
            manifest["data_format"],
            tuple(op for op in BINDING_OPERATIONS if op in manifest["operations"]),
            {
                "id": primary["id"],
                "direction": primary["direction"],
                "unit": primary["unit"],
                "bounds": list(primary["bounds"]),
                "protocol": profile["protocol"],
            },
            tuple(m["id"] for m in profile["metrics"]),
            tuple(profile["gap_analyzer"]["failure_kinds"]),
            analyzer_component(manifest["id"], profile["id"].split(".")[1]),
            bool(manifest.get("supports_epochs")),
            deepcopy({key: value for key, value in manifest.items() if key != "sources"}),
            deepcopy(dict(manifest.get("sources") or {})),
        )

    def configure(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """The manifest's defaults beneath ``config``, validated against the manifest's
        ``config_schema``; ``ValueError`` when invalid.
        """
        merged = merge(self.manifest.get("defaults") or {}, config)
        schema = self.manifest.get("config_schema")
        error = next(Draft202012Validator(schema).iter_errors(merged), None) if schema else None
        if error:
            place = ".".join(map(str, error.absolute_path))
            where = f"{place}: " if place else ""
            raise ValueError(f"Invalid {self.id} configuration: {where}{error.message}")
        return merged


def catalog_specs(tasks: TaskRegistry | None = None) -> tuple[ModelSpec, ...]:
    """One spec per built-in model of the khai.core catalog."""
    tasks = tasks if tasks is not None else default_tasks()
    return tuple(
        ModelSpec.from_manifest(manifest, tasks) for _, manifest in sorted(model_manifests().items())
    )


class ModelSource(Protocol):
    """Where KHAI finds a model (``ModelRegistry``, ``khai.harness.cv.site_models.SiteModels``)."""

    def get(self, model_id: str) -> ModelSpec:
        """The model with this id, also when only the plans of before still know it."""
        ...


@dataclass(frozen=True)
class KnownModels:
    """The models that a site knows.

    ``specs``: the ones that a plan can use now. ``earlier``: what KHAI last knew of models that may be gone
    or may have changed since. No new plan can use them, but the ones that did can still be read. One with an
    ``image`` is only being described again, so the plans that use it go on there. ``waiting``: why a model
    that the site names cannot be used yet, by its id. It is asked each time, because that changes without
    the site being read again."""

    specs: tuple[ModelSpec, ...]
    earlier: tuple[ModelSpec, ...] = ()
    waiting: Callable[[], Mapping[str, str]] = dict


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
    """Model specs by id, each checked against its task profile's metric definition when registered.

    Only the ones that a plan can use now are listed (``ids``). ``get`` also finds an ``earlier`` one, and
    says of a ``waiting`` one why it is not ready (``KnownModels``)."""

    def __init__(
        self,
        specs: Iterable[ModelSpec] = (),
        *,
        defaults: Mapping[str, Any],
        tasks: TaskRegistry | None = None,
        earlier: Iterable[ModelSpec] = (),
        waiting: Callable[[], Mapping[str, str]] = dict,
    ):
        self._defaults = defaults
        self.tasks = tasks if tasks is not None else default_tasks()
        self._specs = {}
        for spec in specs:
            self.register(spec)
        self._earlier, self._waiting = {spec.id: spec for spec in earlier}, waiting

    @classmethod
    def of(cls, known: KnownModels, *, defaults: Mapping[str, Any]) -> "ModelRegistry":
        """The registry of a site that knows these models."""
        return cls(known.specs, defaults=defaults, earlier=known.earlier, waiting=known.waiting)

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
        """The spec of ``model_id``, also of an earlier model; ``refuse`` otherwise."""
        spec = self._specs.get(model_id) or self._earlier.get(model_id)
        return spec if spec is not None else self.refuse(model_id)

    def ids(self) -> list[str]:
        """The id of every model that a plan can use now, sorted."""
        return sorted(self._specs)

    def is_earlier(self, model_id: str) -> bool:
        """Whether only the plans of before can still use the model."""
        return model_id in self._earlier and model_id not in self._specs

    def waiting(self) -> dict[str, str]:
        """The models that cannot be used yet, each with the reason of this moment."""
        return dict(sorted(self._waiting().items()))

    def missing(self, model_id: str) -> tuple[ErrorCode, str]:
        """Why a plan cannot use a model that is not in ``ids``: the code of the error, and its text."""
        if (reason := self.waiting().get(model_id)) is not None:
            return ErrorCode.MODEL_NOT_READY, f"The model {model_id} cannot be used yet: {reason}"
        return ErrorCode.UNKNOWN_MODEL, f"The site has no model {model_id}. It has: {', '.join(self.ids())}"

    def refuse(self, model_id: str, unknown: type[KhaiError] = ValidationError) -> NoReturn:
        """Raise ``missing``. A model that waits is no mistake of the request: it can be tried again
        (``ProviderError``). ``unknown``: the kind of error for one that the site does not have."""
        code, message = self.missing(model_id)
        waits = code is ErrorCode.MODEL_NOT_READY
        fail(code, message, kind=ProviderError if waits else unknown, retryable=waits)

    def check_still_there(self, model_id: str) -> None:
        """Nothing when a plan that was approved with the model can go on with it; ``refuse`` otherwise."""
        if model_id in self._specs:
            return
        earlier = self._earlier.get(model_id)
        if earlier is None or earlier.image is None:
            self.refuse(model_id)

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
        )
