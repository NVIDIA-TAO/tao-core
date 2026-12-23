# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scorer bundles: a stack's scoring package, shipped to images that lack it
(``khai.scorer-bundle.v1``, kind ``khai/scorer-bundle@1``).

The declaring image (its plug-in's ``StackPlugin.scoring_package``) builds the bundle once per
process: ``build_bundle`` walks the package's ``.py`` files sorted, rewrites its self-imports
relative (the bundle then stands alone under ``khai_bundle_<sha256[:16]>``, never on disk) and maps
each registered scorer's task id to its ``<module>:<qualname>``. ``describe`` publishes the bundle
and each image's ``scorer_runtime``; the host joins them, stages the bundle read-only into an
``evaluate_predictions`` Job and routes it to an image whose runtime satisfies ``compatible``.

A bundle is staged as one of the Job's inputs (``inputs/<sha256>``, read only): ``evaluate_predictions`` checks
its bytes, its runtime compatibility and the task it serves, imports the scorer class in memory
(``khai.op.code``'s ``BundleImporter``) and scores the Job's staged predictions with the staged task
contract — byte-identical to the declaring image's own scoring.
"""

import importlib.machinery
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.schema.scorers import (
    SCORER_BUNDLE_SCHEMA,
    ScorerBundle,
    compatible,
    scorer_bundle_digest,
)
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.api import API_VERSION
from khai.op.code import BundleImporter, package_of
from khai.op.context import ScoringContext
from khai.op.datasets import DatasetKind, Placement, dataset_rows, materialize_dataset
from khai.op.flows import install_task_contract
from khai.op.resolved import Resolved
from khai.op.tasks import get as get_task
from khai.op.tasks.scorer import Scorer


def scorer_runtime() -> dict[str, Any]:
    """``capabilities.scorer_runtime`` of this image: what ``compatible`` checks a bundle's
    ``requires`` against — the interpreter's ``major.minor.patch``, the installed numpy's version
    and the ``khai.op.api`` major."""
    try:
        numpy = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        numpy = "0"
    return {"python": platform.python_version(), "numpy": numpy, "api": API_VERSION[0]}


def _requires(runtime: Mapping[str, Any]) -> dict[str, str]:
    """The ``requires`` a bundle built here declares: this interpreter's ``major.minor`` and a
    numpy spec spanning its installed major (``>=<major.minor>,<<major+1>``)."""
    python = ".".join(str(runtime["python"]).split(".")[:2])
    numpy_parts = str(runtime["numpy"]).split(".")
    major = int(numpy_parts[0]) if numpy_parts[0].isdigit() else 0
    minor = numpy_parts[1] if len(numpy_parts) > 1 and numpy_parts[1].isdigit() else "0"
    return {"python": python, "numpy": f">={major}.{minor},<{major + 1}"}


def _relativize(source: str, package: str, relative: str) -> str:
    """``source`` (at ``relative`` inside ``package``) with its absolute self-imports rewritten
    relative: ``from <package>[.<rest>] import`` -> ``from <dots><rest> import``; a plain
    ``import <package>`` fails — a scorer package never uses one."""
    depth = len(PurePosixPath(relative).parent.parts)
    dots = "." * (depth + 1)
    pattern = re.compile(
        rf"^(?P<indent>\s*)from\s+{re.escape(package)}(?P<rest>(?:\.[A-Za-z_]\w*)*)\s+import\s",
        re.MULTILINE,
    )
    rewritten = pattern.sub(
        lambda m: f"{m['indent']}from {dots}{m['rest'].lstrip('.')} import ", source)
    if re.search(rf"^\s*import\s+{re.escape(package)}\b", rewritten, re.MULTILINE):
        raise ValueError(f"{relative} plain-imports {package}; a scoring package uses from-imports only")
    return rewritten


def build_bundle(package: str | None = None) -> dict[str, ScorerBundle]:
    """The scorer bundle of each declaring plug-in's ``scoring_package`` (or of ``package`` given):
    ``{package name: ScorerBundle}``. A plug-in that declares the package registers its scorers
    first (``plugins.register()`` runs before describe)."""
    packages = [package] if package is not None else [
        plugin.scoring_package for plugin in plugins.declaring() if plugin.scoring_package
    ]
    built = {}
    for name in packages:
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value, f"scoring_package {name!r} is no importable package")
        root = Path(list(spec.submodule_search_locations)[0])
        files = {
            path.relative_to(root).as_posix(): _relativize(
                path.read_text(), name, path.relative_to(root).as_posix())
            for path in sorted(root.rglob("*.py"))
        }
        scorers = plugins.registries().scorers
        entries = {
            task_id: f"{cls.__module__[len(name) + 1:]}:{cls.__qualname__}"
            for task_id, cls in sorted(scorers.items())
            if cls.__module__ == name or cls.__module__.startswith(name + ".")
        }
        runtime = scorer_runtime()
        built[name] = ScorerBundle.parse(
            {"schema": SCORER_BUNDLE_SCHEMA, "files": files, "entries": entries,
             "requires": _requires(runtime), "api": runtime["api"]},
            f"scorer bundle of {name}",
        )
    return built


def published_scoring() -> tuple[dict[str, Any], dict[str, Any]]:
    """``(capabilities.scoring, capabilities.scorer_bundles)``: every task a declaring scorer
    serves gets the class name and the bundle that carries it (``bundle`` sha + ``requires``);
    the bundles travel whole, keyed by their digest."""
    scoring = {
        profile: {"scorer": f"{scorer.__module__}:{scorer.__qualname__}"}
        for profile, scorer in sorted(plugins.registries().scorers.items())
        if any(scorer.__module__ == package or scorer.__module__.startswith(package + ".")
               for package in _declaring_packages())
    }
    bundles = {}
    for package, bundle in build_bundle().items():
        sha256 = scorer_bundle_digest(bundle)
        bundles[sha256] = bundle.model_dump(mode="json", by_alias=True)
        for task_id in bundle.entries:
            if task_id in scoring:
                scoring[task_id] = {
                    **scoring[task_id],
                    "bundle": sha256,
                    "requires": {**bundle.requires, "api": bundle.api},
                }
    return scoring, bundles


def _declaring_packages() -> tuple[str, ...]:
    return tuple(plugin.register.__module__.partition(".")[0] for plugin in plugins.declaring())


@cache
def installed_digest() -> str:
    """This process's scoring package's bundle digest (the one describe publishes): what the stack's
    own scoring op records as the ``scorer`` of its results, cached per process."""
    bundles = build_bundle()
    if not bundles:
        return ""
    return scorer_bundle_digest(next(iter(bundles.values())))


def load_scorer(bundle: ScorerBundle, sha256: str, task_id: str) -> Scorer:
    """The scorer class ``bundle.entries`` names for ``task_id``, its modules imported from memory;
    ``invalid_arguments`` when the bundle serves no such task or the class is no ``Scorer``."""
    target = bundle.entries.get(task_id)
    if target is None:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"the scorer bundle {sha256[:16]} serves no task {task_id} (serves: {sorted(bundle.entries)})")
    package = package_of(sha256)
    if not any(isinstance(finder, BundleImporter) and finder.package == package for finder in sys.meta_path):
        sys.meta_path.insert(0, BundleImporter(package, bundle.files))
    module, _, qualname = target.partition(":")
    if package not in sys.modules:
        # Seed a package stub so importing ``<package>.<module>`` does not run the bundle's
        # ``__init__.py``: it eager-imports every scorer and the sibling scorers' task profiles
        # are not installed on this image. Entries name ``module:Qualname`` — never init attrs.
        stub = importlib.util.module_from_spec(
            importlib.machinery.ModuleSpec(package, None, is_package=True))
        sys.modules[package] = stub
    found = getattr(importlib.import_module(f"{package}.{module}"), qualname, None)
    if not isinstance(found, type) or not issubclass(found, Scorer):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"the bundle's {target} is no Scorer class")
    return found


def evaluate_predictions(job: Mapping[str, Any], options: Mapping[str, Any], artifacts: Any,
             inputs: Path, outputs: Path) -> dict[str, Any]:
    """``evaluate_predictions``: score the Job's staged ``predictions`` (``khai/predictions@1``: one
    serialized prediction per dataset row) against ``dataset`` on ``dataset_role`` with the staged
    scorer bundle — the task's own scoring where its stack is not installed.

    ``job`` carries ``task_contract`` (``{sha256, path}``, like every Job naming a task) and
    ``scorer_bundle``; the task's contract installs (``khai.op.tasks.install``) and the bundle's
    scorer imports in memory. ``invalid_arguments`` for a bundle whose bytes differ, whose runtime
    ``requires`` this image's ``scorer_runtime`` fails, that serves no such task, or predictions
    that do not cover the dataset exactly. The result: ``metrics``, the ``measurements`` file
    (``model-predictions``, like the native evaluators save), ``scorer`` and ``task_contract``
    digests, ``protocol`` and ``provenance``.
    """
    install_task_contract({**job, "inputs_dir": str(inputs)})
    request = options.get("request") or options
    task_id = request["task"]
    task = get_task(task_id)
    contract = task.contract
    reference = job.get("scorer_bundle")
    if not isinstance(reference, Mapping):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            "evaluate_predictions needs the staged scorer bundle (job.scorer_bundle)")
    sha256 = reference["sha256"]
    staged = Path(reference.get("path") or sha256)
    bundle_path = staged if staged.is_file() else inputs / sha256
    if not bundle_path.is_file() or file_sha256(bundle_path) != sha256:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"the staged scorer bundle is not {sha256}")
    bundle = ScorerBundle.parse(json.loads(bundle_path.read_text()), "scorer bundle")
    requires = {**bundle.requires, "api": bundle.api}
    if not compatible(requires, scorer_runtime()):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"the scorer bundle needs {requires}; this image's scorer_runtime is {scorer_runtime()}")
    scorer_cls = load_scorer(bundle, sha256, task_id)
    scorer = scorer_cls(contract)

    role = request["dataset_role"]
    data = dataset_rows(artifacts, request["dataset"], role)
    rows = list(data[1].values())
    predictions_path = artifacts.path(request["predictions"])
    predictions = [
        json.loads(line) for line in predictions_path.read_text().splitlines() if line.strip()
    ]
    if len(predictions) != len(rows):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"predictions ({len(predictions)}) do not cover the dataset ({len(rows)} rows)")
    options_in = contract.options(request.get("task_options"))
    resolved = Resolved.of(job)
    directory = outputs / ".dataset"
    materialize_dataset(
        artifacts, request["dataset"],
        Placement(directory, DatasetKind(role, contract.data_format)))
    context = ScoringContext(directory, options_in, resolved)
    measurements = scorer.score_all(rows, predictions, context)
    metrics = scorer.metrics(measurements, context)
    measurements_path = outputs / "measurements.jsonl"
    outputs.mkdir(parents=True, exist_ok=True)
    measurements_path.write_text(
        "".join(json.dumps(measurement, allow_nan=False) + "\n" for measurement in measurements))
    contract_sha = (job.get("task_contract") or {}).get("sha256") or task_digest(contract.profile)
    return {
        "schema_version": 1,
        "metrics": metrics,
        "measurements": artifacts.put_file(measurements_path, ArtifactSchema.PREDICTIONS),
        "scorer": sha256,
        "task_contract": contract_sha,
        "protocol": contract.protocol,
        "provenance": {
            "dataset": request["dataset"],
            "dataset_role": role,
            "binding_digest": request.get("binding_digest"),  # the model binding under comparison
            "checkpoint": request.get("checkpoint"),          # the engine's source checkpoint
            "scorer": sha256,
            "task_contract": contract_sha,
        },
    }


def export_scorer(out: Any = None) -> dict[str, Any]:
    """``khai-op export_scorer``: this image's scorer bundle document (every declaring
    ``scoring_package`` — one today), printed or written to ``out``."""
    bundles = build_bundle()
    documents = {
        scorer_bundle_digest(bundle): bundle.model_dump(mode="json", by_alias=True)
        for bundle in bundles.values()
    }
    document = documents[next(iter(documents))] if len(documents) == 1 else documents
    text = json.dumps(document, indent=2, sort_keys=True)
    if out is not None:
        Path(out).write_text(text + "\n")
    else:
        print(text)
    return document


__all__ = [
    "build_bundle",
    "compatible",
    "evaluate_predictions",
    "export_scorer",
    "installed_digest",
    "load_scorer",
    "published_scoring",
    "scorer_runtime",
]
