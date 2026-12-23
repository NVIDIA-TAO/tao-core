# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared deployment defaults for existing CV host and worker callers.

Model experiment defaults live separately in each model plug-in's ``config_package``
(its model-configuration package and ``common`` building blocks).
``load(overrides)`` merges and validates deployment settings without starting a runtime.

A gear's own defaults are not here: they are the ``defaults.values`` of its ``gear.yaml``, which
travel in its image's describe document (``khai.core.cv.workflows.declarations``). A site
overrides one under ``gears.<gear name>.<key>`` (``GEARS``); the override is kept here as given
and applied, checked against the gear's own ``defaults.schema``, where the gear's defaults are
read (``Declarations.gear_defaults``). The keys such a value had here before it moved are refused
with the key to use instead (``_MOVED``).
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import Any, Literal, Optional

from pydantic import Field, field_validator

from khai.core.cv.schema.code import SandboxPolicy
from khai.core.cv.schema.common import Document, Fraction, Positive, PositiveFloat, Text
from khai.core.cv.schema.packs import Requirements
from khai.core.cv.vocab import Orientation

Seconds = float


class Limits(Document):
    """Caps checked at CV boundaries; each value has one definition in the common defaults."""

    candidates: Positive
    event_page: Positive
    graph_steps: Positive
    report_error_chars: Positive
    report_metrics: Positive
    top_failures: Positive


class Selection(Document):
    """The ``planner.selection`` section: Model Selection's top-K and what it ranks candidates by."""

    k: Positive
    orientation: Orientation


class Catalog(Document):
    """The ``planner.catalog`` section: what a catalog row says about a model's fit to customer data."""

    fit_evidence: Text


class Plan(Document):
    """The ``planner.plan`` section: what "already used" means for pool samples, and how many days
    an idle task plan waits for a follow-up before it closes itself (``idle_days``)."""

    reuse_identity: Text
    idle_days: int = Field(ge=0)


class BindingIdentity(Document):
    """The ``planner.bindings.identity`` section: which source files make a binding's identity digest."""

    suffixes: list[Text] = Field(min_length=1)
    excluded_dirs: list[Text]


class Bindings(Document):
    """The ``planner.bindings`` section: a binding's worker requirements when its config names none, and its
    identity.
    """

    requirements: Requirements
    identity: BindingIdentity


class Datasets(Document):
    """The ``planner.datasets`` section: the files a probe counts as images."""

    image_extensions: list[Text] = Field(min_length=1)


class PlanBudget(Document):
    """The ``planner.budget`` section: the GPU-hour budget and the maximum runtime (``wall_clock_s``, the
    plan's wall time from its start) of a plan whose request and site task defaults give none."""

    gpu_hours: PositiveFloat
    wall_clock_s: PositiveFloat


class Planner(Document):
    """The ``planner`` section: the values the host's planner and runner plan with: model selection, the
    catalog view, the pool samples' reuse identity, binding requirements and identity, dataset
    probing, and the default plan budget. The workflow a stage of a gear runs and a gear's budget
    split are not here: the
    first is the stage's own, else the gear's ``gear.yaml`` ``workflow``; the second is one of
    the gear's own defaults.
    """

    selection: Selection
    catalog: Catalog
    plan: Plan
    bindings: Bindings
    datasets: Datasets
    budget: PlanBudget


class Environment(Document):
    """The ``runner.environment`` section: the timeouts and error tail of ``khai-op check`` (self-check,
    probe).
    """

    selfcheck_timeout_s: Seconds = Field(gt=0)
    probe_timeout_s: Seconds = Field(gt=0)
    error_tail_chars: Positive


class Operations(Document):
    """The ``runner.operations`` section: the longest one model operation on a binding may run."""

    timeout_s: Seconds = Field(gt=0)


class Engine(Document):
    """The ``runner.engine`` section: the host runner's default event page, run heartbeat, worker-process
    polling and SIGTERM-to-SIGKILL grace.
    """

    event_page: Positive
    heartbeat_s: Seconds = Field(gt=0)
    process_poll_s: Seconds = Field(gt=0)
    terminate_grace_s: Seconds = Field(ge=0)
    # A parked decision's deadline before the run stops with ``decision_unanswered``.
    decision_timeout_s: Seconds = Field(gt=0)


class Runner(Document):
    """The ``runner`` section: the host runner's values: the run id when a start names none, the
    readiness checks, the model-operation timeout and the engine's paging and process handling.
    """

    default_run_id: Text
    environment: Environment
    operations: Operations
    engine: Engine


class Display(Document):
    """The ``display`` section: how numbers are shown and recorded."""

    digest_chars: Positive
    seconds_decimals: int = Field(ge=0)


class EmbeddingSpace(Document):
    """The ``packs.embedding_space`` section: a model's own space (``<model>.<name>.v<version>``)."""

    name: Text
    version: Positive


class Tolerance(Document):
    """The ``packs.scoring.tolerance`` section: how far recomputed metrics may be from the reported ones."""

    relative: float = Field(ge=0)
    absolute: float = Field(ge=0)


class Coco(Document):
    """The ``packs.scoring.coco`` section: COCO-style matching and AP. ``area_ranges``: object size bins,
    smallest first, by area upper bound in pixels; the last bin's bound may be ``null`` (unbounded: strict
    JSON has no infinity).
    """

    iou_thresholds: list[Fraction] = Field(min_length=1)
    recall_points: Positive
    area_ranges: dict[str, Optional[PositiveFloat]] = Field(min_length=1)

    @field_validator("area_ranges")
    @classmethod
    def _growing_bounds(cls, ranges: dict[str, Optional[float]]) -> dict[str, Optional[float]]:
        """Bounds grow strictly and only the last may be ``null``; ``ValueError`` otherwise."""
        *bounded, last = ranges.values()
        if None in bounded or any(a >= b for a, b in zip(bounded, [*bounded[1:], last]) if b is not None):
            raise ValueError("area_ranges grow strictly; only the last bin may be unbounded (null)")
        return ranges


class RetrievalScoring(Document):
    """The ``packs.scoring.retrieval`` section: how retrieval ranks the gallery for its searches."""

    block_scores: Positive = Field(
        description="Search x gallery scores ranked at once (8 bytes each): bounds the memory of one block."
    )


class Scoring(Document):
    """The ``packs.scoring`` section: the metric tolerance, COCO-style matching and retrieval ranking."""

    tolerance: Tolerance
    coco: Coco
    retrieval: RetrievalScoring


class Execution(Document):
    """The ``execution`` section: how often the runner polls a submitted Job and how long the Job may run."""

    poll_s: Seconds = Field(gt=0)
    timeout_s: Seconds = Field(gt=0)


class Retention(Document):
    """The ``retention`` section: how long an ended Job's folder is kept (``jobs_days``) and the
    GB (10^9 bytes) of free space the sweep keeps on top of ``min_free_gb`` (``margin_gb``)."""

    jobs_days: int = Field(ge=0)
    margin_gb: PositiveFloat


class Code(Document):
    """The ``code`` section: agent-written code (``schema.code``) — the sandbox its Jobs run in
    and how many ``automatic`` bundle runs (read-only analysis, charts) a plan may make on its own."""

    sandbox: SandboxPolicy
    automatic_runs: int = Field(ge=0)


class ContainerRoots(Document):
    """The ``packs.container.roots`` section: the absolute path of each operation-container mount
    (``container.Root``).
    """

    jobs: Text
    data: Text
    models: Text
    cache: Text
    sealed: Text


class Container(Document):
    """The ``packs.container`` section: the operation container's worker-local settings
    (``khai.core.cv.container``).
    """

    roots: ContainerRoots
    progress_every_s: Seconds = Field(gt=0)  # a job's default: at most one progress line per phase this often
    cancel_poll_s: Seconds = Field(ge=0)  # how often a running operation looks for its cancel file
    heartbeat_s: Seconds = Field(gt=0)  # how often ``khai-op idle --heartbeat`` touches its file


class Packs(Document):
    """The ``packs`` section: the worker's (khai.op) values."""

    container: Container
    module_digest_chars: Positive
    cuda_smoke_elements: Positive
    embedding_space: EmbeddingSpace
    distributions: dict[str, Text]
    scoring: Scoring


class Defaults(Document):
    """The whole ``defaults.py defaults`` (``khai.cv.defaults.v1``)."""

    schema_version: Literal[1]
    limits: Limits
    planner: Planner
    display: Display
    runner: Runner
    execution: Execution
    retention: Retention
    code: Code
    packs: Packs
    # Per module: the ``default`` method (the site's choice among the module's methods); a site's
    # ``cv_defaults`` may add each method's param overrides under ``methods.<module>.<method>``.
    # A module is a name the described images declare (``capabilities.methods``): a site's
    # override is checked against them where the site's documents are installed.
    methods: dict[Text, dict[str, Any]]
    # A site's overrides of a gear's own defaults, by gear name: ``gears.<gear name>.<key>`` replaces
    # the value of ``<key>`` in the gear's ``gear.yaml`` ``defaults.values``. Empty as shipped.
    gears: dict[str, dict[str, Any]]


GEARS = "gears"  # the section of a site's overrides of the gears' own defaults
METHODS = "methods"  # the section of a site's method choices and params overrides
# Override keys of values that moved to a gear's ``gear.yaml`` defaults: the key each has there.
_MOVED = {
    ("limits", "student_id_chars"): "student_id_chars",
    ("planner", "datasets", "embedding_roles"): "embedding_roles",
    ("planner", "deployment", "budget_splits"): "budget_splits",
}


def _merge(base: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """``base`` with ``overrides`` applied: mappings merge key by key; anything else (lists
    included) replaces.
    """
    merged = deepcopy(dict(base))
    for key, value in (overrides or {}).items():
        nested = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if nested else deepcopy(value)
    return merged


def check(value: dict[str, Any]) -> dict[str, Any]:
    """Validate a defaults document and return it: the model, then ``planner.selection.k``
    within ``limits.candidates`` and every module's methods complete and valid. ``ValueError``
    names the first problem. A ``gears`` override is checked against its gear's
    ``defaults.schema`` where the gear's documents are installed, not here.
    """
    Defaults.check(value, "khai.op defaults")
    if value["planner"]["selection"]["k"] > value["limits"]["candidates"]:
        raise ValueError("CV defaults: planner.selection.k exceeds limits.candidates")
    _check_methods(value["methods"])
    _check_method_keys(value)
    return value


def _check_methods(methods: Mapping[str, Mapping[str, Any]]) -> None:
    """Every module of ``methods`` is a mapping whose ``default``, when given, names a method and
    whose other keys give a method's params as a mapping; ``ValueError`` naming the first module
    or method that is not. tao-khai ships no module: a module's default method is its gear's
    (``gear.yaml`` ``methods``), and a site names another here or under
    ``gears.<gear name>.methods.<module>``. The modules, their methods and the params contracts
    live in the stack plug-ins (``capabilities.methods`` of ``khai-op describe``): this checks the
    shape only. Whether a module is one a described image declares is checked where the site's
    documents are installed, and a method's effective params against its described schema when
    they resolve (``resolved.method_choice``).
    """
    for module, entry in methods.items():
        default = entry.get("default") if isinstance(entry, Mapping) else None
        if not isinstance(entry, Mapping) or (
            "default" in entry and (not isinstance(default, str) or not default)
        ):
            raise ValueError(f"khai.op defaults: methods.{module}.default must name a method")
        for name, values in entry.items():
            if name != "default" and not isinstance(values, Mapping):
                raise ValueError(
                    f"khai.op defaults: methods.{module}.{name} must give params as a mapping"
                )


def _check_method_keys(value: Mapping[str, Any]) -> None:
    """A site names a module's default method under one key: ``methods.<module>.default`` or
    ``gears.<gear name>.methods.<module>``. ``ValueError`` naming both keys when it gives both
    with different methods (the same method twice is accepted).
    """
    for gear, given in value[GEARS].items():
        chosen = given.get(METHODS) if isinstance(given, Mapping) else None
        for module, name in (chosen.items() if isinstance(chosen, Mapping) else ()):
            other = (value["methods"].get(module) or {}).get("default")
            if other is not None and other != name:
                raise ValueError(
                    f"CV defaults: module {module} has two default methods:"
                    f" cv_defaults.{METHODS}.{module}.default says {other!r} and"
                    f" cv_defaults.{GEARS}.{gear}.{METHODS}.{module} says {name!r}; keep one"
                )


@lru_cache(maxsize=1)
def _shipped() -> dict[str, Any]:
    """The shipped ``defaults.py defaults``, validated once and cached (callers copy it)."""
    return check(default_values())


def load(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The khai.op defaults (a fresh copy), with ``overrides`` merged in and validated.
    ``ValueError`` for an override of a value that moved to a gear's own defaults, naming the key
    to use (``gears.<gear name>.<key>``).
    """
    if not overrides:
        return deepcopy(_shipped())
    _refuse_moved(overrides)
    return check(_merge(_shipped(), overrides))


def _given(overrides: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    """What ``overrides`` gives at ``path``; ``None`` when it gives nothing there."""
    value: Any = overrides
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _refuse_moved(overrides: Mapping[str, Any]) -> None:
    """``ValueError`` when ``overrides`` names a value that is a gear's own default now (a key
    of ``_MOVED``). The message names the key to use instead.
    """
    for path, key in _MOVED.items():
        if _given(overrides, path) is not None:
            raise ValueError(_moved(".".join(path), f"{GEARS}.<gear name>.{key}"))


def _moved(old: str, key: str) -> str:
    """The refusal of the override key ``old``, naming the ``key`` that replaces it."""
    return (
        f"CV defaults: {old} is not a value of this document: it is a gear's own default"
        f" (gear.yaml defaults). Override it under {key}"
    )


def default_values() -> dict[str, Any]:
    """Return the common CV defaults; callers may override them through load()."""
    return {
        "schema_version": 1,
        "limits": {
            "candidates": 10,
            "event_page": 1000,
            "graph_steps": 256,
            "report_error_chars": 500,
            "report_metrics": 32,
            "top_failures": 15,
        },
        "planner": {
            "selection": {"k": 3, "orientation": "metric"},
            "catalog": {
                "fit_evidence": "Registered task and annotation format support; "
                "customer-data accuracy is unmeasured."
            },
            "plan": {"reuse_identity": "sample_id", "idle_days": 14},
            "bindings": {
                "requirements": {"device": "cuda", "modules": ["torch"]},
                "identity": {
                    "suffixes": [".py", ".sh", ".json", ".yaml"],
                    "excluded_dirs": ["data", "__pycache__"],
                },
            },
            "datasets": {
                "image_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"],
            },
            # a plan's GPU-hour budget and maximum runtime (100 hours) when neither the request nor the
            # site's task defaults give them
            "budget": {"gpu_hours": 200, "wall_clock_s": 360000},
        },
        "display": {"digest_chars": 12, "seconds_decimals": 3},
        "runner": {
            "default_run_id": "default",
            "environment": {"selfcheck_timeout_s": 600, "probe_timeout_s": 120, "error_tail_chars": 500},
            "operations": {"timeout_s": 86400},
            "engine": {
                "event_page": 100,
                "heartbeat_s": 2,
                "process_poll_s": 0.1,
                "terminate_grace_s": 5,
                "decision_timeout_s": 3600,
            },
        },
        "execution": {"poll_s": 1, "timeout_s": 86400},
        "retention": {"jobs_days": 7, "margin_gb": 20},
        "code": {
            "sandbox": {"network": False, "credentials": False, "benchmark": False,
                        "time_s": 1800, "memory_mb": 16384, "gpus": 0},
            "automatic_runs": 5,
        },
        "packs": {
            "container": {
                "roots": {
                    "jobs": "/khai/jobs",
                    "data": "/khai/data",
                    "models": "/khai/models",
                    "cache": "/khai/cache",
                    "sealed": "/khai/sealed",
                },
                "progress_every_s": 10,
                "cancel_poll_s": 1,
                "heartbeat_s": 30,
            },
            "module_digest_chars": 10,
            "cuda_smoke_elements": 8,
            "embedding_space": {"name": "features", "version": 1},
            "distributions": {"PIL": "Pillow", "sklearn": "scikit-learn", "cv2": "opencv-python"},
            "scoring": {
                "tolerance": {"relative": 1e-09, "absolute": 1e-12},
                "coco": {
                    "iou_thresholds": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                    "recall_points": 101,
                    "area_ranges": {"small": 1024, "medium": 9216, "large": None},
                },
                "retrieval": {"block_scores": 8_388_608},
            },
        },
        "methods": {},
        "gears": {},
    }
