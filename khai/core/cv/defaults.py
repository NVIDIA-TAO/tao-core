# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared deployment defaults for existing CV host and worker callers.

Model experiment defaults live separately in the built-in model configurations
(``config/models/`` and their ``config/common/`` building blocks).
``load(overrides)`` merges and validates deployment settings without starting a runtime.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import Field, field_validator

from khai.core.cv.schema.common import Count, Document, Fraction, Positive, PositiveFloat, Text
from khai.core.cv.schema.methods import PARAMS, params_model
from khai.core.cv.schema.packs import Requirements
from khai.core.cv.vocab import (
    Gear,
    HpoMethod,
    Module,
    Orientation,
    QuantizedPrecision,
)

# Read workflow identities only when validating a supplied configuration.
MAX_TRIALS = 50  # of a search for better training settings
WORKFLOWS = Path(__file__).resolve().parent / "workflows"
Seconds = float
# The PAS failure groups (gap analysis slices, ``attribute=value``) the ``pas-sdg`` run can make: its
# planner's slots A (top outer type, dress), A+ (beige top), B (grey or beige bottom), C (shoe colour,
# sandals) and D (one-colour bags and backpacks, black glasses and hats). A round generates only for these.
_SDG_COLORS = (
    "beige", "black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow"
)
SDG_GROUPS = [
    *(
        f"top outer type={value}"
        for value in (
            "camisole", "cropped jacket", "hoodie", "knee length coat", "robe",
            "shirt", "sweater", "t shirt", "vest",
        )
    ),
    "bottom type=dress",
    "top outer color=beige",
    "bottom color=grey",
    "bottom color=beige",
    "shoe type=sandals",
    *(f"shoe color={value}" for value in ("grey", "beige", "white", "brown", "green", "black")),
    *(f"accessory={color} {kind}" for color in _SDG_COLORS for kind in ("bag", "backpack")),
    "accessory=black glasses",
    "accessory=black hat",
]


class Limits(Document):
    """Caps checked at CV boundaries; each value has one definition in the common defaults."""

    candidates: Positive
    # the largest GPU-hour budget (GPUs x hours) and maximum runtime (seconds) a plan may be given
    max_gpu_hours: PositiveFloat
    max_wall_clock_s: PositiveFloat


class Selection(Document):
    """The ``planner.selection`` section: Model Selection's top-K and what it ranks candidates by."""

    k: Positive
    orientation: Orientation


class Catalog(Document):
    """The ``planner.catalog`` section: what a catalog row says about a model's fit to customer data."""

    fit_evidence: Text


class Plan(Document):
    """The ``planner.plan`` section: the selection policy, what "already used" means for pool samples, and
    the GPU hours of a plan's one sealed benchmark scoring (``final_benchmark_gpu_hours``: its own
    allowance, apart from the plan's budget, so a plan its budget stopped is still scored)."""

    selection_policy: Text
    reuse_identity: Text
    final_benchmark_gpu_hours: PositiveFloat = 1.0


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


class GearWorkflows(Document):
    """The ``planner.workflows`` section: the workflow a revision of each gear runs (the checker's branch
    picks the gear).
    """

    data_gear: Text
    model_gear: Text
    hpo_gear: Text


class PlanBudget(Document):
    """The ``planner.budget`` section: the GPU-hour budget and the maximum runtime (``wall_clock_s``, the
    plan's wall time from its start) of a plan whose request and site task defaults give none."""

    gpu_hours: PositiveFloat
    wall_clock_s: PositiveFloat


class HpoPlan(Document):
    """The ``planner.gears.hpo`` section: the search for better training settings of a plan whose request asks
    for one and does not say these values (the questions of the skill ``hpo-gear``). ``grid_points``: how many
    values a grid has for each range. ``sample_attempts``: how many draws in a row may be nothing new."""

    trials: int = Field(8, ge=1, le=MAX_TRIALS)
    method: HpoMethod = HpoMethod.RANDOM
    seed: Count = 0
    default_first: bool = True
    grid_points: int = Field(3, ge=2, le=1000)
    sample_attempts: int = Field(20, ge=1, le=100)


class ModelPlan(Document):
    """The ``planner.gears.model`` section: the small copies of a plan that does not say their
    ``precisions`` (the questions of the skill ``model-gear``)."""

    precisions: list[QuantizedPrecision] = Field(
        [QuantizedPrecision.FP16, QuantizedPrecision.INT8], min_length=1
    )


class ExtraGears(Document):
    """The ``planner.gears`` section: the gears that a plan may have besides its ``workflow``."""

    hpo: HpoPlan = HpoPlan()
    model: ModelPlan = ModelPlan()


class Planner(Document):
    """The ``planner`` section: the values that plans are made with: model selection, the
    catalog view, the plan's selection policy, binding requirements and identity, dataset probing, each
    gear's workflow, the default plan budget, and the extra gears of a plan.
    """

    selection: Selection
    catalog: Catalog
    plan: Plan
    bindings: Bindings
    datasets: Datasets
    workflows: GearWorkflows
    budget: PlanBudget
    gears: ExtraGears = ExtraGears()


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


class Runner(Document):
    """The ``runner`` section: the readiness checks and the model-operation timeout."""

    environment: Environment
    operations: Operations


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
    runner: Runner
    packs: Packs
    # Per gear module: ``default`` + each method's params (checked in ``check``)
    methods: dict[Module, dict[str, Any]]


def _merge(base: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """``base`` with ``overrides`` applied: mappings merge key by key; anything else (lists included)
    replaces."""
    merged = deepcopy(dict(base))
    for key, value in (overrides or {}).items():
        nested = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if nested else deepcopy(value)
    return merged


def check(value: dict[str, Any]) -> dict[str, Any]:
    """Validate a defaults document and return it: the model, ``planner.selection.k`` within
    ``limits.candidates``, the default plan budget (``planner.budget``) within ``limits.max_gpu_hours`` and
    ``limits.max_wall_clock_s``, every module's methods complete and valid, and each gear naming a predefined
    workflow. ``ValueError`` names the first problem.
    """
    Defaults.check(value, "khai.op defaults")
    if value["planner"]["selection"]["k"] > value["limits"]["candidates"]:
        raise ValueError("CV defaults: planner.selection.k exceeds limits.candidates")
    budget, limits = value["planner"]["budget"], value["limits"]
    if budget["gpu_hours"] > limits["max_gpu_hours"]:
        raise ValueError("CV defaults: planner.budget.gpu_hours exceeds limits.max_gpu_hours")
    if budget["wall_clock_s"] > limits["max_wall_clock_s"]:
        raise ValueError("CV defaults: planner.budget.wall_clock_s exceeds limits.max_wall_clock_s")
    _check_methods(value["methods"])
    _check_workflow_names(value["planner"])
    return value


def _check_workflow_names(planner: Mapping[str, Any]) -> None:
    """Each gear names a predefined workflow of that gear (its folder is the gear); ``ValueError`` naming
    the unknown or mismatched ones.
    """
    known = {
        yaml.safe_load(path.read_text())["id"]: path.parent.name
        for gear in ("common", *Gear.values())
        for path in WORKFLOWS.glob(f"{gear}/*.yaml")
    }
    for gear, name in planner["workflows"].items():
        if name is None:
            continue
        if name not in known:
            raise ValueError(
                f"khai.op defaults: unknown workflow {name!r}; predefined: {sorted(known)}"
            )
        if known[name] != gear:
            raise ValueError(f"khai.op defaults: workflow {name!r} is not a {gear} workflow")


def _check_methods(methods: Mapping[str, Mapping[str, Any]]) -> None:
    """Every module has a known ``default`` method and values for exactly the methods khai.core knows, each
    valid; ``ValueError`` naming the first module or method that is not.
    """
    for module, known in PARAMS.items():
        entry = dict(methods.get(module.value, {}))
        default = entry.pop("default", None)
        if default not in known:
            raise ValueError(
                f"khai.op defaults: methods.{module.value}.default must be one of {sorted(known)}"
            )
        if set(entry) != set(known):
            raise ValueError(
                f"khai.op defaults: methods.{module.value} must give params for exactly {sorted(known)}"
            )
        for name, values in entry.items():
            known[name].check(values, f"khai.op defaults: methods.{module.value}.{name}")


@lru_cache(maxsize=1)
def _shipped() -> dict[str, Any]:
    """The shipped ``defaults.py defaults``, validated once and cached (callers copy it)."""
    return check(default_values())


def load(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The khai.op defaults (a fresh copy), with ``overrides`` merged in and validated."""
    return check(_merge(_shipped(), overrides)) if overrides else deepcopy(_shipped())


def default_method(module: Module | str, overrides: Mapping[str, Any] | None = None) -> str:
    """The method a module uses when the plan names none."""
    return load(overrides)["methods"][Module(module).value]["default"]


def method_params(module: Module | str, name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Method ``name``'s params: its shipped deployment defaults values with ``params`` (a request's
    ``MethodSpec.params``) on top, validated against its khai.core model; ``ValueError`` for a method
    khai.core doesn't know or for invalid params.
    """
    model = params_model(module, name)
    if model is None:
        raise ValueError(
            f"No params contract for method {name!r} of module {Module(module).value}"
            " (khai.core.cv.schema.methods)"
        )
    base = load()["methods"][Module(module).value][name]
    merged = _merge(base, _with_floor(base, params))
    return model.check(merged, f"params of {Module(module).value}.{name}")


def _with_floor(base: Mapping[str, Any], params: Mapping[str, Any] | None) -> dict[str, Any]:
    """``params`` with a requested ``min_similarity`` below ``base``'s ``hard_min_similarity`` lowering that
    floor too, unless the request sets the floor itself."""
    params = dict(params or {})
    requested = params.get("min_similarity")
    if isinstance(requested, (int, float)) and "hard_min_similarity" in base:
        params.setdefault("hard_min_similarity", min(requested, base["hard_min_similarity"]))
    return params


def with_methods(defaults: Mapping[str, Any], methods: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``defaults`` with each of ``methods`` (``{module: {name, params}}``: a request's choices) as its
    module's method, its params over the method's own, validated; what a run's steps and Jobs resolve
    their decision values from."""
    overrides = {
        "methods": {
            Module(module).value: {
                "default": spec["name"],
                spec["name"]: _with_floor(
                    defaults["methods"][Module(module).value].get(spec["name"], {}), spec.get("params")
                ),
            }
            for module, spec in methods.items()
        }
    }
    return check(_merge(defaults, overrides)) if methods else deepcopy(dict(defaults))


def default_values() -> dict[str, Any]:
    """Return the common CV defaults; callers may override them through load()."""
    return {
        "schema_version": 1,
        "limits": {
            "candidates": 10,
            # a plan's largest GPU-hour budget (GPUs x hours) and maximum runtime (30 days); a request
            # above either is refused
            "max_gpu_hours": 10000,
            "max_wall_clock_s": 2592000,
        },
        "planner": {
            "selection": {"k": 3, "orientation": "metric"},
            "catalog": {
                "fit_evidence": "Registered task and annotation format support; "
                "customer-data accuracy is unmeasured."
            },
            "plan": {
                "selection_policy": "best_proxy_then_one_final_benchmark",
                "reuse_identity": "sample_id",
                "final_benchmark_gpu_hours": 1.0,
            },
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
            "workflows": {"data_gear": "deft_mining", "model_gear": "compress", "hpo_gear": "hpo"},
            # a plan's GPU-hour budget and maximum runtime (100 hours) when neither the request nor the
            # site's task defaults give them
            "budget": {"gpu_hours": 200, "wall_clock_s": 360000},
            "gears": {
                "hpo": {
                    "trials": 8,
                    "method": "random",
                    "seed": 0,
                    "default_first": True,
                    "grid_points": 3,
                    "sample_attempts": 20,
                },
                "model": {"precisions": ["fp16", "int8"]},
            },
        },
        "runner": {
            "environment": {"selfcheck_timeout_s": 600, "probe_timeout_s": 120, "error_tail_chars": 500},
            "operations": {"timeout_s": 86400},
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
        "methods": {
            "gap_analysis": {
                "default": "task_metrics",
                "task_metrics": {"minimum_support": 1, "hardness_threshold": 0.0},
                "astra_attribute": {
                    "selection": "budget",
                    "minimum_support": 20,
                    "weak_group_count": 4,
                    "target_rows": 4096,
                    "rows_per_group": 256,
                    "candidate_groups": 30,
                    "samples_per_group": 20,
                    "min_confirm": 0.2,
                    "prior_strength": 5.0,
                    "attribute_prior_strength": 0.0,
                    "max_groups_per_attribute": 0,
                    "excluded_attributes": [],
                    "verify": True,
                    "max_calls": 800,
                    "workers": 8,
                    "model": "azure/openai/gpt-6-astra",
                    "base_url": "https://inference-api.nvidia.com/v1",
                    "api_key_env": "NVIDIA_API_KEY",
                    "max_output_tokens": 1024,
                    "advice_max_output_tokens": 6000,  # 1024 truncated the answer for 31 causes: none was usable
                    "timeout_s": 180.0,
                    "image_side": 512,
                },
                "astra_discover": {
                    "samples": 300,  # about +-5% on a type's share (the gap skill's PAS runs used 1200)
                    "min_types": 4,
                    "max_types": 12,
                    "assign_batch": 40,
                    "max_labels_in_consolidate": 400,
                    "examples_per_type": 3,
                    "rows_per_type": 256,
                    "task_groups_per_type": 3,
                    "label_share_for_review": 0.35,
                    "unclear_share": 0.35,
                    "show_label_hints": False,
                    "seed": "astra-discover",
                    "workers": 8,
                    "model": "azure/openai/gpt-6-astra",
                    "base_url": "https://inference-api.nvidia.com/v1",
                    "api_key_env": "NVIDIA_API_KEY",
                    "max_output_tokens": 1024,
                    "text_max_output_tokens": 16000,  # 1024 left a reasoning model no room for the answer
                    "advice_max_output_tokens": 6000,
                    "timeout_s": 180.0,
                    "image_side": 512,
                },
                "deterministic_v2": {"gap_fraction": 0.25, "max_gap_queries": 10000, "evidence_depth": 20},
            },
            "mining": {
                "default": "knn_embedding",
                "hybrid_mining": {
                    "max_samples": None,  # no limit: retrieval only (exploration needs a budget)
                    "neighbors_per_query": 25,
                    "candidate_multiplier": 10,
                    "min_similarity": 0.8,
                    "hard_min_similarity": 0.6,
                    "similarity_step": 0.05,
                    "duplicate_similarity": 0.995,
                    "exploration_fraction": 0.0,  # > 0 needs the model config's prompt bank
                    "diversity_weight": 0.2,
                    "chunk_size": 256,
                },
                "knn_embedding": {
                    "top_k": 25,
                    "max_samples": None,  # no limit
                    "similarity_threshold": -1.0,  # no cutoff: the top_k nearest per query (cosine is >= -1)
                    "chunk_size": 512,
                },
                "deterministic_v2": {"neighbors_per_query": 25, "max_samples": None},
            },
            "auto_labeling": {"default": "model_pseudo_label", "model_pseudo_label": {"min_confidence": 0.5}},
            "synthetic": {
                "default": "copy_paste",
                "copy_paste": {"objects_per_image": 3},
                "zimage_t2i_v2": {
                    "domain_config": "skills/pas-sdg/configs/domains/nv_pas_cctv.json",
                    "milestone": 500,
                    "count": 100,
                    "candidates": 500,  # a pilot run: it stops after this many candidates
                    "seed": 20261203,
                    "exclude": [],
                    "groups": SDG_GROUPS,
                    "generator": None,  # /model sdg
                    "verifier": None,  # /model sdg
                    # NVIDIA TAO PeopleNet (ONNX, CPU): the host fetches it into the models store for a
                    # plan that generates and passes the file's path
                    "detector": {
                        "source": "ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4",
                        "file": "resnet34_peoplenet_int8.onnx",
                    },
                    "vlm": None,  # the DEFT profile (/model deft vlm)
                },
            },
            "augment": {
                "default": "guided_augment",
                "guided_augment": {
                    "policy": "fix",
                    "seed": 1,
                    "workers": 16,
                    "verify": "endpoint",
                    "vary_person": True,
                    "outfit_from_pool": True,
                    "garment_cues": True,
                    "min_pool_height": 120,
                    "min_color_share": 0.01,
                    "max_targets": 5,
                    "samples_per_target": 200,
                    "max_samples_per_target": 20000,
                    "edit_urls": [],
                    "generate_urls": [],
                    "verify_urls": [],
                    "allowed_hosts": [],
                    "edit_token_env": "DATAGEN_EDIT_TOKEN",
                    "generate_token_env": "DATAGEN_GENERATE_TOKEN",
                    "verify_token_env": "DATAGEN_VERIFY_TOKEN",
                    "allow_image_egress": False,
                    "generate_steps": 9,
                    "generate_guidance": 0.0,
                    "generate_size": "576x1024",
                    "timeout_s": 900.0,
                    "retries": 3,
                },
            },
            "verify": {"default": "vlm_verify", "vlm_verify": {}},
            "nas": {
                "default": "catalog_variant",
                "catalog_variant": {},
                "weight_sharing": {},
                "agentic_edit": {},
            },
            "distill": {"default": "logit_kd", "logit_kd": {"temperature": 4.0, "kd_weight": 0.5}},
            "quantize": {
                "default": "ptq_int8",
                "ptq_fp16": {"keep_fp32": []},
                "ptq_int8": {
                    "calibration_samples": 512,
                    "algorithm": "max",
                    "include": [],
                    "exclude": [],
                    "per_channel_weights": True,
                    "other_precision": "fp16",
                    "keep_fp32": [],
                },
                "mixed_precision": {
                    "calibration_samples": 512,
                    "algorithm": "max",
                    "include": [],
                    "exclude": [],
                    "per_channel_weights": True,
                    "other_precision": "fp16",
                    "keep_fp32": [],
                    "keep_fp16": [],
                    "sensitive_layers": 4,
                },
                "qkd": {},
            },
            "compile": {
                "default": "tensorrt",
                "tensorrt": {
                    "workspace_mb": 8192,
                    "optimization_level": 3,
                    "batch": {"min": 1, "opt": 8, "max": 32},
                    "hardware_compatibility": "none",
                    "timing_cache": True,
                    "strict_precision": True,
                },
            },
            "measure": {
                "default": "trt_latency",
                "local_gpu": {"warmup_runs": 10, "timed_runs": 100},
                "trt_latency": {
                    "warmup_runs": 10, "timed_runs": 100, "batch": 1, "use_samples": False, "combine": "sum",
                    "cuda_graph": True,
                },
                "trt_accuracy": {"batch": 32},
            },
            "run_engine": {
                "default": "tensorrt",
                "tensorrt": {"warmup_runs": 3},
            },
            "build_plugin": {
                "default": "nvcc",
                "nvcc": {"cxx_standard": "c++17", "optimization_level": 3, "timeout_s": 600},
            },
            "profile_engine": {
                "default": "nsys",
                "nsys": {"warmup_runs": 20, "profiled_runs": 50, "batch": 1, "top_layers": 20, "timeout_s": 600},
            },
            "profile_kernels": {
                "default": "ncu",
                "ncu": {
                    "sections": ["SpeedOfLight", "Occupancy"], "batch": 1, "busy_percent": 60, "idle_percent": 40,
                    "timeout_s": 600,
                },
            },
        },
    }
