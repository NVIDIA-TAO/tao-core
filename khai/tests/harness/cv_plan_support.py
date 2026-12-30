# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An approved CV plan and a site, for the tests of the CV step cards and workflow files.

The model, its methods, the CV defaults, the step cards and the images are the ones that KHAI ships. Only the
folders, the start checkpoint and the addresses of the servers are made up.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from skill_support import KHAIS_CODE
from workflow_support import RTX, worker

from khai.core.cv.defaults import load, with_methods
from khai.core.cv.kpi import SYSTEM_TASK
from khai.core.cv.vocab import ArtifactSchema, Method
from khai.core.errors import ValidationError
from khai.core.workflow.cards import GATEWAY_SANDBOX
from khai.harness.cv.context import VLM_GAP_METHODS
from khai.harness.cv.formats import EVALUATION
from khai.harness.cv.jobs import pin_gpus
from khai.harness.cv.kit import CvKit
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.registries.models import BindingRequest, ModelBinding, ModelRegistry, catalog_specs
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.compile import Approved, Compiled, Offer, compile_workflow
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.services import Service, Services
from khai.harness.workflow.skills import SkillFolders

MODEL, PLAN_ID = "siglip2-pas", "plan-7f3a91"
ROLES = ("proxy", "mining_pool", "benchmark")
START = {"uri": "file:///models/start.pth", "sha256": "b" * 64, "schema": ArtifactSchema.CHECKPOINT.value}
METRIC = "retrieval_map"
SKILLS = SkillFolders(SKILLS_ROOT)
CARDS = SKILLS.cards()
DEFT_SKILLS = frozenset(card.skill for card in CARDS.values())
# The ready files: ``data-gear``, ``hpo-gear`` and ``model-gear`` are the ones at the top of these skills
FILES = {skill: SKILLS_ROOT / skill / "workflow.yaml" for skill in ("data-gear", "hpo-gear", "model-gear")}
FILES |= {path.stem: path for skill in FILES for path in SKILLS_ROOT.glob(f"{skill}/workflows/*.yaml")}
SITE_CONFIG = Path(__file__).resolve().parents[2] / "apps" / "config" / "khai-cv.json"
IMAGES = {name: url for master in SKILLS.masters().values() for name, url in master.images.items()}
SERVERS = {
    VISION_MODEL: Service("http://vision.example/v1", "a-vision-model", "VISION_KEY"),
    IMAGE_GENERATOR: Service("http://draw.example/v1", "an-image-model", "DRAW_KEY"),
    IMAGE_CHECKER: Service("http://check.example/v1", "a-checking-model", "CHECK_KEY"),
}


def default_models() -> ModelRegistry:
    """The models that KHAI ships, and the made-up ones of the tests."""
    return ModelRegistry(catalog_specs(), defaults=load())


def endpoint(name: str) -> dict[str, str]:
    """A server of the site as the params of a method name it."""
    server = SERVERS[name]
    return {"model": server.model, "base_url": server.url, "api_key_env": server.key}


def methods(
    gap_analysis: str = "task_metrics",
    generates: bool = False,
    *,
    vocab_dir: Path = Path("/data/proxy"),
    models: Path = Path("/models"),
    **changes: Any,
) -> dict[str, Any]:
    """The methods of a plan, with only the params that the plan itself says. ``generates``: it makes new
    images, with the vocabulary in ``vocab_dir`` and the person detector in ``models``."""
    chosen: dict[str, Any] = {
        "mining": {"name": "knn_embedding", "params": {}},
        "gap_analysis": {"name": gap_analysis, "params": {}},
    }
    if gap_analysis in VLM_GAP_METHODS:
        chosen["gap_analysis"]["params"] = endpoint(VISION_MODEL)
    if generates:
        params = {
            "vocab_dir": str(vocab_dir),
            "generator": endpoint(IMAGE_GENERATOR),
            "verifier": endpoint(IMAGE_CHECKER),
            "vlm": endpoint(VISION_MODEL),
            "detector": str(models / "people.pth"),
            "count": 2,
        }
        chosen["synthetic"] = {"name": Method.ZIMAGE_T2I_V2.value, "params": params}
    return {**chosen, **changes}


def copy_methods(*precisions: str, **changes: Any) -> dict[str, Any]:
    """The methods of a Model Gear that may make a copy at each of these precisions."""
    quantize = [{"name": f"ptq_{precision}", "params": {}} for precision in precisions]
    measured = {
        "compile": {"name": "tensorrt", "params": {}},
        "measure": {"name": "trt_latency", "params": {}},
    }
    return {"quantize": quantize, **measured, **changes}


@dataclass(frozen=True)
class CvPlan:
    """An approved plan with its kit, and the site that it runs on."""

    approved: Approved
    methods: Mapping[str, Any]
    binding: ModelBinding
    models: ModelRegistry
    offer: Offer
    defaults: Mapping[str, Any]
    narrows: Mapping[str, Any] = field(default_factory=dict)
    services: Services = field(default_factory=lambda: Services(SERVERS))

    @property
    def kit(self) -> CvKit:
        """The kit of the plan."""
        return CvKit(self.defaults, self.binding, self.methods, **self.narrows)

    @property
    def complete_defaults(self) -> dict[str, Any]:
        """The CV defaults with the plan's methods on top: what a Job of the plan decides with."""
        return with_methods(self.defaults, self.methods)

    def compile(self, document: Mapping[str, Any]) -> Compiled:
        """``document`` compiled for the plan."""
        return compile_workflow(document, self.approved, self.offer, self.kit)

    def problems(self, document: Mapping[str, Any]) -> list[str]:
        """What the compile step finds wrong with ``document``."""
        with pytest.raises(ValidationError) as refused:
            self.compile(document)
        assert refused.value.code == "invalid_workflow_file", refused.value
        return list(refused.value.detail["problems"])


def cv_plan(
    *,
    chosen: Mapping[str, Any] | None = None,
    roles: tuple[str, ...] = ROLES,
    gpus: int = 1,
    config: Mapping[str, Any] | None = None,
    offer: Mapping[str, Any] | None = None,
    values: Mapping[str, Any] | None = None,
    narrows: Mapping[str, Any] | None = None,
    **changes: Any,
) -> CvPlan:
    """A Data Gear plan. ``chosen``: its methods (``methods``); ``roles``: the folders that it has; ``config``
    changes the model's settings, ``offer`` the site, ``values`` single plan values, ``narrows`` what the plan
    leaves out of the usual work (``CvKit``) and ``changes`` anything else of what is approved."""
    models, defaults = default_models(), load()
    chosen = methods() if chosen is None else chosen
    binding = models.bind(BindingRequest(MODEL))
    binding = models.bind(BindingRequest(MODEL, config=pin_gpus({**binding.config, **(config or {})}, gpus)))
    objective = {"task": binding.profile, "metric": METRIC, "direction": "maximize", "target": 0.85}
    given = {
        "model": MODEL,
        "task": binding.spec.analyzer.rsplit(".", 1)[1],
        "data_format": binding.format,
        "start_checkpoint": START,
        "data": {role: f"/data/{role}" for role in roles},
        "target": {"objectives": [objective]},
        "methods": {
            module: one["name"] if isinstance(one, Mapping) else [each["name"] for each in one]
            for module, one in chosen.items()
        },
        "rounds": 2,
        "epochs": 1,
        "patience": 1,
    }
    approved = Approved(
        plan_id=PLAN_ID,
        gear="data",
        values={**given, **(values or {})},
        kinds={"start_checkpoint": START["schema"], **{f"data.{role}": "folder" for role in roles}},
        skills=DEFT_SKILLS,
        gpus=gpus,
        rounds="rounds",
    )
    site = Offer(
        cards=CARDS,
        fingerprint=SKILLS.fingerprint,
        images=IMAGES,
        servers=frozenset(SERVERS),
        code_problem=KHAIS_CODE.problem,
        sandboxes=frozenset({GATEWAY_SANDBOX}),
        workers=(worker("w1", *[RTX] * gpus),),
    )
    return CvPlan(
        replace(approved, **changes),
        chosen,
        binding,
        models,
        replace(site, **(offer or {})),
        defaults,
        narrows or {},
    )


def copy_plan(
    *precisions: str,
    limits: tuple[Mapping[str, Any], ...] = (),
    deployment: Mapping[str, Any] | None = None,
    chosen: Mapping[str, Any] | None = None,
    values: Mapping[str, Any] | None = None,
    **changes: Any,
) -> CvPlan:
    """The plan of a Model Gear that comes after the gear ``data`` (``cv_plan`` says what else can be
    changed). ``limits``: what its engines have to keep, such as ``at_most("latency_ms", 5)``."""
    precisions = precisions or ("fp16", "int8")
    given = {
        "precisions": list(precisions),
        "max_precisions": len(precisions),
        "limits": list(limits),
        "deployment": {
            "device": "rtx-pro-6000",
            "runtime": "trt",
            "batch": None,
            "gpu_type": "RTX PRO 6000",
            **(deployment or {}),
        },
    }
    options = {
        "gear": "model",
        "rounds": "max_precisions",
        "gears": {"data": {"best": EVALUATION}},
        "narrows": {"copied": "${gears.data.best.checkpoint}"},
        "chosen": copy_methods(*precisions) if chosen is None else chosen,
    }
    return cv_plan(values={**given, **(values or {})}, **{**options, **changes})


def at_most(metric: str, limit: float) -> dict[str, Any]:
    """A limit on something that is measured of an engine."""
    return {"task": SYSTEM_TASK, "metric": metric, "max": limit}


def workflow_file(name: str = "data-gear", *without: str) -> dict[str, Any]:
    """A workflow file that KHAI ships (``FILES``; ``data-gear`` is the whole loop), to be changed.
    ``without``: the steps that a plan has no use for, such as ``benchmark`` for a plan without a test set;
    the lines that read them go as well."""
    path = FILES[name]
    document = read_yaml(path.read_text(), path.name)
    if "benchmark" in without:
        document.pop("final", None)
    drop(document, *without)
    return document


def step_lists(document: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """The lists of steps of a file: the main one, the one of its loop and the one under ``final``."""
    loops = [step["loop"]["steps"] for step in document["steps"] if "loop" in step]
    return [document["steps"], *loops, document.get("final", [])]


def inner(document: Mapping[str, Any], id: str) -> dict[str, Any]:
    """The step with this id, anywhere in a workflow file or in a compiled one (there a step of the loop also
    has the loop's name: ``rounds.mine``)."""
    return next(step for steps in step_lists(document) for step in steps if step["id"].split(".")[-1] == id)


def drop(document: Mapping[str, Any], *ids: str) -> None:
    """Take steps out of a workflow file, and the lines of other steps that read them."""

    def stays(value: Any) -> bool:
        return not any(f"steps.{id}." in str(value) for id in ids)

    for steps in step_lists(document):
        steps[:] = [step for step in steps if step["id"] not in ids]
        for step, block in ((step, block) for step in steps for block in ("inputs", "with") if block in step):
            left = {name: value for name, value in step[block].items() if stays(value)}
            if left or block == "inputs":
                step[block] = left
            else:
                del step[block]


__all__ = [
    "CARDS",
    "CvPlan",
    "FILES",
    "IMAGES",
    "METRIC",
    "MODEL",
    "PLAN_ID",
    "ROLES",
    "SERVERS",
    "SKILLS",
    "START",
    "at_most",
    "copy_methods",
    "copy_plan",
    "cv_plan",
    "drop",
    "endpoint",
    "inner",
    "methods",
    "step_lists",
    "workflow_file",
]
