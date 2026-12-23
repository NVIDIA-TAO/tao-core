# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the CV planner and runner suites (``khai.harness.cv``).

Jobs run through ComputeController, as in production (``compute_jobs``): a worker on this machine runs
``khai-op run`` in a compute Project of ``KHAI_TEST_CV_IMAGE``, with the fixture folder as the data
store. This process never imports the operation package and never starts a process for a Job; suites
that need real Jobs skip when ``KHAI_TEST_CV_IMAGE`` is unset.

The fake Mask Grounding DINO pack keeps the real manifest (from khai.core's catalog), the khai-op runner
and the referring task (data format, scoring, gap analysis); only the network is a CPU double, run inside
the Job's container. A checkpoint is JSON: ``generation`` 0 predicts a single pixel (IoU 0 on every
fixture annotation); each training run bumps the generation, and a trained checkpoint predicts the
annotation exactly (IoU 1) unless ``learns`` is false. Dataset snapshots are Jobs too
(``DatasetOperations.snapshot``).
"""

import json
from pathlib import Path

from compute_jobs import compute_site, require_compute

from khai.core.cv.container import Stage
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.payloads import REQUEST_TYPE
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    load_workflow,
)
from khai.harness.cv.runner import Runner, default_registry, register_model
from khai.harness.cv.runner.engine import RunnerOptions
from khai.harness.cv.runner.operations import (
    DatasetOperations,
    OperationClient,
    OperationScope,
    RevisionOperations,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders

SIMPLE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "value"],
    "properties": {"schema_version": {"const": 1}, "value": {"type": "integer"}},
}
POLICY = {"embedding_space": "fixture-v1", "top_k": 2, "max_samples": 1, "similarity_threshold": 0.9}
# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}
TEST_PLAN, TEST_REVISION = "plan_test", 1
PLANNER_PLAN, PLANNER_REVISION = "planner", 1  # planning Jobs made before a plan exists
# Local Jobs answer in milliseconds: poll often.
# Local Jobs run in one image (KHAI_TEST_CV_IMAGE, the PyTorch stack): a deployment check times the checkpoint
# there with the model stack's measure.local_gpu, not the deploy image's engine methods (the shipped default).
LOCAL_OVERRIDES = {
    "execution": {"poll_s": 0.02},
    "runner": {"engine": {"process_poll_s": 0.02}},
}
# The predefined deft loop without the routing paths not built yet (augment, generate, auto_label,
# verify): the mining path only. A custom workflow, so it runs through the same compile / checksum path
# as any user's own.
MINING_DEFT = {
    "id": "mining_deft_fixture",
    "version": 2,
    "title": "DEFT loop, mining path (test fixture)",
    "description": "deft without the unbuilt paths",
    "settings": {
        "iterations": {"type": "integer", "minimum": 1, "maximum": 20, "default": 1},
        "epochs": {"type": "integer", "minimum": 1, "maximum": 100},
        "embedding_space": {"type": "text"},
        "deployment": {"$type": "deployment"},
        "routed_kinds": {"$type": "texts"},
    },
    "baseline": [
        {"step": "evaluate", "id": "baseline", "role": "proxy", "stop_at_kpi": False},
        {"step": "check", "id": "baseline_check", "deployment": {"$setting": "deployment"}},
    ],
    "round": [
        {"step": "check_pool", "id": "reuse", "pool": "mining_pool"},
        {"step": "predict", "role": "proxy"},
        {"step": "analyze", "id": "gap"},
        {
            "step": "route",
            "routed_kinds": {"$setting": "routed_kinds"},
        },
        {
            "step": "mine",
            "id": "select",
            "pool": "mining_pool",
            "query": "proxy",
            "heldout": ["benchmark"],
        },
        {
            "step": "train",
            "of": "start",  # as deft_mining: every round trains the starting weights
            "data": "selection",
            "pool": "mining_pool",
            "validate_on": "proxy",
            "epochs": {"$setting": "epochs"},
        },
        {"step": "evaluate", "of": "candidate", "role": "proxy", "stop_at_kpi": False},
        {"step": "keep_best", "id": "best"},
        {"step": "check", "deployment": {"$setting": "deployment"}},
    ],
    "rounds": {"$setting": "iterations"},
}
# Evaluate a checkpoint, then measure it where it deploys (``checkpoint_measure``: the worker's
# explicit measure.local_gpu).
MEASURED_EVAL = {
    "id": "measured_eval",
    "version": 1,
    "title": "Evaluate and measure",
    "description": "evaluate, then time on the worker",
    "settings": {"deployment": {"$type": "deployment"}},
    "required_settings": ["deployment"],
    "baseline": [{"step": "evaluate", "id": "baseline", "role": "proxy", "stop_at_kpi": False}],
    "round": [],
    "rounds": 0,
    "final": [{"step": "checkpoint_measure", "id": "latency", "deployment": {"$setting": "deployment"}}],
}


def mining_workflows():
    """The predefined workflows plus ``MINING_DEFT``."""
    predefined = default_workflows()
    return WorkflowRegistry(
        [*(predefined.get(key) for key in predefined.ids()), load_workflow(MINING_DEFT)]
    )


def local_defaults():
    """The CV defaults for local Jobs (``LOCAL_OVERRIDES``)."""
    return load_defaults(LOCAL_OVERRIDES)


def revision_operations(providers: WorkspaceProviders, compute, identity):
    """The runner's Jobs for one plan revision ``identity`` (``(plan_id, revision)``) over
    ``providers``' cache."""
    return RevisionOperations(OperationClient(compute, providers, local_defaults()), *identity)


def planner_datasets(providers: WorkspaceProviders, compute):
    """The planner's dataset services (stage ``planning``) over ``providers``' cache."""
    defaults = local_defaults()
    scope = OperationScope(
        PLANNER_PLAN, PLANNER_REVISION, defaults["runner"]["default_run_id"], Stage.PLANNING
    )
    return DatasetOperations(OperationClient(compute, providers, defaults), scope)


def deft_runner(registry, root):
    """A Runner on local providers under ``root`` whose Jobs run through ComputeController, the fixture
    folder (``root``'s parent) as the data store."""
    providers = WorkspaceProviders(root, defaults=local_defaults())
    compute = compute_site(Path(root).parent)
    return Runner(
        registry,
        providers,
        RunnerOptions(operations=revision_operations(providers, compute, (TEST_PLAN, TEST_REVISION))),
    )


def datasets_of(providers):
    """The dataset services (stage ``planning``) over ``providers``' cache, on Jobs through
    ComputeController (the fixture folder, ``providers.root``'s parent, as the data store)."""
    require_compute()
    return planner_datasets(providers, compute_site(providers.root.parent))


FAKE_MGD_PACK = """import json
from pathlib import Path
import numpy as np
from khai_pytorch.ops.pack import ModelPack


class FakeMgdPack(ModelPack):
    \"\"\"CPU stand-in for the network: untrained predicts pixel (0, 0); trained predicts the fixture
    annotation.\"\"\"
    def load(self, checkpoint):
        self.weights = json.loads(Path(checkpoint).read_text())

    def predict(self, row, image_root):
        height, width = row["grounding"]["regions"][0]["mask"]["size"]
        mask = np.zeros((height, width), dtype=bool)
        mask[0, 0] = True
        trained = self.weights["generation"] and self.weights.get("learns", True)
        return {"mask": ~mask if trained else mask, "no_target": False}

    def train(self, job):
        path = Path(job.output) / "model.pth"
        path.write_text(json.dumps({**self.weights, "generation": self.weights["generation"] + 1}))
        return path
"""


def mgd_fixture_pack(root):
    """The real MGD manifest (khai.core's catalog) and khai-op runner with only the network replaced
    by a CPU double."""
    pack = Path(root) / "pack"
    pack.mkdir()
    manifest = dict(model_manifests()["mask_grounding_dino"])
    manifest.update(entry="pack.py:FakeMgdPack", requirements={"device": "cpu", "modules": ["numpy"]})
    manifest["defaults"] = {**manifest["defaults"], "device": "cpu"}
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (pack / "pack.py").write_text(FAKE_MGD_PACK)
    return pack


def write_mgd_roles(root):
    """Annotated role directories (two samples each) with identical embeddings, so each iteration
    mines one."""
    roles = {}
    for index, role in enumerate(("proxy", "mining_pool", "benchmark")):
        data = Path(root) / role
        (data / "images").mkdir(parents=True)
        rows = []
        for image in range(2):
            (data / "images" / f"{image}.jpg").write_text(f"synthetic pixels {role} {image}")
            grounding = {"expression_id": 0, "sent_id": 0, "expression": "object", "regions": [REGION]}
            rows.append(
                {
                    "image_id": index * 100 + image,
                    "file_name": f"{image}.jpg",
                    "grounding": grounding,
                    "embedding": [1, 0],
                    "embedding_space": "fixture-v1",
                }
            )
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        roles[role] = data
    return roles


def mgd_datasets(providers, root, format="mgd.referring"):
    """``write_mgd_roles`` snapshotted by khai-op Jobs into ``providers``' cache: the role snapshot
    references."""
    services = datasets_of(providers)
    return {
        role: services.snapshot(str(data), {"role": role, "format": format})["dataset"]
        for role, data in write_mgd_roles(root).items()
    }


def fixture_datasets(root):
    """The planner's dataset services (stage ``planning``) over the ``mgd_fixture`` under ``root``."""
    return datasets_of(WorkspaceProviders(Path(root) / "state", defaults=local_defaults()))


def mgd_fixture(root):
    """A runner with the fake MGD pack bound, the role snapshots and an untrained checkpoint that
    learns."""
    return _mgd_fixture(root, {"generation": 0, "learns": True})


def non_learning_mgd_fixture(root):
    """``mgd_fixture`` with a checkpoint that training never improves."""
    return _mgd_fixture(root, {"generation": 0, "learns": False})


def _mgd_fixture(root, initial):
    root = Path(root)
    pack = mgd_fixture_pack(root)
    registry = default_registry()
    request = BindingRequest("mask-grounding-dino", pack, {"device": "cpu"}, timeout_seconds=60)
    binding = register_model(registry, request)
    runner = deft_runner(registry, root / "state")
    # The runner's cache
    roles = mgd_datasets(
        WorkspaceProviders(root / "state", defaults=local_defaults()), root / "data", binding.format
    )
    (root / "initial.pth").write_text(json.dumps(initial))
    checkpoint = runner.artifacts.put_file(root / "initial.pth", "model-checkpoint")
    return (
        runner,
        binding,
        {"checkpoint": checkpoint, "datasets": roles, "embedding_space": POLICY["embedding_space"],
         "methods": {"mining": {"name": "knn_embedding", "params": {
             key: value for key, value in POLICY.items() if key != "embedding_space"
         }}}},
    )


# The PAS request as the user writes it: data directories, the referring task, the built mining-path
# DEFT; the site supplies the binding and its starting checkpoint.
MODEL, BINDING = "mask-grounding-dino", "pas-cpu"
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": 25}
TARGET = 0.99
PAS_POLICY = {**POLICY, "top_k": 4}


def pas_request(root, settings=None):
    """The PAS plan as the user's CV request: the prepared data directories under ``root/data``."""
    data = Path(root) / "data"
    return {
        "spec_id": "pas-store-12-request",
        "payload_type": REQUEST_TYPE,
        "payload": {
            "schema_version": 1,
            "workflow": "deft_mining",
            "deft_mining": {"iterations": 3, "embedding_space": PAS_POLICY["embedding_space"],
                            **(settings or {})},
            "methods": {"mining": {"name": "knn_embedding", "params": {
                key: value for key, value in PAS_POLICY.items() if key != "embedding_space"
            }}},
            "task": "segmentation.referring.v1",
            "model": {"candidates": [MODEL]},
            "data": {
                "proxy": str(data / "proxy"),
                "benchmark": str(data / "benchmark"),
                "mining_pool": str(data / "mining_pool"),
            },
            "kpi": {"objectives": [{"metric": "mean_expression_iou", "target": TARGET}]},
            "budget": {"gpu_hours": 4, "wall_clock_s": 3600},
        },
    }


def binding_config(binding, **extra):
    """A host binding dictionary for the binding catalog that recreates ``binding`` on CPU."""
    return {
        "model": binding.model,
        "pack": binding.pack,
        "config": binding.config,
        "timeout_seconds": 60,
        "requirements": {"device": "cpu", "modules": ["numpy"]},
        **extra,
    }


FIXTURES = Path(__file__).resolve().parent / "cv" / "fixtures"


def recorded_referring_analysis():
    """The failure report the Mask Grounding DINO analyzer answers for the five referring expressions
    of khai.op's ``tests/support.referring_request`` (recorded from the khai.op environment)."""
    return json.loads((FIXTURES / "referring_analysis.json").read_text())
