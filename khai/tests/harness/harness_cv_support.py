# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the CV planner and runner suites (``khai.harness.cv``) — the default
tier: no gear package and no op stack is needed. The fake Mask Grounding DINO pack keeps the real
manifest (from khai.core's catalog), the khai-op runner and the referring task (data format,
scoring, gap analysis); only the network is a CPU double, written into the pack, and the role
snapshots are ``fake_mgd_datasets`` references — engine tests never reach the op service. Tests
that run real Jobs live in the system tier (``tests/system/cv_support.py``). A checkpoint is JSON:
``generation`` 0 predicts a single pixel (IoU 0 on every fixture annotation); each training run
bumps the generation, and a trained checkpoint predicts the annotation exactly (IoU 1) unless
``learns`` is false.
"""

import json
import os
from pathlib import Path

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
from khai.harness.cv.runner.local import local_ports
from khai.harness.cv.runner.operations import (
    OperationClient,
    OperationPorts,
    RevisionOperations,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders

KHAI_OP = os.environ.get("KHAI_OP", "")

SIMPLE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "value"],
    "properties": {"schema_version": {"const": 1}, "value": {"type": "integer"}},
}
POLICY = {"embedding_space": "fixture-v1", "top_k": 2, "max_samples": 1, "similarity_threshold": 0.9}
# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}
EXECUTION_DIR = "execution"  # <root>/execution: the local Jobs of a fixture
TEST_PLAN, TEST_REVISION = "plan_test", 1
# Local Jobs answer in milliseconds: poll often.
LOCAL_OVERRIDES = {"execution": {"poll_s": 0.02}, "runner": {"engine": {"process_poll_s": 0.02}}}
# The predefined deft loop without the routing paths not built yet (augment, generate, auto_label,
# verify): the mining path only. A custom workflow, so it runs through the same compile / checksum path
# as any user's own.
MINING_DEFT = {
    "id": "mining_deft_fixture",
    "version": 1,
    "title": "DEFT loop, mining path (test fixture)",
    "description": "deft without the unbuilt paths",
    "settings": {
        "iterations": {"type": "integer", "minimum": 1, "maximum": 20, "default": 1},
        "epochs": {"type": "integer", "minimum": 1, "maximum": 100},
        "selection_policy": {"$type": "selection_policy"},
        "deployment": {"$type": "deployment"},
        "routed_kinds": {"$type": "texts"},
    },
    "required_settings": ["selection_policy"],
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
            "policy": {"$setting": "selection_policy"},
            "routed_kinds": {"$setting": "routed_kinds"},
        },
        {
            "step": "mine",
            "id": "select",
            "pool": "mining_pool",
            "query": "proxy",
            "heldout": ["benchmark"],
            "policy": {"$setting": "selection_policy"},
        },
        {
            "step": "train",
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


def mining_workflows():
    """The predefined workflows plus ``MINING_DEFT``."""
    predefined = default_workflows()
    return WorkflowRegistry(
        [*(predefined.get(key) for key in predefined.ids()), load_workflow(MINING_DEFT)]
    )


def local_defaults():
    """The CV defaults for local Jobs (``LOCAL_OVERRIDES``)."""
    return load_defaults(LOCAL_OVERRIDES)


def revision_operations(providers: WorkspaceProviders, ports: OperationPorts, identity):
    """The runner's Jobs for one plan revision ``identity`` (``(plan_id, revision)``) over
    ``providers``' cache."""
    return RevisionOperations(OperationClient(ports, providers, local_defaults()), *identity)


def deft_runner(registry, root):
    """A Runner on local providers under ``root`` whose Jobs would run as local khai-op processes
    (``<root>/execution``); the default tier's tests never submit one."""
    providers = WorkspaceProviders(root, defaults=local_defaults())
    ports = local_ports(Path(root) / EXECUTION_DIR, [KHAI_OP])
    return Runner(
        registry,
        providers,
        RunnerOptions(operations=revision_operations(providers, ports, (TEST_PLAN, TEST_REVISION))),
    )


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


def fake_mgd_datasets(root, format="mgd.referring"):
    """``write_mgd_roles`` with snapshot-shaped references and no Jobs: the role snapshot
    references for engine tests that never reach the op service."""
    return {
        role: {"uri": f"file://{data}", "sha256": "0" * 64, "schema": "dataset"}
        for role, data in write_mgd_roles(root).items()
    }


def mgd_fixture(root, datasets):
    """A runner with the fake MGD pack bound, the role snapshots ``datasets`` makes and an untrained
    checkpoint that learns. ``datasets`` is a callable ``(data_dir, format) -> roles`` —
    ``fake_mgd_datasets`` for tests that never reach the op service."""
    return _mgd_fixture(root, {"generation": 0, "learns": True}, datasets)


def _mgd_fixture(root, initial, datasets):
    root = Path(root)
    pack = mgd_fixture_pack(root)
    registry = default_registry()
    request = BindingRequest("mask-grounding-dino", pack, {"device": "cpu"}, timeout_seconds=60)
    binding = register_model(registry, request)
    runner = deft_runner(registry, root / "state")
    roles = datasets(root / "data", binding.format)
    (root / "initial.pth").write_text(json.dumps(initial))
    checkpoint = runner.artifacts.put_file(root / "initial.pth", "model-checkpoint")
    return (
        runner,
        binding,
        {"checkpoint": checkpoint, "datasets": roles, "selection_policy": dict(POLICY)},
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
            "deft_mining": {"iterations": 3, "selection_policy": dict(PAS_POLICY), **(settings or {})},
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
