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
from pathlib import Path

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.payloads import REQUEST_TYPE
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.runner import Runner, default_registry, register_model
from khai.harness.cv.runner.engine import RunnerOptions
from khai.harness.cv.runner.operations import (
    OperationClient,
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
# Local Jobs answer in milliseconds: poll often.
LOCAL_OVERRIDES = {"execution": {"poll_s": 0.02}, "runner": {"engine": {"process_poll_s": 0.02}}}


def local_defaults():
    """The CV defaults for local Jobs (``LOCAL_OVERRIDES``)."""
    return load_defaults(LOCAL_OVERRIDES)


DESCRIBE = Path(__file__).parent / "cv" / "fixtures" / "describe"


def describe_documents() -> dict:
    """The three shipped images' describe documents, completed for the tests: the step-declared
    operations no stack verb lists (``augment``/``generate``/``verify`` run as the data image's
    flows, ``nas`` as the model image's). Each document carries its own methods' contracts."""
    documents = {
        name: json.loads((DESCRIBE / f"{name}.json").read_text())
        for name in ("pytorch", "data_services", "deploy")
    }
    version = next(iter(documents["pytorch"]["operations"].values()))
    documents["data_services"]["operations"].update(
        {name: version for name in ("augment", "generate", "verify")}
    )
    documents["pytorch"]["operations"]["nas"] = version
    return documents


def described_offers():
    """Explicit image metadata for planner tests, without importing an operation package."""
    return Offers.from_documents(
        describe_documents(), ImageRouting("pytorch", ("pytorch", "deploy", "data_services"), {})
    )


def described_methods():
    """The joined ``capabilities.methods`` of the three images' describe fixtures
    (``cv/fixtures/describe/``) — what ``Offers.methods()`` reports for the configured site."""
    return described_offers().methods()


def revision_operations(providers: WorkspaceProviders, compute, identity):
    """The runner's Jobs for one plan revision ``identity`` (``(plan_id, revision)``) over
    ``providers``' cache."""
    return RevisionOperations(OperationClient(compute, providers, local_defaults()), *identity)


def deft_runner(registry, root):
    """A Runner on local providers under ``root`` with no compute: the default tier's tests never
    submit a Job (the system tier runs them through ComputeController)."""
    providers = WorkspaceProviders(root, defaults=local_defaults())
    return Runner(
        registry,
        providers,
        RunnerOptions(operations=revision_operations(providers, None, (TEST_PLAN, TEST_REVISION)),
                      methods=described_offers().methods()),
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
            "deft_mining": {
                "iterations": 3, "embedding_space": PAS_POLICY["embedding_space"], **(settings or {})
            },
            "methods": {"mining": {
                "name": "knn_embedding",
                "params": {k: v for k, v in PAS_POLICY.items() if k != "embedding_space"},
            }},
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
