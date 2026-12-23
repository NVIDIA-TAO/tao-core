# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the system-tier op-service tests: the decision values a host resolves into a
Job, and annotated dataset role snapshots."""
import json
from pathlib import Path

from khai_data_services.ops.services import snapshot_dataset

from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.op import registry
from khai.op.datasets import DatasetKind

# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults and the installed
    methods' contracts (``registry.contracts()``, what the host's ``Offers.methods()`` reports):
    ``{options, scoring}``."""
    return resolve_job_values(load(overrides), methods=registry.contracts())


def mgd_datasets(artifacts, root, format="mgd.referring"):
    """Annotated role snapshots (two samples each) with identical embeddings, so each iteration mines
    one."""
    datasets = {}
    for index, role in enumerate(("proxy", "mining_pool", "benchmark")):
        data = Path(root) / role
        (data / "images").mkdir(parents=True)
        rows = []
        for image in range(2):
            (data / "images" / f"{image}.jpg").write_text(f"synthetic pixels {role} {image}")
            rows.append({"image_id": index * 100 + image, "file_name": f"{image}.jpg",
                         "grounding": {"expression_id": 0, "sent_id": 0, "expression": "object",
                                       "regions": [REGION]},
                         "embedding": [1, 0], "embedding_space": "fixture-v1"})
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        datasets[role] = snapshot_dataset(artifacts, data, DatasetKind(role, format))
    return datasets
