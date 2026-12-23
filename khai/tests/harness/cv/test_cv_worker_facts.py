# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog's execution facts come from the registered workers' readiness reports.

``harness/cv/site/workers.py`` keeps each registered worker's last GPU inventory
(``<execution.root>/workers.json``) and reads the planning facts from it — never from
``gears.data`` config keys. A worker without a report reads as unknown, not as a configured guess.
"""

from pathlib import Path

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.harness.cv.site import workers

SCOPE = AccessScope(user_id="u", workspace_id="s")
WORKER = WorkerRegistration(worker_id="w1", instance_id="i1", scope=SCOPE, target_id="w1")
OTHER = WorkerRegistration(worker_id="w2", instance_id="i2", scope=SCOPE, target_id="w2")


def test_no_worker_registered_reports_itself(tmp_path):
    facts = workers.worker_facts(tmp_path)
    assert facts["workers"] == []
    assert facts["max_gpus_per_instance"] is None
    assert facts["note"] == "no worker registered"


def test_recorded_readiness_names_each_workers_gpus(tmp_path):
    workers.record_readiness(
        tmp_path,
        WORKER,
        [{"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068},
         {"index": 1, "model": "NVIDIA L40S", "memory_mb": 46068}],
        None,
    )
    workers.record_readiness(
        tmp_path,
        OTHER,
        [{"index": 0, "model": "NVIDIA H100", "memory_mb": 81920}],
        None,
    )
    facts = workers.worker_facts(tmp_path)
    assert facts["workers"] == [
        {
            "id": "w1",
            "gpus": 2,
            "gpu_model": "NVIDIA L40S",
            "inventory": [
                {"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068},
                {"index": 1, "model": "NVIDIA L40S", "memory_mb": 46068},
            ],
            "machine_id": None,
        },
        {
            "id": "w2",
            "gpus": 1,
            "gpu_model": "NVIDIA H100",
            "inventory": [{"index": 0, "model": "NVIDIA H100", "memory_mb": 81920}],
            "machine_id": None,
        },
    ]
    assert facts["max_gpus_per_instance"] == 2
    assert facts["note"] is None


def test_a_probe_failure_keeps_the_workers_facts_unknown(tmp_path):
    """A worker whose readiness could not probe its GPUs is listed, its facts unknown — an empty
    inventory with a probe error is unknown, not "zero GPUs"."""
    workers.record_readiness(tmp_path, WORKER, [], "nvidia_driver_missing: Install the driver")
    facts = workers.worker_facts(tmp_path)
    assert facts["workers"] == [
        {"id": "w1", "gpus": None, "gpu_model": None, "inventory": None, "machine_id": None}
    ]
    assert facts["max_gpus_per_instance"] is None
    assert facts["note"] == "worker GPU facts unknown"

    workers.record_readiness(tmp_path, OTHER, None, None)
    facts = workers.worker_facts(tmp_path)
    assert [worker["id"] for worker in facts["workers"]] == ["w1"]


def test_the_last_report_wins(tmp_path):
    workers.record_readiness(
        tmp_path, WORKER, [{"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068}], None
    )
    workers.record_readiness(tmp_path, WORKER, [], "gpu gone")
    assert workers.worker_facts(tmp_path)["workers"] == [
        {"id": "w1", "gpus": None, "gpu_model": None, "inventory": None, "machine_id": None}
    ]
    assert workers.recorded(tmp_path)["w1"]["gpu_probe_error"] == "gpu gone"


def test_a_corrupt_record_reads_as_no_worker(tmp_path):
    (tmp_path / workers.WORKERS_FILE).write_text("{")
    assert workers.worker_facts(tmp_path)["note"] == "no worker registered"
    workers.record_readiness(
        tmp_path, WORKER, [{"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068}], None
    )
    assert workers.worker_facts(tmp_path)["workers"][0]["gpus"] == 1


def test_facts_come_from_the_record_not_the_site_config(tmp_path):
    """gears.data ``gpus``/``gpu_model`` configure Job allocation; the catalog only states what a
    worker reported."""
    workers.record_readiness(
        tmp_path, WORKER, [{"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068}], None
    )
    facts = workers.worker_facts(tmp_path)
    assert facts["workers"][0]["gpu_model"] == "NVIDIA L40S"
    assert Path(tmp_path / workers.WORKERS_FILE).exists()
