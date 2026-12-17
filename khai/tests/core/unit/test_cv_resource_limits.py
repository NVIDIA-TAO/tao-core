# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resource limits a CV request sets: its GPU count (``gpu_count``), its budget (GPU-hours and maximum
runtime, no model-operation count) and the site's largest budget (``limits`` of the CV defaults)."""

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration, gpu_indexes, has_gpu_count
from khai.core.cv.defaults import load
from khai.core.cv.schema.common import Budget, RequestBudget
from khai.core.cv.schema.request import Requirements

A100, RTX = "NVIDIA A100 80GB PCIe", "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def test_a_request_gives_a_gpu_count_of_at_least_one():
    assert Requirements.check({"gpu_count": 2}, "request")["gpu_count"] == 2
    for count in (0, -1, 65, "two"):
        with pytest.raises(ValueError, match="gpu_count"):
            Requirements.check({"gpu_count": count}, "request")


def test_a_gpu_count_with_gpu_devices_counts_as_many_gpus():
    assert Requirements.check({"gpu_count": 2, "gpu_devices": [0, 1]}, "request")["gpu_count"] == 2
    with pytest.raises(ValueError, match="gpu_count is 4 but gpu_devices names 2 GPUs"):
        Requirements.check({"gpu_count": 4, "gpu_devices": [0, 1]}, "request")


def test_a_request_budget_with_max_model_operations_is_refused_with_what_bounds_a_plan():
    """No plan counts model operations: a request's field is refused, naming the limits that are enforced."""
    with pytest.raises(ValueError) as refused:
        RequestBudget.check({"gpu_hours": 2, "max_model_operations": 10}, "budget")
    message = str(refused.value)
    assert "budget.max_model_operations is not supported" in message
    assert "budget.gpu_hours" in message and "budget.wall_clock_s" in message
    with pytest.raises(ValueError, match="max_model_operations is not supported"):
        Requirements.check({"budget": {"max_model_operations": 3}}, "request")


def test_a_plan_stored_with_max_model_operations_still_loads():
    """A plan or session request an earlier release stored with the field still loads; nothing reads it."""
    stored = {"gpu_hours": 2, "max_model_operations": 10}
    assert Budget.check(stored, "budget") == stored
    assert Budget.model_validate(stored).model_dump(exclude_none=True) == {"gpu_hours": 2}


@pytest.mark.parametrize("budget", [{"gpu_hours": 0}, {"gpu_hours": -1}, {"wall_clock_s": 0}])
def test_a_budget_is_positive(budget):
    with pytest.raises(ValueError):
        Budget.check(budget, "budget")


def test_the_site_limits_bound_the_default_plan_budget():
    limits = load()["limits"]
    assert (limits["max_gpu_hours"], limits["max_wall_clock_s"]) == (10000, 2592000)
    assert load({"limits": {"max_gpu_hours": 500}})["limits"]["max_gpu_hours"] == 500
    with pytest.raises(ValueError, match="planner.budget.gpu_hours exceeds limits.max_gpu_hours"):
        load({"limits": {"max_gpu_hours": 100}})  # planner.budget gives 200
    with pytest.raises(ValueError, match="planner.budget.wall_clock_s exceeds limits.max_wall_clock_s"):
        load({"limits": {"max_wall_clock_s": 3600}})
    with pytest.raises(ValueError):
        load({"limits": {"max_gpu_hours": 0}})


def test_a_workers_gpus_of_a_type_are_counted_by_index():
    worker = WorkerRegistration(
        worker_id="w1",
        instance_id="w1-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="w1-host",
        gpus=(GpuInfo(index=2, name=RTX), GpuInfo(index=0, name=A100), GpuInfo(index=1, name=RTX)),
    )
    assert gpu_indexes(worker) == (0, 1, 2)
    assert gpu_indexes(worker, "RTX PRO 6000") == (1, 2)
    assert has_gpu_count(worker, 2, "RTX PRO 6000") and has_gpu_count(worker, 3)
    assert not has_gpu_count(worker, 2, "A100")
