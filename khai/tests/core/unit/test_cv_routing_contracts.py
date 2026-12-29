# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing contracts: the paths a routing decision may choose, the route step's
routed_kinds, and the plan limits a revision may change."""

from khai.core.cv.schema import kind_schemas
from khai.core.cv.vocab import ComponentKind, PlanLimit
from khai.core.cv.workflows.steps import step_type


def test_routing_carries_its_paths_and_the_route_step_its_routed_kinds():
    request = kind_schemas(ComponentKind.ROUTING)[0]
    assert "paths" in request["properties"] and "paths" not in request.get("required", [])
    options = step_type("route").options
    assert options["routed_kinds"].type == "texts" and options["routed_kinds"].nullable


def test_plan_limits_name_the_revisions_a_plan_may_hold():
    assert PlanLimit.MAX_EXPERIMENTS.value == "max_experiments"
