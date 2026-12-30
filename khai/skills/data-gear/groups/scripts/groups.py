# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rule of the step ``data-gear/groups``: images for groups that the user has named."""

from typing import Any

from khai.core.cv.validation import digest
from khai.core.cv.vocab import Operation, RoutingStatus
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.workflow.steps.code import RuleCall


def to_generate(call: RuleCall) -> dict[str, Any]:
    """The routing that sends ``request.groups`` to generation, in the form that ``data-gear/route`` gives.
    There is no gap analysis, so it has no failures: a group counts none, and its cause is only a number
    (``G-01``)."""
    groups = list(dict.fromkeys(call.request["groups"]))
    causes = [
        {"cause": f"G-{number:02}", "name": group, "failures": 0}
        for number, group in enumerate(groups, start=1)
    ]
    routing = {
        "schema_version": SCHEMA_VERSION,
        "task_profile": call.request["task"],
        "report_digest": digest(groups),
        "rules_digest": digest([]),
        "status": RoutingStatus.PROPOSED.value,
        "decisions": [],
        "choice": {
            "actions": [Operation.GENERATE.value],
            "share": 1.0,
            "reason": "the user has named the groups",
            "causes": causes,
        },
    }
    return {"to_generate": routing}


__all__ = ["to_generate"]
