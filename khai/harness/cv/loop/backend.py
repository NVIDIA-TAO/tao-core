# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CvPlanBackend: the plan threads' ``PlanBackend`` over the khai.op actions."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.harness.cv.loop.actions import run_action

QUEUE_OWNER = "plan-scheduler"  # ``queue`` lists every owner's plans whatever the owner is

RunAction = Callable[[Path, str, str, Mapping[str, Any]], Any]


class CvPlanBackend:
    """Each call is one khai.op action (``run_action``) with the configured khai.op config."""

    def __init__(self, config_path: Path, run: RunAction = run_action) -> None:
        self._config_path = config_path
        self._run = run

    def queue(self) -> Mapping[str, Any]:
        return self._run(self._config_path, QUEUE_OWNER, "queue", {})

    def start(self, owner: str, plan_id: str, executor: str) -> Mapping[str, Any]:
        values = {"plan_id": plan_id, "executor": executor, "idempotency_key": f"start-{plan_id}"}
        return self._run(self._config_path, owner, "start", values)

    def status(self, owner: str, plan_id: str, lease: str | None = None) -> Mapping[str, Any]:
        values = {"plan_id": plan_id} if lease is None else {"plan_id": plan_id, "lease": lease}
        return self._run(self._config_path, owner, "status", values)

    def runs(self, owner: str, plan_id: str, last: int) -> Sequence[str]:
        output = self._run(self._config_path, owner, "runs", {"plan_id": plan_id, "last": last})
        return [item["report"] for item in output["runs"]]

    def record_run(self, owner: str, plan_id: str, run: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._run(self._config_path, owner, "record-run", {"plan_id": plan_id, "run": run})

    def answer_decision(self, owner: str, plan_id: str, decision: Mapping[str, Any]) -> Mapping[str, Any]:
        values = {
            "plan_id": plan_id,
            "decision": {
                key: decision[key]
                for key in ("step", "answer", "answered_by", "provenance")
                if key in decision
            },
            "idempotency_key": f"decide-{plan_id}-{decision['attempt']}-{decision['step']}",
        }
        return self._run(self._config_path, owner, "decision-answer", values)

    def reported(self, owner: str, plan_id: str, event: str, ref: str | None = None) -> Mapping[str, Any]:
        values = {"plan_id": plan_id, "event": event, **({"ref": ref} if ref else {})}
        return self._run(self._config_path, owner, "reported", values)

    def resume(self, owner: str, plan_id: str, idempotency_key: str) -> Mapping[str, Any]:
        values = {"plan_id": plan_id, "idempotency_key": idempotency_key, "automatic": True}
        return self._run(self._config_path, owner, "plan-resume", values)
