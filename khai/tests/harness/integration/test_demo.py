# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive the demo through the khai.cv actions, the way the agents' tools do."""

import fcntl
import json
import threading
from pathlib import Path

from khai.harness.cv.loop.actions import run_action

DEMO = Path(__file__).resolve().parents[3] / "examples" / "demo"
MAX_STATUS_CALLS = 20
LOCK_WAIT_SECONDS = 2
OWNER = "demo"


def demo_task() -> dict:
    """The demo's CV request, its datasets resolved in the demo's data store (``task.json`` names them
    relative to the demo folder)."""
    task = json.loads((DEMO / "task.json").read_text())
    task["data"] = {role: str(DEMO / path) for role, path in task["data"].items()}
    return task


class Agent:
    """Scripted stand-in for the LLM: follows the CV agent's instructions with fixed choices."""

    def __init__(self, workdir: Path) -> None:
        self.config = workdir / "khai-cv.json"
        self.config.write_text(
            json.dumps(
                {
                    "db": "state/loop.sqlite",
                    "workspace": "state/work",
                    "site": str(DEMO / "site.json"),
                    "execution": {
                        "backend": "scripted",
                        "scenario": str(DEMO / "scenario.json"),
                        "state": "state/jobs",
                    },
                }
            )
        )

    def run(self, action: str, **values) -> dict:
        return run_action(self.config, OWNER, action, values)

    def wait_for_decision(self, plan_id: str) -> dict:
        for _ in range(MAX_STATUS_CALLS):
            status = self.run("status", plan_id=plan_id)
            if status["next"] != "wait":
                return status
        raise AssertionError("the loop never needed a decision")


def _judgment(status: dict) -> dict:
    latest = status["attempts"][-1]["stages"][-1]
    judged = {}
    for name, target in status["targets"].items():
        value = latest["values"][name]
        maximize = target["direction"] == "maximize"
        met = value is not None and (
            value >= target["target"] if maximize else value <= target["target"]
        )
        judged[name] = {"value": value, "met": met}
    return {"attempt": status["attempts"][-1]["attempt"], "stage": latest["stage"], "targets": judged}


def test_demo_reaches_a_candidate(tmp_path):
    agent = Agent(tmp_path)
    task = demo_task()
    draft = agent.run("task-draft", task=task, provided=[])
    plan_id = agent.run("plan-create", task=task, digest=draft["digest"], idempotency_key="create")[
        "plan_id"
    ]
    assert [plan["plan_id"] for plan in agent.run("queue")["queued"]] == [plan_id]
    agent.run("start", plan_id=plan_id, executor="executor-1", idempotency_key="start")

    status = agent.wait_for_decision(plan_id)
    gears = {"model": {"model_id": "segformer"}}
    assert agent.run("revision-validate", plan_id=plan_id, gears=gears)["valid"]
    proposal = {
        "judgment": _judgment(status),
        "gears": gears,
        "reason": "accuracy not met, find new teacher",
    }
    agent.run("propose", plan_id=plan_id, proposal=proposal, idempotency_key="propose")

    status = agent.wait_for_decision(plan_id)
    decision = {
        "judgment": _judgment(status),
        "gear": "model_gear",
        "reason": "accuracy met, find student to meet latency",
    }
    agent.run("next-stage", plan_id=plan_id, decision=decision, idempotency_key="next-stage")

    status = agent.wait_for_decision(plan_id)
    finish = {
        "kind": "candidate_found",
        "candidate": {"attempt": 2, "stage": "model_gear"},
        "judgment": _judgment(status),
        "reason": "student meets accuracy and latency",
    }
    result = agent.run("finish", plan_id=plan_id, decision=finish, idempotency_key="finish")

    assert result["candidate"]["deploy_model"] == "student-s"
    final = agent.run("status", plan_id=plan_id)
    assert final["status"] == "candidate_found"
    values = [[stage["values"] for stage in attempt["stages"]] for attempt in final["attempts"]]
    assert values == [
        [{"kpi": 0.85, "latency": 20.0}],
        [{"kpi": 0.93, "latency": 83.0}, {"kpi": 0.91, "latency": 24.0}],
    ]


def test_an_action_waits_while_another_holds_the_loop_lock(tmp_path):
    agent = Agent(tmp_path)
    (tmp_path / "state").mkdir()
    results = []
    with open(tmp_path / "state" / "loop.sqlite.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        waiting = threading.Thread(target=lambda: results.append(agent.run("status")))
        waiting.start()
        waiting.join(LOCK_WAIT_SECONDS)
        assert waiting.is_alive(), "the action ran while the lock was held"
    waiting.join(30)
    assert results == [{"plans": []}]
