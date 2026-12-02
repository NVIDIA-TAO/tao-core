# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Data Gear session (``khai.harness.cv.data_gear``) on the workflow runner, with real Jobs
through ComputeController (``compute_jobs``): the scripted flow (the policy answers every decision) and
the agent flow (the run parks, the decision is answered, the session resumes). The tests bind the fake
Mask Grounding DINO pack, whose trained checkpoint predicts every annotation exactly."""

import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from compute_jobs import CV_IMAGE, NO_CV_IMAGE, ComputeJobs
from cv_support import (
    PAS_POLICY,
    local_defaults,
    mgd_fixture_pack,
    write_mgd_roles,
)

from khai.apps.config.cv import BUILTIN_CV_CONFIG
from khai.core.cv.container import JobState
from khai.harness.cv.context import CvContext
from khai.harness.cv.data_gear import DataGearSessions
from khai.harness.cv.gear_session import RUNNER_DIR, SESSIONS_DIR
from khai.harness.cv.loop import session
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.runner import default_models
from khai.harness.cv.runner.workspace import WorkspaceProviders

TASK = "segmentation.referring.v1"
BINDING = "pas-cpu"
WAIT_SECONDS = 300
POLL_SECONDS = 0.2
JOB_ID = "plan-dg.1.data.data_gear"
EXECUTION = {  # the Jobs run as this user, in the test's private folders; no free-disk floor
    "images": {"khai_cv": CV_IMAGE},
    "default_image": "khai_cv",
    "container_user": f"{os.getuid()}:{os.getgid()}",
    "min_free_gb": 0,
}


@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
class DataGearSessionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        pack = mgd_fixture_pack(root)
        self.data = write_mgd_roles(root / "data")
        site_root = self.site_root = root / "gears"
        defaults = local_defaults()
        (root / "initial.pth").write_text(json.dumps({"generation": 0, "learns": True}))
        providers = WorkspaceProviders(site_root / RUNNER_DIR, defaults=defaults)
        self.checkpoint = providers.artifacts.put_file(root / "initial.pth", "model-checkpoint")
        binding = {
            "id": BINDING,
            "model": "mask-grounding-dino",
            "pack": str(pack),
            "config": {"device": "cpu"},
            "timeout_seconds": 60,
            "requirements": {"device": "cpu", "modules": ["numpy"]},
            "checkpoint": self.checkpoint,
        }
        context = CvContext(BindingCatalog(default_models(), [binding], defaults=defaults), defaults=defaults)
        self.sessions = DataGearSessions(ComputeJobs(root).new_site(context, site_root))

    def tearDown(self):
        self.directory.cleanup()

    def request(self, answerer, revision=1):
        """The loop's envelope around khai.core's ``DataGearRequest``."""
        roles = {role: {"uri": str(path)} for role, path in self.data.items()}
        params = dict(PAS_POLICY)  # the knn params with the fixture's embedding space
        return {
            "request": {
                "schema_version": 1,
                "teacher": {"model_id": BINDING, "pack": BINDING, "checkpoint": self.checkpoint["uri"]},
                "datasets": {role: data for role, data in roles.items() if role != "benchmark"},
                "kpi": {
                    "objectives": [
                        {
                            "task": TASK,
                            "metric": "mean_expression_iou",
                            "target": 0.99,
                            "direction": "maximize",
                        }
                    ]
                },
                "deployment": {"device": "cpu", "runtime": "ort"},
                "data_gear": {
                    "methods": {
                        "mining": {
                            "name": "knn_embedding",
                            "params": {**params, "chunk_size": 512},
                        }
                    },
                    "config": {},
                },
                "budget": {"gpu_hours": 4},
                "output": "plan-dg/revision-1/data_gear",
            },
            "plan_id": "plan-dg",
            "revision": revision,
            "checkpoint": self.checkpoint,
            "decisions": {"answerer": answerer},
            "settings": {"iterations": 2},
            "heldout": {"benchmark": roles["benchmark"]},
        }

    def wait(self, job_id, answer=False):
        """Poll until the session ends; with ``answer``, take every parked decision's recommendation."""
        answered = []
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            status = self.sessions.status(job_id)
            if status.state.terminal:
                return status, answered
            decision = self.sessions.pending_decision(job_id)
            if decision is not None:
                self.assertTrue(answer, f"the scripted flow parked on {decision['point']}")
                self.sessions.answer_decision(job_id, decision["step"], decision["recommendation"], "default")
                answered.append(decision["point"])
            time.sleep(POLL_SECONDS)
        self.fail("the session did not end")

    def test_the_scripted_flow_trains_until_the_kpi_is_met_without_a_decision(self):
        self.sessions.submit("plan-dg.1.data.data_gear", self.request("policy"))

        status, _ = self.wait("plan-dg.1.data.data_gear")

        self.assertEqual(status.state, JobState.SUCCEEDED, status.error)
        result = self.sessions.result("plan-dg.1.data.data_gear")
        self.assertEqual(result["metrics"]["mean_expression_iou"], 1)
        self.assertTrue(Path(result["checkpoint"].removeprefix("file://")).is_file())
        rounds = result["rounds"]  # one record per DEFT iteration, no gear decisions in this flow
        self.assertEqual([r["iteration"] for r in rounds], [1])
        self.assertEqual(rounds[0]["decisions"], [])
        self.assertEqual(rounds[0]["effect"]["metric_after"]["mean_expression_iou"], 1)
        cost = rounds[0]["cost"]  # its Jobs' GPU-seconds and the time the plan's budget counts, once per Job
        self.assertIsNotNone(cost["execution_seconds"])
        self.assertLessEqual(cost["execution_seconds"], cost["gpu_seconds"])
        progress = self.sessions.progress(JOB_ID)
        self.assertEqual(progress["state"], "succeeded")
        self.assertIn(progress["run"], ("succeeded", "stopped"))  # stopped: the KPI ended the loop
        self.assertEqual(progress["running"], [])
        self.assertLessEqual(progress["steps_done"], progress["steps_total"])
        self.assertEqual(progress["evaluations"][0]["round"], 0)  # the baseline evaluation
        self.assertEqual(progress["evaluations"][-1]["metrics"]["mean_expression_iou"], 1)

    def test_the_agent_flow_parks_on_its_decisions_and_resumes_when_answered(self):
        self.sessions.submit("plan-dg.1.data.data_gear", self.request("agent"))

        status, answered = self.wait("plan-dg.1.data.data_gear", answer=True)

        self.assertEqual(status.state, JobState.SUCCEEDED, status.error)
        self.assertTrue(answered)
        result = self.sessions.result("plan-dg.1.data.data_gear")
        decisions = [d for record in result["rounds"] for d in record["decisions"]]
        self.assertEqual([entry["point"] for entry in decisions], answered)
        self.assertEqual({entry["answered_by"] for entry in decisions}, {"default"})

    def test_a_repeated_submit_keeps_the_one_session(self):
        job = self.request("policy")
        self.sessions.submit("plan-dg.1.data.data_gear", job)
        self.sessions.submit("plan-dg.1.data.data_gear", {**job, "revision": 2})

        status, _ = self.wait("plan-dg.1.data.data_gear")

        self.assertEqual(status.state, JobState.SUCCEEDED, status.error)

    def test_a_running_session_finds_its_live_run_by_its_key(self):
        """A session records its run id only when the run ends or parks; while it runs, ``cancel``
        and ``progress`` find the run by the revision's key."""
        self.sessions.submit(JOB_ID, self.request("policy"))
        status, _ = self.wait(JOB_ID)
        self.assertEqual(status.state, JobState.SUCCEEDED, status.error)
        record = json.loads(next((self.site_root / SESSIONS_DIR).rglob(f"{JOB_ID}.json")).read_text())
        running = {key: value for key, value in record.items() if key != "run_id"}

        self.assertEqual(self.sessions._run_of(running)["id"], record["run_id"])
        self.assertIsNone(self.sessions._run_of({key: v for key, v in running.items() if key != "spec"}))

    def test_an_unexpected_error_fails_the_session_instead_of_leaving_it_submitted(self):
        with mock.patch.object(self.sessions, "spec", side_effect=AttributeError("no lookup_project")):
            self.sessions.submit(JOB_ID, self.request("policy"))
            status, _ = self.wait(JOB_ID)
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("AttributeError: no lookup_project", status.error)

    def test_an_unknown_session_has_no_status(self):
        self.assertIsNone(self.sessions.status("plan-dg.9.data.data_gear"))
        self.assertIsNone(self.sessions.progress("plan-dg.9.data.data_gear"))

    def test_a_parked_run_reports_where_it_waits(self):
        self.sessions.submit(JOB_ID, self.request("agent"))
        deadline = time.monotonic() + WAIT_SECONDS
        while self.sessions.pending_decision(JOB_ID) is None and time.monotonic() < deadline:
            self.sessions.status(JOB_ID)
            time.sleep(POLL_SECONDS)
        decision = self.sessions.pending_decision(JOB_ID)
        self.assertIsNotNone(decision, "the run never parked")

        progress = self.sessions.progress(JOB_ID)

        self.assertEqual(progress["state"], "awaiting_decision")
        self.assertEqual(progress["running"], [decision["step"]])
        expected_round = int(decision["step"][1:].split("_")[0]) if decision["step"].startswith("i") else 0
        self.assertEqual(progress["round"], expected_round)
        self.assertGreater(progress["steps_done"], 0)
        self.sessions.cancel(JOB_ID)
        while self.sessions.status(JOB_ID).state is JobState.RUNNING and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)  # let the session end before the workspace goes


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
class PlanOnTheRunnerTests(unittest.TestCase):
    """A plan whose Data Gear runs on the workflow runner, through the khai.op actions."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        pack = mgd_fixture_pack(root)
        data = write_mgd_roles(root / "data")
        (root / "initial.pth").write_text(json.dumps({"generation": 0, "learns": True}))
        providers = WorkspaceProviders(root / "gears" / RUNNER_DIR, defaults=local_defaults())
        checkpoint = providers.artifacts.put_file(root / "initial.pth", "model-checkpoint")
        self.binding = {
            "id": BINDING,
            "model": "mask-grounding-dino",
            "pack": str(pack),
            "config": {"device": "cpu"},
            "timeout_seconds": 60,
            "requirements": {"device": "cpu", "modules": ["numpy"]},
            "checkpoint": checkpoint,
        }
        # A site file names no models (the catalog is the declared model configurations), so the fake
        # pack's binding is the catalog of the site the actions load.
        patcher = mock.patch.object(session, "load_site", self.load_site)
        patcher.start()
        self.addCleanup(patcher.stop)
        stores = {"data": {"backend": "local", "root": "."}, "models": {"backend": "local", "root": "models"}}
        (root / "site.json").write_text(json.dumps({"stores": stores}))
        (root / "scenario.json").write_text("{}")
        self.config = root / "khai.op.json"
        self.config.write_text(
            json.dumps(
                {
                    "db": "state/loop.sqlite",
                    "workspace": "state/work",
                    "site": "site.json",
                    "domain": "production",
                    "data_gear": {"root": "gears", "execution": EXECUTION, "gpus": 1},
                    "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"},
                }
            )
        )
        self.task = {
            "schema_version": 1,
            "workflow": "deft_mining",
            "deft_mining": {"iterations": 2},
            "methods": {"mining": {"name": "knn_embedding", "params": dict(PAS_POLICY)}},
            "task": TASK,
            "model": {"id": BINDING},
            "data": {role: str(path) for role, path in data.items()},
            "kpi": {"objectives": [{"metric": "mean_expression_iou", "target": 0.99}]},
            "deployment": {"device": "cpu", "runtime": "ort"},
            "budget": {"gpu_hours": 4},
        }

    def tearDown(self):
        self.directory.cleanup()

    def load_site(self, path, llm_endpoint=None, vlm_endpoint=None, load=session.load_site):
        """The site file's context with the fake pack's binding as its catalog."""
        context = load(path, llm_endpoint, vlm_endpoint)
        bindings = BindingCatalog(context.models, [self.binding], defaults=context.defaults)
        return replace(context, bindings=bindings)

    def run_action(self, action, **values):
        """The action with the gateway's compute backend, on this test's worker."""
        compute = ComputeJobs.shared(self.config.parent).compute
        return run_action(self.config, "owner", action, values, compute=compute)

    def started(self, answerer):
        task = {**self.task, "decisions": {"answerer": answerer}}
        plan_id = self.run_action("plan-create", task=task, idempotency_key="create")["plan_id"]
        self.run_action("start", plan_id=plan_id, executor="executor", idempotency_key="start")
        return plan_id

    def until_decide(self, plan_id):
        """Poll as the plan executor does, answering gear decisions with their recommendation."""
        answered = []
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            status = self.run_action("status", plan_id=plan_id)
            if status["next"] == "gear_decision":
                decision = status["decision"]
                # the plan's status says where the gear's run waits
                self.assertEqual(status["active"]["progress"]["running"], [decision["step"]])
                answer = {
                    "step": decision["step"],
                    "answer": decision["recommendation"],
                    "answered_by": "default",
                }
                key = f"decide-{decision['step']}"
                self.run_action("decision-answer", plan_id=plan_id, decision=answer, idempotency_key=key)
                answered.append(decision["point"])
            elif status["next"] != "wait":
                return status, answered
            time.sleep(POLL_SECONDS)
        self.fail("the plan never needed a decision")

    def test_the_scripted_flow_reaches_the_supervisors_decision_with_the_runs_values(self):
        plan_id = self.started("policy")

        status, answered = self.until_decide(plan_id)

        self.assertEqual((status["next"], answered), ("decide", []))
        stage = status["attempts"][0]["stages"][0]
        self.assertEqual((stage["status"], stage["values"]), ("succeeded", {"kpi": 1}))

    def test_deft_uses_the_configured_gear_images(self):
        production = json.loads(BUILTIN_CV_CONFIG.read_text())["data_gear"]["execution"]
        images = production["images"]
        if CV_IMAGE != images[production["default_image"]]:
            self.skipTest("Set KHAI_TEST_CV_IMAGE to the default image pinned in khai-cv.json")
        config = json.loads(self.config.read_text())
        config["data_gear"]["execution"].update(
            {key: production[key] for key in ("images", "default_image", "operation_images", "shm_size")}
        )
        self.config.write_text(json.dumps(config))

        with self.assertLogs("khai.harness.cv.gear_session", level="INFO") as logs:
            plan_id = self.started("agent")
            status, answered = self.until_decide(plan_id)
        self.assertEqual(status["next"], "decide", status)
        self.assertEqual(status["attempts"][0]["stages"][0]["values"], {"kpi": 1})
        self.assertEqual(set(answered), {"iteration_settings", "routing", "next_branch"})

        opened = [r.khai_event_fields["images"] for r in logs.records if r.msg == "gear.containers_opened"]
        self.assertIn(images, opened)
        jobs = [r.khai_event_fields for r in logs.records if r.msg == "job.submitted"]
        self.assertTrue({"analyze", "mine", "train", "evaluate"} <= {job["operation"] for job in jobs})
        for job in jobs:
            key = production["operation_images"].get(job["operation"], production["default_image"])
            self.assertEqual(job["image"], images[key], job["operation"])

    def test_the_agent_flow_reports_each_decision_and_continues_once_answered(self):
        plan_id = self.started("agent")

        status, answered = self.until_decide(plan_id)

        self.assertEqual(status["next"], "decide")
        self.assertTrue(answered)
        self.assertEqual(status["attempts"][0]["stages"][0]["values"], {"kpi": 1})
