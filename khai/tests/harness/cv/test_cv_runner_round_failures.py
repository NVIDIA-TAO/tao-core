# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A workflow's ``round_failures`` tolerates a bounded number of failed rounds: the failed step stays
FAILED, the rest of its round is skipped, ``round_failed`` is recorded and the next round runs. An
uncertain (receipt-less) interruption still needs explicit recovery.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness_cv_support import SIMPLE, deft_runner, local_defaults

from khai.core.cv.schema import ComponentSchemas
from khai.harness.cv.runner import (
    ComponentDescriptor,
    ComponentRegistry,
    RecoveryRequired,
    output_of,
)
from khai.harness.cv.runner.results import usage_by_part


def registry_with(failing):
    """A registry with ``increment`` plus a component that raises ``failing`` once."""
    registry, calls = ComponentRegistry(), {"flaky": 0}
    registry.register_function(
        ComponentDescriptor(id="increment", version="1", kind="checker"),
        lambda request: {"schema_version": 1, "value": request["value"] + 1},
        ComponentSchemas(SIMPLE, SIMPLE),
    )

    def flaky(request):
        calls["flaky"] += 1
        raise failing

    registry.register_function(
        ComponentDescriptor(id="flaky", version="1", kind="checker"),
        flaky,
        ComponentSchemas(SIMPLE, SIMPLE),
    )
    return registry, calls


def graph(flaky_steps=("i1_flaky",), max_failed=1):
    """Two rounds whose first steps may fail; a final step reads the round's value with a fallback."""
    steps = []
    for round_ in (1, 2):
        flaky = f"i{round_}_flaky"
        steps.append(
            {
                "id": flaky,
                "component": "flaky" if flaky in flaky_steps else "increment",
                "version": "1",
                "input": {"schema_version": 1, "value": 0},
                "part": "round",
            }
        )
        steps.append(
            {
                "id": f"i{round_}_after",
                "component": "increment",
                "version": "1",
                "input": {"schema_version": 1, "value": 0},
                "part": "round",
            }
        )
    steps.append(
        {
            "id": "report",
            "component": "increment",
            "version": "1",
            "input": {
                "schema_version": 1,
                "value": output_of("i1_flaky", "value", fallback=41),
            },
            "part": "final",
        }
    )
    out = {"schema_version": 1, "steps": steps}
    if max_failed is not None:
        out["round_failures"] = {"max": max_failed}
    return out


class RoundFailureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_a_tolerated_failure_skips_its_round_and_the_run_completes(self):
        registry, calls = registry_with(ValueError("trial failed"))
        runner = deft_runner(registry, self.root)
        run = runner.run(graph())
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(run["failed_rounds"], 1)
        self.assertEqual(run["steps"]["i1_flaky"]["status"], "failed")
        self.assertEqual(run["steps"]["i1_after"]["status"], "skipped")
        self.assertEqual(run["steps"]["i2_after"]["status"], "completed")
        events = {event["event"] for event in runner.events(run["id"])}
        self.assertIn("round_failed", events)
        # The final step read the failed step's fallback, not its (absent) result
        self.assertEqual(runner.result(run["id"], "report")["value"], 42)
        usage = usage_by_part(run, local_defaults())
        self.assertEqual(usage["round"]["failed"], 1)
        self.assertEqual(usage["round"]["skipped"], 1)

    def test_one_failure_over_the_max_needs_explicit_recovery(self):
        registry, calls = registry_with(ValueError("trial failed"))
        runner = deft_runner(registry, self.root)
        run_id = runner.create(graph(flaky_steps=("i1_flaky", "i2_flaky")))
        with self.assertRaises(ValueError):
            runner.resume(run_id)
        stored = runner.runs.get(run_id)
        self.assertEqual(stored["status"], "needs_recovery")
        self.assertEqual(stored["failed_rounds"], 1)
        self.assertEqual(stored["steps"]["i2_flaky"]["status"], "failed")
        failed_events = [e for e in runner.events(run_id) if e["event"] == "round_failed"]
        self.assertEqual(len(failed_events), 1)
        self.assertEqual(failed_events[0]["round"], 1)

    def test_an_uncertain_interruption_still_needs_explicit_recovery(self):
        registry, calls = registry_with(KeyboardInterrupt())
        runner = deft_runner(registry, self.root)
        run_id = runner.create(graph())
        with self.assertRaises(KeyboardInterrupt):
            runner.resume(run_id)
        stored = {e["event"] for e in runner.events(run_id)}
        self.assertNotIn("round_failed", stored)
        with self.assertRaises(RecoveryRequired):
            runner.resume(run_id)

    def test_a_failed_step_with_a_job_still_running_needs_recovery(self):
        registry, calls = registry_with(ValueError("trial failed"))
        runner = deft_runner(registry, self.root)
        run_id = runner.create(graph())
        running = SimpleNamespace(state=SimpleNamespace(terminal=False))
        with (
            patch.object(type(runner.operations.client), "jobs", return_value=["job-1"]),
            patch.object(
                type(runner.operations.client.ports.execution), "status", return_value=running
            ),
            self.assertRaises(ValueError),
        ):
            runner.resume(run_id)
        stored = runner.runs.get(run_id)
        self.assertEqual(stored["status"], "needs_recovery")
        self.assertEqual(stored["steps"]["i1_flaky"]["status"], "failed")
        self.assertNotIn(
            "round_failed", {e["event"] for e in runner.events(run_id)}
        )

    def test_a_graph_without_round_failures_behaves_as_before(self):
        registry, calls = registry_with(ValueError("trial failed"))
        runner = deft_runner(registry, self.root)
        run_id = runner.create(graph(max_failed=None))
        with self.assertRaises(ValueError):
            runner.resume(run_id)
        self.assertNotIn(
            "round_failed", {e["event"] for e in runner.events(run_id)}
        )


if __name__ == "__main__":
    unittest.main()
