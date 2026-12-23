# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo gear end to end with no rule of it in this process: the automl image's describe
document is installed (``fixtures/describe/automl.json``), the ``hpo`` workflow is compiled and
run on the scripted backend (``hpo_scenario``), and the gear's ``decide`` Jobs — the
``propose_trial`` layout while the graph is built, the trial proposer in each round — and the
model's ``train`` layout are answered
with what the gear's own rules returned for exactly these requests (``recorded_decides``).
The compiled graph is the golden ``hpo`` graph (``fixtures/graphs/hpo.json``, compiled by the
in-process rules before they left tao-khai).
"""

import importlib.util
import json
import unittest

from hpo_scenario import FIXTURES, TRIALS, HpoRun
from recorded_decides import Artifacts

LAYOUT, PROPOSER = "hpo.propose_trial.layout", "hpo.propose"
TRAIN_LAYOUT = "model.train.layout"  # the model's ``train`` step is laid out by a decide Job too
RULES = "khai.harness.cv.runner.gears"  # where the gears' rules packages were before they moved


class HpoDecideJobsTests(unittest.TestCase):
    """One ``hpo`` run of two trials, every decision of the gear a ``decide`` Job."""

    @classmethod
    def setUpClass(cls):
        cls.scenario = HpoRun({})  # every decide Job gets the gear's recorded answer
        cls.addClassCleanup(cls.scenario.close)
        cls.graph = cls.scenario.graph()
        runner = cls.scenario.runner
        cls.key = runner.create(cls.graph)
        cls.built = list(cls.scenario.jobs.decides)  # the decide Jobs of the graph's build
        cls.run_state = runner.resume(cls.key)
        cls.results = runner.result(cls.key)

    def test_the_gears_rules_are_not_in_tao_khai(self):
        self.assertIsNone(importlib.util.find_spec(RULES))

    def test_the_compiled_graph_is_the_golden_graph(self):
        golden = json.loads((FIXTURES / "graphs" / "hpo.json").read_text())
        # the two compilations differ in their artifacts only (checkpoint and dataset snapshots)
        self.assertEqual(Artifacts.of(self.graph).tokens(self.graph), Artifacts.of(golden).tokens(golden))
        proposers = [step for step in self.graph["steps"] if step["component"] == PROPOSER]
        self.assertEqual([step["id"] for step in proposers], ["i1_trial", "i2_trial"])

    def test_one_layout_job_per_round_lays_out_the_graph(self):
        self.assertEqual([decide["component"] for decide in self.built], [LAYOUT, TRAIN_LAYOUT] * TRIALS)
        layouts = [decide for decide in self.built if decide["component"] == LAYOUT]
        self.assertEqual([decide["input"]["step_id"] for decide in layouts], ["i1_trial", "i2_trial"])
        first, second = (decide["input"]["state"] for decide in layouts)
        self.assertEqual((first["round"], first["hpo_space"], first["trial_history"]), (1, None, None))
        # the state the first layout returned is what the second receives
        self.assertEqual(second["round"], 2)
        self.assertEqual(second["trial_history"], [])
        self.assertIn("params", second["hpo_space"])
        self.assertEqual(second["sources"]["hyperparameters"], "i1_trial")

    def test_the_same_graph_is_built_again_without_another_layout_job(self):
        before = len(self.scenario.jobs.decides)
        self.assertEqual(self.scenario.graph(), self.graph)
        self.assertEqual(len(self.scenario.jobs.decides), before)

    def test_the_run_asks_the_proposer_once_per_trial_and_never_parks(self):
        self.assertEqual(self.run_state["status"], "succeeded")
        asked = self.scenario.jobs.decides[len(self.built):]
        self.assertEqual([decide["component"] for decide in asked], [PROPOSER] * TRIALS)
        self.assertEqual([decide["ask"] for decide in asked], [False] * TRIALS)  # the policy answerer
        self.assertEqual([decide["input"]["trial"] for decide in asked], [1, 2])
        # the second trial's request carries the first trial's proposal and evaluation
        (finished,) = asked[1]["input"]["history"]
        self.assertEqual(finished["hyperparameters"], {})
        self.assertEqual(finished["evaluation"]["metrics"], self.results["i1_evaluate"]["metrics"])

    def test_a_trial_trains_with_the_proposed_hyperparameters(self):
        first, second = self.results["i1_trial"], self.results["i2_trial"]
        self.assertEqual((first["default"], first["hyperparameters"]), (True, {}))
        self.assertFalse(second["default"])
        self.assertTrue(second["hyperparameters"])
        self.assertEqual(self.scenario.model.hyperparameters, [{}, second["hyperparameters"]])

    def test_keep_best_keeps_the_better_trial(self):
        self.assertEqual([self.results[f"i{n}_best"]["accepted"] for n in (1, 2)], [True, False])
        self.assertEqual(self.results["i2_best"]["checkpoint"], self.results["i1_train"]["checkpoint"])

    def test_the_run_submits_six_decide_jobs(self):
        """What one ``hpo`` run of two trials costs in decide Jobs: the layouts of its trial and
        train steps and a proposal per trial (re-building the same graph re-attaches the layouts)."""
        components = [decide["component"] for decide in self.scenario.jobs.decides]
        self.assertEqual(components, [LAYOUT, TRAIN_LAYOUT, LAYOUT, TRAIN_LAYOUT, PROPOSER, PROPOSER])


if __name__ == "__main__":
    unittest.main()
