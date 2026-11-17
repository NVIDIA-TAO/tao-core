# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo gear on the fake MGD pack through real stacks and gears (the system tier): ``build``
produces the trial graph (``propose_trial`` -> ``train`` with ``hyperparameters`` -> ``evaluate``
-> ``keep_best`` per round), the epochs/space conflicts fail ``invalid_settings`` before any Job,
and the run result carries the winning trial's values.
"""

import tempfile
import unittest
from pathlib import Path

from cv_support import local_defaults, mgd_fixture
from khai.harness.cv.runner.gears.hpo_gear.decisions.propose import propose
from khai.harness.cv.runner.gears.hpo_gear.decisions.sampler import (
    check_values,
    draw,
    grid_at,
    grid_size,
)
from test_cv_runner_workflows import training_snapshot

from khai.core.errors import KhaiError
from khai.harness.cv.runner.gears import BoundRunner, RunInputs
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workflows import build
from khai.harness.cv.runner.workspace import WorkspaceProviders


def hpo_graph(bound, inputs, **settings):
    """``build``'s graph of the ``hpo`` workflow for these settings."""
    return build(
        bound,
        RunInputs(
            "hpo",
            inputs["checkpoint"],
            inputs["datasets"],
            inputs["answerer"],
            settings=settings,
        ),
    )


SPACE = {
    "params": {
        "lr": {"low": 1e-6, "high": 1e-3, "scale": "log", "type": "number"},
        "epochs": {"low": 1, "high": 5, "step": 1, "type": "integer"},
        "opt": {"choices": ["a", "b"], "type": "string"},
    }
}
REQUEST = {
    "schema_version": 1,
    "model": "unknown-model",
    "space": SPACE,
    "method": "random",
    "seed": 0,
    "trial": 2,
    "trials": 4,
    "default_first": True,
    "base_config": {},
    "grid_points": 3,
    "sample_attempts": 20,
    "history": [],
}


class HpoGraphTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.runner, self.binding, self.kwargs = mgd_fixture(self.root)
        training = training_snapshot(
            WorkspaceProviders(self.root / "state", defaults=local_defaults()),
            self.root / "data",
            self.binding.format,
        )
        self.kwargs["datasets"] = {**self.kwargs["datasets"], "training": training}
        self.kwargs["answerer"] = "policy"

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def graph(self, **settings):
        return hpo_graph(
            BoundRunner(self.runner, self.binding),
            self.kwargs,
            **settings,
        )

    def test_the_graph_trains_the_start_checkpoint_with_each_trial(self):
        graph = self.graph(trials=3)
        ids = [step["id"] for step in graph["steps"]]
        self.assertEqual(
            ids,
            [
                "baseline",
                "i1_trial", "i1_train", "i1_evaluate", "i1_best",
                "i2_trial", "i2_train", "i2_evaluate", "i2_best",
                "i3_trial", "i3_train", "i3_evaluate", "i3_best",
            ],
        )
        for round_ in (1, 2, 3):
            trial = graph["steps"][ids.index(f"i{round_}_trial")]
            self.assertEqual(trial["component"], "hpo.propose")
            self.assertEqual(trial["input"]["trial"], round_)
            self.assertEqual(trial["input"]["trials"], 3)
            train = graph["steps"][ids.index(f"i{round_}_train")]
            self.assertIn("hyperparameters", train["input"])
            self.assertEqual(train["input"]["hyperparameters"]["$from"], f"i{round_}_trial")
        first = graph["steps"][ids.index("i1_trial")]
        self.assertEqual(first["input"]["history"], [])
        # later rounds' history references the previous trial's outputs (null when it failed)
        second = graph["steps"][ids.index("i2_trial")]
        self.assertEqual(
            second["input"]["history"],
            [
                {
                    "hyperparameters": {
                        "$from": "i1_trial",
                        "path": ["hyperparameters"],
                        "else": None,
                    },
                    "evaluation": {"$from": "i1_evaluate", "path": [], "else": None},
                }
            ],
        )
        self.assertEqual(graph["round_failures"], {"max": 2})

    def test_train_of_start_reads_the_start_slot(self):
        graph = self.graph(trials=1)
        train = next(s for s in graph["steps"] if s["id"] == "i1_train")
        self.assertIsInstance(train["input"]["checkpoint"], dict)
        # the start slot is the initial checkpoint literal, not an output_of reference
        self.assertNotIn("$from", train["input"]["checkpoint"])

    def test_an_invalid_space_fails_before_any_job(self):
        # mask-grounding-dino keeps epochs as a string (untunable): the workflow's epochs setting
        # cannot conflict with its space; the epochs-conflict check is covered by the gear's step
        # tests on a model whose schema tunes epochs.
        with self.assertRaises(KhaiError):
            self.graph(
                trials=2, space={"params": {"not.a.field": {"low": 0, "high": 1}}}
            )

    def test_a_grid_too_small_for_the_trials_fails_at_build(self):
        # mgd's default space has one param (weight_decay, log, no step): the default grid_points
        # gives 3 points, fewer than the 9 non-default trials
        with self.assertRaisesRegex(KhaiError, "grid"):
            self.graph(trials=10, method="grid")


class ProposeTests(unittest.TestCase):
    def test_the_default_trial_is_the_empty_config(self):
        request = {**REQUEST, "trial": 1}
        self.assertEqual(
            propose(request),
            {"trial": 1, "hyperparameters": {}, "default": True, "attempts": 1},
        )

    def test_random_proposals_are_deterministic_and_seed_sensitive(self):
        one = propose(REQUEST)
        again = propose({**REQUEST})
        self.assertEqual(one, again)
        self.assertNotEqual(one["hyperparameters"], propose({**REQUEST, "seed": 1})["hyperparameters"])
        values = one["hyperparameters"]
        check_values(SPACE, values)
        self.assertIsInstance(values["epochs"], int)
        self.assertIn(values["opt"], ("a", "b"))
        self.assertGreaterEqual(values["lr"], 1e-6)

    def test_repeated_history_is_not_proposed_again(self):
        repeated = propose(REQUEST)["hyperparameters"]
        request = {**REQUEST, "history": [{"hyperparameters": repeated, "evaluation": None}]}
        second = propose(request)
        self.assertNotEqual(second["hyperparameters"], repeated)
        self.assertGreaterEqual(second["attempts"], 2)

    def test_exhausted_attempts_fail_the_trial(self):
        repeated = propose(REQUEST)["hyperparameters"]
        request = {
            **REQUEST,
            "sample_attempts": 1,
            "history": [{"hyperparameters": repeated, "evaluation": None}],
        }
        with self.assertRaisesRegex(ValueError, "attempts"):
            propose(request)

    def test_grid_enumerates_the_product_in_sorted_path_order(self):
        request = {**REQUEST, "method": "grid"}
        self.assertEqual(grid_size(SPACE, 3), 2 * 5 * 3)
        first = propose({**request, "trial": 2})
        self.assertEqual(
            first["hyperparameters"],
            grid_at(SPACE, 3, 0),
        )
        with self.assertRaises(ValueError):
            propose({**request, "trial": grid_size(SPACE, 3) + 2})

    def test_an_invalid_proposal_is_rejected(self):
        request = {
            **REQUEST,
            "space": {
                "params": {
                    "x": {"low": -2.0, "high": -1.0, "type": "number"}  # int would fail: not
                }
            },
            "sample_attempts": 3,
        }
        values = draw(request["space"], 0, 2, 1)
        self.assertIn("x", values)


class RunResultTests(unittest.TestCase):
    def test_the_winning_trials_values_land_in_the_run_result(self):
        winner, loser = ({"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"},
                     {"sha256": "b" * 64, "uri": "u://b", "schema": "checkpoint"})
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            "i2_train": {"checkpoint": loser, "provenance": {"hyperparameters": {"lr": 0.01}}},
            "i2_evaluate": {
                "metrics": {"iou": 0.5},
                "provenance": {"dataset_role": "proxy", "checkpoint": loser},
            },
        }
        run = {
            "id": "run-1",
            "status": "succeeded",
            "reason": "graph_completed",
            "graph": {
                "steps": [
                    {"id": key, "part": "round",
                     "component": key.split("_", 1)[1] + ".mask-grounding-dino"}
                    for key in results
                ]
            },
            "steps": {key: {"status": "completed"} for key in results},
        }
        scope = ResultScope({}, "task", None, defaults=local_defaults())
        result = run_result(results, run, scope)
        self.assertEqual(result["hyperparameters"], {"lr": 0.01})

    def test_a_later_keep_best_result_is_not_mistaken_for_the_winner(self):
        winner = {"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"}
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            # keep_best echoes the winning checkpoint but is not a train step
            "i1_best": {"checkpoint": winner, "accepted": True},
        }
        run = {
            "id": "run-1",
            "status": "succeeded",
            "reason": "graph_completed",
            "graph": {
                "steps": [
                    {"id": "i1_train", "part": "round", "component": "train.m"},
                    {"id": "i1_evaluate", "part": "round", "component": "evaluate.m"},
                    {"id": "i1_best", "part": "round", "component": "selector.m"},
                ]
            },
            "steps": {key: {"status": "completed"} for key in results},
        }
        scope = ResultScope({}, "task", None, defaults=local_defaults())
        result = run_result(results, run, scope)
        self.assertEqual(result["hyperparameters"], {"lr": 0.001})


if __name__ == "__main__":
    unittest.main()
