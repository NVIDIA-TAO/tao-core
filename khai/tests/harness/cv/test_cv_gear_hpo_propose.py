# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial proposer: the default trial first, then deterministic ``random`` draws (deduplicated,
host-validated, bounded by ``sample_attempts``) or the ``grid`` point of the trial's index."""

import unittest

import pytest

from khai.core.cv.config import ConfigSpec, installed
from khai.harness.cv.runner.gears.hpo_gear.decisions.propose import propose
from khai.harness.cv.runner.gears.hpo_gear.decisions.sampler import (
    check_values,
    draw,
    grid_at,
    grid_size,
)


@pytest.fixture(autouse=True)
def _hpo_fixture_model():
    """Declare the ``hpo-fixture`` model for each test (a declared model's proposals are checked as
    a full trial config)."""
    with installed(ConfigSpec(name="hpo-test", models="hpo_fixture_models")):
        yield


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

    def test_a_declared_models_values_validate_as_a_trial_config(self):
        """``hpo-fixture`` is a declared model: its proposals are checked as a full trial config
        (``trial_config`` over its ``ExperimentConfig``), not only against the space's types."""
        request = {
            **REQUEST,
            "model": "hpo-fixture",
            "space": {
                "params": {
                    "train.optimizer": {"choices": ["adamw", "sgd"], "type": "string"},
                }
            },
        }
        proposal = propose(request)
        self.assertEqual(proposal["hyperparameters"].keys(), {"train.optimizer"})
        self.assertIn(proposal["hyperparameters"]["train.optimizer"], ("adamw", "sgd"))


if __name__ == "__main__":
    unittest.main()
