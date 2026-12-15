# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo gear's step builders on a stand-in plan: ``prepare_propose_trial`` resolves the bound
model's search space before any Job; ``propose_trial`` emits the trial-proposer request and gives
the round's train step the ``hyperparameters`` slot.
"""

import unittest
from unittest import mock

import pytest

from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.config.models import loader
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.vocab import Answerer, ComponentId, Slot
from khai.core.errors import KhaiError
from khai.harness.cv.runner import output_of
from khai.harness.cv.runner.gears import StepPlan
from khai.harness.cv.runner.gears.hpo_gear.steps import prepare_propose_trial, propose_trial

SCHEMA = None  # the fixture model's config_schema, read once the declaration is installed
HPO_FIXTURE = ConfigSpec(name="hpo-test", models="hpo_fixture_models")


@pytest.fixture(autouse=True)
def _hpo_fixture_model():
    """Declare the ``hpo-fixture`` model (its ``automl`` markers are the search space) per test."""
    with installed(HPO_FIXTURE):
        yield


def fixture_schema():
    """The ``hpo-fixture`` model's JSON schema (its ``automl`` markers become the search space)."""
    global SCHEMA
    if SCHEMA is None:
        SCHEMA = loader.model_schema("hpo-fixture")
    return SCHEMA


def toy_plan(**overrides):
    """A plan with a stand-in binding carrying the fixture model's ``config_schema``: enough for
    the hpo builders, which read the manifest, slots, options and defaults only."""
    binding = mock.Mock(model="hpo-fixture", config={"seed": 7})
    binding.spec.manifest = {"config_schema": fixture_schema()}
    plan = StepPlan(
        None,
        binding,
        checkpoint={"id": "start"},
        datasets={},
        kpi=None,
        scoring=None,
        snapshots={},
        answerer=Answerer.POLICY,
        defaults=load_defaults({}),
        part="round",
    )
    for key, value in overrides.items():
        setattr(plan, key, value)
    return plan


OPTIONS = {"method": "random", "seed": 0, "default_first": True, "space": None}


class PrepareProposeTrialTests(unittest.TestCase):
    def test_the_models_default_space_is_resolved(self):
        plan = toy_plan()
        prepare_propose_trial(plan, OPTIONS)
        params = plan.hpo_space.params
        self.assertEqual(
            sorted(params), ["train.epochs", "train.learning_rate", "train.optimizer"]
        )
        self.assertEqual(params["train.learning_rate"].scale, "log")
        self.assertEqual(params["train.optimizer"].choices, ("adamw", "sgd"))

    def test_the_workflows_space_changes_merge_over_the_default(self):
        plan = toy_plan()
        options = {**OPTIONS, "space": {"params": {"train.learning_rate": None}}}
        prepare_propose_trial(plan, options)
        self.assertNotIn("train.learning_rate", plan.hpo_space.params)
        self.assertIn("train.epochs", plan.hpo_space.params)

    def test_a_model_without_a_config_schema_fails(self):
        plan = toy_plan()
        plan.binding.spec.manifest = {}
        with self.assertRaisesRegex(KhaiError, "config_schema"):
            prepare_propose_trial(plan, OPTIONS)

    def test_an_unknown_or_invalid_space_fails_before_any_job(self):
        plan = toy_plan()
        with self.assertRaises(KhaiError):
            prepare_propose_trial(
                plan, {**OPTIONS, "space": {"params": {"train.nope": {"low": 0, "high": 1}}}}
            )

    def test_fixed_epochs_conflicting_with_a_searched_epochs_fails(self):
        plan = toy_plan(step_options=[("train", {"tuning": "hyperparameters", "epochs": 5})])
        with self.assertRaisesRegex(KhaiError, "epochs"):
            prepare_propose_trial(plan, OPTIONS)
        # the same workflow without the epochs fix prepares fine
        plan = toy_plan(step_options=[("train", {"tuning": "hyperparameters"})])
        prepare_propose_trial(plan, OPTIONS)

    def test_a_grid_too_small_for_the_trials_fails_at_build(self):
        # the fixture grid has 3 (lr) x 10 (epochs) x 2 (optimizer) = 60 points
        plan = toy_plan(rounds=80)
        with self.assertRaisesRegex(KhaiError, "grid"):
            prepare_propose_trial(plan, {**OPTIONS, "method": "grid"})
        plan = toy_plan(rounds=4)
        prepare_propose_trial(plan, {**OPTIONS, "method": "grid"})


class ProposeTrialTests(unittest.TestCase):
    def test_the_request_carries_the_space_method_seed_and_gives_the_slot(self):
        plan = toy_plan(rounds=4)
        prepare_propose_trial(plan, OPTIONS)
        plan.round = 1
        propose_trial(plan, "i1_trial", OPTIONS)
        first = plan.slots[Slot.HYPERPARAMETERS]
        plan.give(Slot.EVALUATION, "i1_evaluate")
        plan.round = 2
        propose_trial(plan, "i2_trial", OPTIONS)
        step = plan.steps[-1]
        self.assertEqual(step["id"], "i2_trial")
        self.assertEqual(step["component"], ComponentId.TRIAL_PROPOSER)
        request = step["input"]
        self.assertEqual(request["model"], "hpo-fixture")
        self.assertEqual(request["trial"], 2)
        self.assertEqual(request["trials"], 4)
        self.assertEqual(request["method"], "random")
        self.assertEqual(request["seed"], 0)
        self.assertTrue(request["default_first"])
        self.assertEqual(request["base_config"], {"seed": 7})
        self.assertEqual(sorted(request["space"]["params"]),
                         ["train.epochs", "train.learning_rate", "train.optimizer"])
        self.assertEqual(request["grid_points"], 3)
        self.assertEqual(request["sample_attempts"], 20)
        self.assertEqual(len(request["history"]), 1)
        self.assertEqual(request["history"][0]["hyperparameters"]["$from"], "i1_trial")
        self.assertEqual(plan.slots[Slot.HYPERPARAMETERS],
                         output_of("i2_trial", "hyperparameters", fallback=first))
        self.assertEqual(plan.sources[Slot.HYPERPARAMETERS], "i2_trial")

    def test_later_rounds_reference_the_finished_trials_with_null_fallbacks(self):
        plan = toy_plan(rounds=4)
        prepare_propose_trial(plan, OPTIONS)
        plan.round = 1
        propose_trial(plan, "i1_trial", OPTIONS)
        plan.give(Slot.EVALUATION, "i1_evaluate")
        plan.sources[Slot.HYPERPARAMETERS] = "i1_trial"
        plan.sources[Slot.EVALUATION] = "i1_evaluate"
        plan.round = 2
        propose_trial(plan, "i2_trial", OPTIONS)
        history = plan.steps[-1]["input"]["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["hyperparameters"]["$from"], "i1_trial")
        self.assertEqual(history[0]["hyperparameters"]["path"], ["hyperparameters"])
        self.assertIsNone(history[0]["hyperparameters"]["else"])
        self.assertEqual(history[0]["evaluation"]["$from"], "i1_evaluate")
        self.assertIsNone(history[0]["evaluation"]["else"])


if __name__ == "__main__":
    unittest.main()


def _prior_plan(tmp_path, *findings):
    import yaml

    (tmp_path / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "hparam_findings": [
                    {
                        "id": fact_id,
                        "model": "hpo-fixture",
                        "parameter": parameter,
                        "range": span,
                        "effect": "measured",
                        "conditions": "site runs",
                        "source": {"kind": "experiment", "ref": "notes"},
                        "verified_at": "2026-12-09",
                        "verified_by": "site",
                    }
                    for fact_id, parameter, span in findings
                ],
            }
        )
    )
    return toy_plan(defaults=load_defaults({"planner": {"knowledge": {"registry_dir": str(tmp_path)}}}))


def test_registry_findings_narrow_the_default_space_and_are_recorded(tmp_path):
    plan = toy_plan()
    prepare_propose_trial(plan, OPTIONS)
    default = plan.hpo_space.params["train.learning_rate"]
    low, high = default.low * 2, default.high / 2
    plan = _prior_plan(
        tmp_path,
        ("lr_window", "train.learning_rate", {"low": low, "high": high}),
        ("optimizer_pick", "train.optimizer", {"choices": ["adamw"]}),
    )
    prepare_propose_trial(plan, OPTIONS)
    narrowed = plan.hpo_space.params
    assert (narrowed["train.learning_rate"].low, narrowed["train.learning_rate"].high) == (low, high)
    assert narrowed["train.learning_rate"].scale == default.scale
    assert narrowed["train.optimizer"].choices == ("adamw",)
    assert [item["id"] for item in plan.hpo_prior] == ["lr_window", "optimizer_pick"]
    propose_trial(plan, "propose", OPTIONS)
    assert [item["id"] for item in plan.steps[-1]["input"]["prior"]] == ["lr_window", "optimizer_pick"]


def test_an_explicit_workflow_range_wins_over_a_finding_and_a_disjoint_finding_is_skipped(tmp_path):
    plan = toy_plan()
    prepare_propose_trial(plan, OPTIONS)
    default = plan.hpo_space.params["train.learning_rate"]
    plan = _prior_plan(
        tmp_path,
        ("lr_window", "train.learning_rate", {"low": default.low * 2, "high": default.high / 2}),
        ("optimizer_none", "train.optimizer", {"choices": ["lion"]}),
    )
    space = {
        "params": {"train.learning_rate": {"low": default.low, "high": default.high, "scale": default.scale}}
    }
    prepare_propose_trial(plan, {**OPTIONS, "space": space})
    assert plan.hpo_space.params["train.learning_rate"].low == default.low
    assert plan.hpo_space.params["train.optimizer"].choices == ("adamw", "sgd")
    assert plan.hpo_prior == []


def test_a_trial_request_without_findings_is_unchanged(tmp_path):
    plan = toy_plan()
    prepare_propose_trial(plan, OPTIONS)
    propose_trial(plan, "propose", OPTIONS)
    assert "prior" not in plan.steps[-1]["input"]
