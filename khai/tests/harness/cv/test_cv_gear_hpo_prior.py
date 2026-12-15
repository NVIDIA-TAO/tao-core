# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: the HPO gear's knowledge prior and TrialProposalRequest.prior."""

from unittest import mock

import pytest
import yaml

from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.config.models import loader
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema.components import TrialProposalRequest
from khai.core.cv.vocab import Answerer
from khai.harness.cv.runner.gears import StepPlan
from khai.harness.cv.runner.gears.hpo_gear.decisions.sampler import draw
from khai.harness.cv.runner.gears.hpo_gear.steps import prepare_propose_trial, propose_trial

HPO_FIXTURE = ConfigSpec(name="hpo-test", models="hpo_fixture_models")
OPTIONS = {"method": "random", "seed": 0, "default_first": True, "space": None}


@pytest.fixture(autouse=True)
def _fixture_model():
    with installed(HPO_FIXTURE):
        yield


def plan(registry_dir=None, model="hpo-fixture"):
    binding = mock.Mock(model=model, config={"seed": 7})
    binding.spec.manifest = {"config_schema": loader.model_schema("hpo-fixture")}
    overrides = {"planner": {"knowledge": {"registry_dir": str(registry_dir)}}} if registry_dir else {}
    return StepPlan(
        None,
        binding,
        checkpoint={"id": "start"},
        datasets={},
        kpi=None,
        scoring=None,
        snapshots={},
        answerer=Answerer.POLICY,
        defaults=load_defaults(overrides),
        part="round",
    )


def layer(tmp_path, *findings, model="hpo-fixture"):
    (tmp_path / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "hparam_findings": [
                    {
                        "id": fact_id,
                        "model": finding_model or model,
                        "parameter": parameter,
                        "range": span,
                        "effect": "measured",
                        "conditions": "site",
                        "source": {"kind": "experiment", "ref": "n"},
                        "verified_at": "2026-12-09",
                        "verified_by": "qa",
                    }
                    for fact_id, parameter, span, finding_model in findings
                ],
            }
        )
    )
    return tmp_path


def resolved(registry_dir=None, options=OPTIONS, model="hpo-fixture"):
    p = plan(registry_dir, model)
    prepare_propose_trial(p, options)
    return p


def test_registry_dir_none_reads_the_shipped_registry_and_changes_nothing_for_an_unknown_model():
    p = resolved()
    assert p.hpo_prior == [] and p.hpo_space.params["train.optimizer"].choices == ("adamw", "sgd")


def test_a_choices_finding_does_not_narrow_a_range_param_and_vice_versa(tmp_path):
    p = resolved(
        layer(
            tmp_path,
            ("a", "train.learning_rate", {"choices": [1e-3]}, None),
            ("b", "train.optimizer", {"low": 0, "high": 1}, None),
        )
    )
    assert p.hpo_prior == []
    assert p.hpo_space.params["train.optimizer"].choices == ("adamw", "sgd")


def test_a_disjoint_range_finding_is_skipped(tmp_path):
    p = resolved(layer(tmp_path, ("far", "train.learning_rate", {"low": 1.0, "high": 2.0}, None)))
    assert p.hpo_prior == [] and p.hpo_space.params["train.learning_rate"].high == pytest.approx(1e-2)


def test_a_single_point_finding_is_skipped(tmp_path):
    p = resolved(layer(tmp_path, ("point", "train.learning_rate", {"low": 1e-3, "high": 1e-3}, None)))
    assert p.hpo_prior == []


def test_findings_for_another_model_do_not_apply(tmp_path):
    p = resolved(layer(tmp_path, ("other", "train.optimizer", {"choices": ["sgd"]}, "another-model")))
    assert p.hpo_prior == [] and p.hpo_space.params["train.optimizer"].choices == ("adamw", "sgd")


def test_a_finding_for_a_param_not_in_the_space_is_ignored(tmp_path):
    p = resolved(layer(tmp_path, ("ghost", "train.momentum", {"low": 0.1, "high": 0.9}, None)))
    assert p.hpo_prior == []


def test_an_explicit_null_removal_is_not_resurrected_by_a_finding(tmp_path):
    options = {**OPTIONS, "space": {"params": {"train.optimizer": None}}}
    p = resolved(layer(tmp_path, ("pick", "train.optimizer", {"choices": ["sgd"]}, None)), options)
    assert "train.optimizer" not in p.hpo_space.params and p.hpo_prior == []


def test_an_explicit_override_of_another_param_does_not_block_a_finding(tmp_path):
    options = {
        **OPTIONS,
        "space": {"params": {"train.learning_rate": {"low": 1e-4, "high": 1e-3, "scale": "log"}}},
    }
    p = resolved(layer(tmp_path, ("pick", "train.optimizer", {"choices": ["sgd"]}, None)), options)
    assert p.hpo_space.params["train.optimizer"].choices == ("sgd",) and [r["id"] for r in p.hpo_prior] == [
        "pick"
    ]


def test_two_findings_for_one_param_narrow_in_turn_and_both_are_recorded(tmp_path):
    p = resolved(
        layer(
            tmp_path,
            ("w1", "train.learning_rate", {"low": 1e-4, "high": 5e-3}, None),
            ("w2", "train.learning_rate", {"low": 2e-4, "high": 1e-2}, None),
        )
    )
    lr = p.hpo_space.params["train.learning_rate"]
    assert (lr.low, lr.high) == (pytest.approx(2e-4), pytest.approx(5e-3))
    assert sorted(ref["id"] for ref in p.hpo_prior) == ["w1", "w2"]


def test_the_narrowed_param_keeps_its_type_scale_and_step(tmp_path):
    p = resolved(layer(tmp_path, ("ep", "train.epochs", {"low": 2, "high": 6}, None)))
    epochs = p.hpo_space.params["train.epochs"]
    assert (epochs.low, epochs.high, epochs.step, epochs.type) == (2, 6, 1, "integer")


def test_a_fractional_finding_on_an_integer_param_never_samples_outside_the_finding(tmp_path):
    p = resolved(layer(tmp_path, ("ep", "train.epochs", {"low": 2.5, "high": 4.5}, None)))
    space = p.hpo_space.model_dump(mode="json", exclude_unset=True, exclude_none=True)
    values = {draw(space, seed, 1, 0)["train.epochs"] for seed in range(200)}
    assert values <= {3, 4}, values


def test_the_prior_reaches_a_valid_trial_request(tmp_path):
    p = resolved(layer(tmp_path, ("pick", "train.optimizer", {"choices": ["sgd"]}, None)))
    p.round, p.rounds = 1, 3
    propose_trial(p, "propose", OPTIONS)
    request = p.steps[-1]["input"]
    TrialProposalRequest.check(request, "qa")
    assert request["prior"][0]["id"] == "pick" and request["prior"][0]["layer"] == "site"


def test_an_old_trial_request_without_prior_still_validates():
    p = resolved()
    p.round, p.rounds = 1, 3
    propose_trial(p, "propose", OPTIONS)
    request = dict(p.steps[-1]["input"])
    request.pop("prior", None)
    TrialProposalRequest.check(request, "qa")
    import json

    assert TrialProposalRequest.model_validate_json(json.dumps(request)).prior == []
