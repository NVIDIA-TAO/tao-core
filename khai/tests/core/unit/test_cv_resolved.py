# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision values a Job carries are resolved from the given defaults and the described method
contracts (``capabilities.methods``), with a request's method on top."""

import json
from pathlib import Path

import pytest

from khai.core.cv.__main__ import main
from khai.core.cv.defaults import load
from khai.core.cv.resolved import (
    POOL,
    SCORING,
    Uses,
    job_values,
    method_choice,
    methods_table,
    resolve,
    with_values,
)
from khai.core.cv.workflows.declarations import declarations
from khai.core.errors import ValidationError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "methods"


def _contracts() -> dict:
    """Every method's described contract (``{"<module>.<method>": {"schema", "defaults"}}``): the
    fixtures the gear repos verify their declarations against (``/tmp`` golden captures of the
    base's ``schema.methods`` models and ``defaults.py`` values)."""
    return {path.stem: json.loads(path.read_text()) for path in FIXTURES.glob("*.json")}


CONTRACTS = _contracts()

OVERRIDES = {
    "methods": {"mining": {"knn_embedding": {"top_k": 7}}, "quantize": {"default": "ptq_fp16"}},
    "packs": {"scoring": {"coco": {"recall_points": 11}}},
    "planner": {"plan": {"reuse_identity": "image_id"}, "datasets": {"image_extensions": [".png"]}},
}


def test_values_are_resolved_from_the_given_defaults():
    values = resolve(
        load(OVERRIDES), Uses(("mining", "quantize"), (POOL, SCORING)), methods=CONTRACTS
    )
    options, scoring = values["options"], values["scoring"]
    assert options["methods"]["mining"]["params"]["top_k"] == 7
    assert options["methods"]["quantize"] == {"name": "ptq_fp16", "params": {"keep_fp32": []}}
    assert options["pool"] == {"identity_policy": "image_id"}
    assert scoring["coco"]["recall_points"] == 11
    assert set(options) == {"methods", "pool"}
    assert resolve(load(), Uses()) == {}


def test_a_requests_method_and_configuration_win_over_the_defaults():
    request = {"method": {"name": "ptq_int8", "params": {"calibration_samples": 64}}}
    assert method_choice(load(), "quantize", request, methods=CONTRACTS) == {
        "name": "ptq_int8",
        "params": {"calibration_samples": 64, "algorithm": "max", "exclude": [], "per_channel_weights": True},
    }
    policy = {"configuration": {"top_k": 2, "embedding_space": "x"}}
    assert method_choice(load(OVERRIDES), "mining", policy, methods=CONTRACTS)["params"]["top_k"] == 2


def test_every_methods_shipped_defaults_name_every_param_it_reads():
    """A worker fills nothing in (``khai.op.resolved.checked_params``): a method's described defaults
    are its params and name every required schema property (optional params the model defaults
    itself may be left out)."""
    for key, contract in CONTRACTS.items():
        required = set(contract["schema"].get("required") or ())
        assert required <= set(contract["defaults"]), (key, required - set(contract["defaults"]))


@pytest.mark.parametrize(
    "request_", [{"method": {"name": "no_such_method"}}, {"method": {"params": {"no_such_param": 1}}}]
)
def test_an_unknown_method_or_param_is_refused(request_):
    with pytest.raises(ValidationError):
        method_choice(load(), "mining", request_, methods=CONTRACTS)


def test_job_values_hold_every_modules_default_method_and_merge_into_a_job():
    values = job_values(load(), methods=CONTRACTS)
    marked = {
        key.partition(".")[0]
        for key, entry in CONTRACTS.items()
        if entry.get("module_default")
    }
    assert set(values["options"]["methods"]) == set(methods_table(load())) | marked
    assert values["options"]["methods"]["gap_analysis"]["name"] == "task_metrics"
    assert values["options"]["methods"]["compile"]["name"] == "tensorrt"
    assert set(values["options"]) == {"methods", "embedding_space", "pool", "datasets"}
    assert set(values["scoring"]) == {"tolerance", "coco", "retrieval"}
    job = with_values({"options": {"component": "x"}}, {"options": {"pool": {"identity_policy": "sha256"}}})
    assert job == {"options": {"component": "x", "pool": {"identity_policy": "sha256"}}}


def test_the_values_command_prints_the_job_values_with_overrides(tmp_path, capsys):
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text("packs:\n  scoring:\n    coco:\n      recall_points: 11\n")
    methods = tmp_path / "methods.json"
    capabilities = {"methods": CONTRACTS, "gears": declarations().model_dump()["gears"]}
    methods.write_text(json.dumps({"capabilities": capabilities}))
    main(["values", "--overrides", str(overrides), "--methods", str(methods)])
    printed = json.loads(capsys.readouterr().out)
    assert printed == job_values(
        load({"packs": {"scoring": {"coco": {"recall_points": 11}}}}), methods=CONTRACTS
    )


# The described method contracts (``capabilities.methods`` of a ``khai-op describe``, joined by the
# host's ``Offers.methods()``): ``{"<module>.<method>": {"operation", "schema", "defaults"}}``.
KNN_CONTRACT = CONTRACTS["mining.knn_embedding"]
METHODS = {"mining.knn_embedding": KNN_CONTRACT}
# A method the deployment's ``defaults.py`` does not ship: only the described contract knows it.
EXTRA_CONTRACT = {
    "operation": "mine",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["ratio"],
        "properties": {"ratio": {"type": "number", "exclusiveMinimum": 0}},
    },
    "defaults": {"ratio": 0.5},
}
METHODS_WITH_EXTRA = {**CONTRACTS, "mining.extra_method": EXTRA_CONTRACT}


def test_a_described_contract_supplies_the_method_params():
    """``method_choice`` resolves against ``methods``: the contract's defaults, the deployment's
    ``methods.<module>.<method>`` values, the request's ``configuration`` keys the schema names and
    the ``MethodSpec`` params on top, checked against the contract's schema."""
    defaults = load(OVERRIDES)  # methods.mining.knn_embedding.top_k = 7
    request = {"configuration": {"max_samples": 3, "not_a_param": 1}}
    described = method_choice(defaults, "mining", request, methods=METHODS)
    assert described == {
        "name": "knn_embedding",
        "params": {"top_k": 7, "max_samples": 3, "similarity_threshold": -1.0, "chunk_size": 512},
    }


def test_a_method_only_the_contract_knows_resolves_from_its_defaults():
    """A method ``defaults.py`` does not ship (a gear's new method) resolves from the described
    contract alone: its defaults and schema, no ``defaults.py`` entry required."""
    choice = method_choice(
        load(), "mining", {"method": {"name": "extra_method"}}, methods=METHODS_WITH_EXTRA
    )
    assert choice == {"name": "extra_method", "params": {"ratio": 0.5}}
    overridden = method_choice(
        load(),
        "mining",
        {"method": {"name": "extra_method", "params": {"ratio": 0.75}}},
        methods=METHODS_WITH_EXTRA,
    )
    assert overridden["params"] == {"ratio": 0.75}
    # and without the contract it is unknown:
    with pytest.raises(ValidationError):
        method_choice(load(), "mining", {"method": {"name": "extra_method"}}, methods=METHODS)


def test_a_module_is_text_the_defaults_and_the_contracts_name():
    """tao-khai lists no module: a site's defaults name the default method of a module of any
    name, and the described contracts say what the method takes."""
    contracts = {"toy_scale.toy_ruler": {"schema": {"type": "object"}, "defaults": {"unit": "mm"}}}
    defaults = load({"methods": {"toy_scale": {"default": "toy_ruler", "toy_ruler": {"unit": "cm"}}}})
    choice = method_choice(defaults, "toy_scale", methods=contracts)
    assert choice == {"name": "toy_ruler", "params": {"unit": "cm"}}
    assert resolve(defaults, Uses(("toy_scale",)), methods=contracts)["options"]["methods"] == {
        "toy_scale": choice
    }
    assert "toy_scale" in job_values(defaults, methods=contracts)["options"]["methods"]


def test_a_module_without_a_default_method_is_refused_naming_it():
    with pytest.raises(ValidationError) as error:
        method_choice(load(), "toy_scale", methods=METHODS)
    assert error.value.code == "unknown_method"
    assert "No method for module toy_scale" in error.value.message
    assert "methods.toy_scale.default" in error.value.message
    # a request that names the method needs no default
    contracts = {"toy_scale.toy_ruler": {"schema": {"type": "object"}, "defaults": {}}}
    named = method_choice(load(), "toy_scale", {"method": {"name": "toy_ruler"}}, methods=contracts)
    assert named == {"name": "toy_ruler", "params": {}}


def test_a_described_contracts_schema_refuses_invalid_params():
    for spec in (
        {"method": {"name": "extra_method", "params": {"ratio": -1}}},  # below exclusiveMinimum
        {"method": {"name": "extra_method", "params": {"ratio": "x"}}},
        {"method": {"name": "extra_method", "params": {"ratio": 0.5, "extra": 1}}},
        {"method": {"name": "knn_embedding", "params": {"top_k": "many"}}},
    ):
        with pytest.raises(ValidationError) as error:
            method_choice(load(), "mining", spec, methods=METHODS_WITH_EXTRA)
        assert error.value.code == "invalid_arguments"


def test_resolve_and_job_values_take_the_described_contracts():
    values = resolve(load(), Uses(("mining",)), methods=METHODS)
    assert values["options"]["methods"]["mining"]["name"] == "knn_embedding"
    every = job_values(load(), methods=METHODS_WITH_EXTRA)
    # every module's default method still resolves; only described ones took the contract path
    marked = {
        key.partition(".")[0]
        for key, entry in METHODS_WITH_EXTRA.items()
        if entry.get("module_default")
    }
    assert set(every["options"]["methods"]) == set(methods_table(load())) | marked
    assert every["options"]["methods"]["mining"]["params"]["top_k"] == 25
