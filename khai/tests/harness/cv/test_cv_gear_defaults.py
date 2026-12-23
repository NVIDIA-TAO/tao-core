# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's defaults are its own: the ``defaults.values`` of its ``gear.yaml``, read from the
described image's document, with the site's overrides of them (``cv_defaults`` ``gears.<gear
name>.<key>`` of the site file) on top. tao-khai's CV defaults hold none of them.

One gateway per test (``toy_site_support.ToyGateway``) with toy documents only: the site is loaded
by ``load_site`` from the describe store, and a plan of the toy workflow runs through
``CvService`` and the one gear session, its Jobs scripted. What a layout decision of the toy gear
receives as ``state.defaults`` is what the gear's code reads.

* The split of a stage's budget is the gear's declared default: another document gives another
  split, with the same tao-khai code.
* A site override reaches the layout's ``state.defaults`` and changes what the gear lays out.
* An override of a gear no described image declares, a value the gear's ``defaults.schema``
  refuses, and the override key a split had in the CV defaults before are each refused.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from toy_site_support import BINDING, SITE_FILE, TOY, ToyGateway, ToyImage

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.validation import atomic_json
from khai.core.errors import ValidationError

TOY_GEAR, STORY_FLOW = "toy_gear", "toy_story_flow"
SPLITS = "budget_splits"
# The toy gear's own parts of a stage's budget: no file of tao-khai names them.
SPLIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["toy_work", "toy_spare"],
    "properties": {
        "toy_work": {"type": "number", "minimum": 0, "maximum": 1},
        "toy_spare": {"type": "number", "minimum": 0, "maximum": 1},
    },
}
def task(site: Path) -> dict[str, Any]:
    """A CV request for the toy workflow on the site's model; ``site``: the gateway's root, under
    whose data store the request's proxy sits (the site file's ``stores.data`` root)."""
    return {
        "schema_version": 1,
        "workflow": STORY_FLOW,
        "task": "embedding.retrieval.v1",
        "model": {"id": BINDING},
        "data": {"proxy": f"file://{site}/data/proxy"},
        "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.9}]},
        "deployment": {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"},
        "budget": {"gpu_hours": 2},
        "decisions": {"answerer": "policy"},
    }


def splitting_image(folder: Path, split: Mapping[str, float]) -> ToyImage:
    """The toy gear's image whose ``gear.yaml`` also declares ``split`` as the gear's
    ``budget_splits`` default, its document written under ``folder``."""
    document = TOY.document()
    defaults = document["capabilities"]["gears"][TOY_GEAR]["gear"]["defaults"]
    defaults["values"][SPLITS] = dict(split)
    defaults["schema"]["properties"][SPLITS] = SPLIT_SCHEMA
    folder.mkdir()
    (folder / "describe.json").write_text(json.dumps(document))
    return ToyImage(TOY.key, str(folder))


def override(gateway: ToyGateway, cv_defaults: Mapping[str, Any]) -> None:
    """Write ``cv_defaults`` into the gateway's site file, as a site overrides the CV defaults."""
    site = json.loads((gateway.root / SITE_FILE).read_text())
    atomic_json(gateway.root / SITE_FILE, {**site, "cv_defaults": dict(cv_defaults)})


def laid_out(gateway: ToyGateway) -> tuple[dict[str, Any], int]:
    """A new plan of the toy workflow run to the end of its first stage: the ``state.defaults``
    its layout decision received, and how many pool checks the layout's answer became."""
    first_job = len(gateway.ran)
    gateway.settle(gateway.start(task(gateway.root)))
    jobs = gateway.ran[first_job:]
    layout = next(job for job in jobs if job.component == "toy.layout")
    checks = [job for job in jobs if job.component == "inspect.pool.remaining"]
    return layout.options["input"]["state"]["defaults"], len(checks)


@pytest.fixture
def gateway(tmp_path: Path) -> ToyGateway:
    """A gateway whose site has the model image alone."""
    return ToyGateway(tmp_path / "gateway")


def test_a_stages_budget_split_is_its_gears_declared_default(gateway, tmp_path):
    """The same code reads two documents: the split the layout receives is each document's."""
    first, second = {"toy_work": 0.8, "toy_spare": 0.2}, {"toy_work": 0.5, "toy_spare": 0.5}
    image = splitting_image(tmp_path / "first", first)
    gateway.install(image)
    defaults, _ = laid_out(gateway)
    assert defaults[SPLITS] == first

    gateway.remove(image)
    gateway.install(splitting_image(tmp_path / "second", second))
    defaults, _ = laid_out(gateway)
    assert defaults[SPLITS] == second

    assert "deployment" not in load_cv_defaults()["planner"]


def test_the_layout_receives_the_gears_declared_defaults_as_they_are(gateway):
    gateway.install(TOY)
    declared = TOY.document()["capabilities"]["gears"][TOY_GEAR]["gear"]["defaults"]["values"]

    defaults, checks = laid_out(gateway)

    assert {key: defaults[key] for key in declared} == declared
    assert checks == declared["checks"] == 2


def test_a_site_override_of_a_gears_default_reaches_the_layout(gateway, tmp_path):
    """``gears.<gear name>.<key>`` replaces the value of the key; the gear's other defaults stay."""
    split = {"toy_work": 0.8, "toy_spare": 0.2}
    gateway.install(splitting_image(tmp_path / "image", split))
    override(gateway, {"gears": {TOY_GEAR: {"checks": 3}}})

    assert gateway.context().defaults["gears"] == {TOY_GEAR: {"checks": 3}}
    defaults, checks = laid_out(gateway)

    assert (defaults["checks"], defaults[SPLITS]) == (3, split)
    assert checks == 3  # the toy layout lays out one pool check per ``defaults.checks``


def test_an_overridden_split_replaces_the_declared_one_whole(gateway, tmp_path):
    gateway.install(splitting_image(tmp_path / "image", {"toy_work": 0.8, "toy_spare": 0.2}))
    replaced = {"toy_work": 0.25, "toy_spare": 0.75}
    override(gateway, {"gears": {TOY_GEAR: {SPLITS: replaced}}})

    defaults, _ = laid_out(gateway)

    assert defaults[SPLITS] == replaced


def test_an_override_for_a_gear_no_image_declares_is_refused(gateway):
    """Before the gear's image is installed, and for a name no installed gear has."""
    override(gateway, {"gears": {TOY_GEAR: {"checks": 3}}})
    with pytest.raises(ValidationError) as before:
        gateway.context()
    gateway.install(TOY)
    gateway.context()  # the same override loads once an image declares the gear
    override(gateway, {"gears": {"absent_gear": {"checks": 3}}})
    with pytest.raises(ValidationError) as absent:
        gateway.context()

    assert (before.value.code, absent.value.code) == ("invalid_config", "invalid_config")
    assert "gears.toy_gear: no installed gear of that name declares defaults" in before.value.message
    assert "gears.absent_gear: no installed gear of that name declares defaults" in absent.value.message
    assert "['toy_gear']" in absent.value.message  # the gears that do


@pytest.mark.parametrize(
    ("values", "issue"),
    [
        ({"checks": 0}, "gears.toy_gear: checks does not fit the gear's defaults.schema (minimum)"),
        ({"checks": "two"}, "gears.toy_gear: checks does not fit the gear's defaults.schema (type)"),
        (
            {"chekcs": 3},
            "gears.toy_gear: chekcs does not fit the gear's defaults.schema (additionalProperties)",
        ),
        (
            {"methods": {"unknown": "choice"}},
            "gears.toy_gear.methods.unknown: the gear declares no default method"
            " for that module; the modules it does are []",
        ),
    ],
)
def test_a_value_the_gears_schema_refuses_is_refused(gateway, values, issue):
    """The error names the gear, the key and the schema issue."""
    gateway.install(TOY)
    override(gateway, {"gears": {TOY_GEAR: values}})

    with pytest.raises(ValidationError) as refused:
        gateway.context()

    assert refused.value.code == "invalid_config"
    assert refused.value.message == f"cv_defaults {issue}"


def test_the_key_a_split_had_in_the_cv_defaults_is_refused_naming_the_new_key(gateway):
    gateway.install(TOY)
    old = {"planner": {"deployment": {SPLITS: {TOY_GEAR: {"toy_work": 1.0}}}}}
    override(gateway, old)

    with pytest.raises(ValueError, match="planner.deployment.budget_splits is not a value") as refused:
        gateway.context()

    assert "Override it under gears.<gear name>.budget_splits" in str(refused.value)
