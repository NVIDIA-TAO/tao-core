# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's component may run as an operation of the gear's own name: tao-khai lists no such
operation (``vocab.Operation``); the name is valid when the describe document of the image that
declares the component offers it. The toy system gear (``tests/fixtures/toy_gear_system``)
declares ``toy.measure`` as a ``toy_measure`` Job. With the image's document offering the
operation its step runs; with a document that does not, the workflow is not listed and a request
naming it is refused where the workflow is checked, naming the operation and the image asked.

A module is a name of the gear's own too: a component's ``uses.methods`` is valid when a
described image declares a method of the module (``capabilities.methods``); a workflow whose
step calls a component of an undescribed module lacks it, by name.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from toy_site_support import BINDING, KPI_METRIC, MODELS, TOY_SYSTEM, ToyGateway, ToyImage

from khai.core.cv.vocab import Operation
from khai.core.cv.workflows.declarations import builtin
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import KhaiError
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.workflows import default_workflows

OWN = "toy_measure"
COMPONENT, STEP, FLOW = "toy.measure", "toy_measure", "toy_system_flow"
LACKING = f"{OWN} for component {COMPONENT} in image {TOY_SYSTEM.key}"
REASON = f"Workflow {FLOW} needs {STEP} ({LACKING}), which no configured image offers"
def task(site: Path) -> dict[str, Any]:
    """A CV request for the toy system workflow on the site's model; ``site``: the gateway's root,
    under whose data store the request's proxy sits (the site file's ``stores.data`` root)."""
    return {
        "schema_version": 1,
        "workflow": FLOW,
        "task": "embedding.retrieval.v1",
        "model": {"id": BINDING},
        "data": {"proxy": f"file://{site}/data/proxy"},
        "kpi": {"objectives": [{"metric": KPI_METRIC, "target": 0.9}]},
        "budget": {"gpu_hours": 1},
        "decisions": {"answerer": "policy"},
    }


def not_offering(folder: Path) -> ToyImage:
    """The toy system gear's image with a describe document, written under ``folder``, that
    declares the component and does not offer its operation."""
    document = TOY_SYSTEM.document()
    del document["operations"][OWN]
    folder.mkdir()
    (folder / "describe.json").write_text(json.dumps(document))
    return ToyImage(TOY_SYSTEM.key, str(folder))


MODULE, METHOD = "toy_scale", "toy_ruler"
CONTRACT = {"operation": OWN, "schema": {"type": "object"}, "defaults": {}, "built": True}


def using_a_module(folder: Path, described: bool) -> ToyImage:
    """The toy system gear's image whose component runs a method of ``MODULE``, its document
    written under ``folder``; ``described``: whether the document declares a method of it."""
    document = TOY_SYSTEM.document()
    capabilities = document["capabilities"]
    capabilities["gears"]["toy_system_gear"]["components"][COMPONENT]["uses"] = {"methods": [MODULE]}
    if described:
        capabilities["methods"] = {f"{MODULE}.{METHOD}": CONTRACT}
    folder.mkdir()
    (folder / "describe.json").write_text(json.dumps(document))
    return ToyImage(TOY_SYSTEM.key, str(folder))


def offers_of(image: ToyImage) -> Offers:
    """A site of the model image and ``image``, both described."""
    documents = {MODELS.key: MODELS.document(), image.key: image.document()}
    return Offers.from_documents(documents, ImageRouting(MODELS.key, tuple(documents)))


@pytest.fixture
def gateway(tmp_path) -> Iterator[ToyGateway]:
    """A gateway with its model image alone, in a process that has loaded no gear's declarations."""
    with install_declarations(builtin()):
        yield ToyGateway(tmp_path / "site")


@pytest.fixture
def declared() -> Iterator[None]:
    """The toy system gear's declarations installed, as a site that offers the gear has them."""
    with install_declarations(offers_of(TOY_SYSTEM).declarations()):
        yield


def stage(gateway: ToyGateway) -> dict[str, Any]:
    """The first stage's record of a plan of ``task`` run until the stage ended."""
    plan_id = gateway.start(task(gateway.root))
    gateway.settle(plan_id)
    return gateway.stages(plan_id)[0]


def test_the_gears_operation_is_no_base_operation():
    declared_as = TOY_SYSTEM.document()["capabilities"]["gears"]["toy_system_gear"]["components"][COMPONENT]

    assert declared_as["operation"] == OWN
    assert OWN not in Operation.values()


def test_a_step_of_the_gears_own_operation_runs(gateway):
    gateway.install(TOY_SYSTEM)

    record = stage(gateway)

    assert (record["workflow"], record["status"]) == (FLOW, "succeeded")
    assert [(job.operation, job.component) for job in gateway.ran if job.step == STEP] == [(OWN, COMPONENT)]


def test_the_job_of_the_gears_own_operation_routes_to_its_image(declared):
    job = {"operation": OWN, "payload": {"options": {"component": COMPONENT}}}

    assert offers_of(TOY_SYSTEM).image_for(job) == TOY_SYSTEM.key


def test_an_offered_operation_leaves_the_workflow_nothing_lacking(declared):
    workflow = TOY_SYSTEM.document()["capabilities"]["gears"]["toy_system_gear"]["workflows"][FLOW]

    assert offers_of(TOY_SYSTEM).unoffered(workflow) == {}


def test_an_operation_its_image_does_not_offer_is_what_the_step_lacks(declared, tmp_path):
    image = not_offering(tmp_path / "image")
    workflow = image.document()["capabilities"]["gears"]["toy_system_gear"]["workflows"][FLOW]

    assert offers_of(image).unoffered(workflow) == {STEP: LACKING}


def test_a_module_is_valid_when_a_described_image_declares_a_method_of_it(declared, tmp_path):
    image = using_a_module(tmp_path / "image", described=True)
    workflow = image.document()["capabilities"]["gears"]["toy_system_gear"]["workflows"][FLOW]

    assert offers_of(image).modules() == {MODULE}
    assert offers_of(image).unoffered(workflow) == {}


def test_a_module_no_image_describes_is_what_the_step_lacks(declared, tmp_path):
    image = using_a_module(tmp_path / "image", described=False)
    workflow = image.document()["capabilities"]["gears"]["toy_system_gear"]["workflows"][FLOW]

    assert offers_of(image).modules() == frozenset()
    assert offers_of(image).unoffered(workflow) == {
        STEP: f"a method of module {MODULE} for component {COMPONENT}"
    }


def test_a_workflow_that_lacks_an_operation_is_not_listed_and_says_why(declared, tmp_path):
    registry = default_workflows(offers_of(not_offering(tmp_path / "image")))

    assert (registry.ids(), registry.unavailable()) == ([], {FLOW: REASON})


def test_a_request_naming_the_workflow_is_refused_with_the_operation_and_the_image(gateway, tmp_path):
    gateway.install(not_offering(tmp_path / "image"))

    with gateway.service() as service, pytest.raises(KhaiError) as refused:
        service.draft_task(task(gateway.root))

    assert refused.value.code == "invalid_task"
    assert list(refused.value.info.details["issues"]) == [f"<root>: {REASON}"]
    assert gateway.ran == []


def test_a_job_whose_image_does_not_offer_the_operation_is_refused_naming_both(declared, tmp_path):
    job = {"operation": OWN, "payload": {"options": {"component": COMPONENT}}}

    with pytest.raises(KhaiError) as refused:
        offers_of(not_offering(tmp_path / "image")).image_for(job)

    details = refused.value.info.details
    named = tuple(details[key] for key in ("operation", "component", "declarer"))
    assert refused.value.code == "no_image_for_operation"
    assert named == (OWN, COMPONENT, TOY_SYSTEM.key)
