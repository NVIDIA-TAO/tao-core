# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole CV plans with a model that KHAI does not know itself: the site file names it and its image, and the
image describes it. Nothing in KHAI is changed for it."""

import pytest
from container_support import all_ways
from cv_gateway_support import Folder, outputs, train
from cv_plan_support import IMAGES, MODEL
from cv_request_support import image_answer, renamed
from plan_support import ANNA
from workflow_support import RunningClock, until

from khai.core.errors import KhaiError

OURS, NAME = "our-retrieval", "ours"
IMAGE, NEWER = (f"registry.example/large@sha256:{letter * 64}" for letter in "bc")
ASK = {"model": {"id": OURS}}
NOT_ASKED = f"KHAI has not asked its image {NAME} yet what it is like"
SCHEDULER = "train.optim.scheduler"
# The other settings that a search tries when nobody says which ones
OTHERS = ("vision_lr", "text_lr", "weight_decay", "warmup_steps")


@pytest.fixture
def own(cv_gateway):
    """Makes a gateway whose site has the model ``OURS`` in an image of its own."""

    def make(**options):
        gateway = cv_gateway(**{"own_images": {NAME: IMAGE}, "own_models": {OURS: NAME}, **options})
        docker = gateway.site.docker()
        docker.images |= {IMAGE, NEWER}
        docker.answers[IMAGE] = image_answer(renamed(OURS))
        return gateway

    return make


def catalog(gateway):
    """What an agent sees of the site's models."""
    return gateway.plans.requests().catalog()


def images_of(gateway, plan_id):
    """The image of every step of the plan's newest gear that has run in a container, by the step."""
    run = gateway.engine_store.runs(plan_id)[-1]
    lock = gateway.engine_store.lock_document(run.run_id)
    locked = [one for step in lock["steps"] for one in (step["loop"]["steps"] if "loop" in step else [step])]
    return {
        step["id"]: step["task"]["image"]
        for step in [*locked, *lock["final"]]
        if "image" in step["task"] and step["id"] in {one.key.step for one in tries(gateway, plan_id)}
    }


def tries(gateway, plan_id):
    """Every try of the plan's newest gear."""
    return gateway.engine_store.tries(gateway.engine_store.runs(plan_id)[-1].run_id)


def new_image(gateway, image=NEWER, *models):
    """The admin writes another image for the model into the site file, and starts the gateway again. The
    image has these ``models``."""
    if models:
        gateway.site.docker().answers[image] = image_answer(*models)
    gateway.site.own_images = {NAME: image}
    gateway.restart()


# ---- a new model -------------------------------------------------------------------------------------------
@all_ways
def test_a_model_that_only_its_image_knows_goes_through_a_whole_plan(own, storage):
    gateway = own(storage=storage)
    gateway.ask_images()
    [row] = [row for row in catalog(gateway)["models"] if row["id"] == OURS]
    assert (row["image"], row["model"]) == (NAME, OURS)
    assert "not_ready" not in catalog(gateway)

    plan_id = gateway.start(**ASK)
    found = gateway.finish(plan_id)
    assert (found["status"], found["delivery"]["stop"]) == ("candidate_found", "target_met")
    assert found["models"][0]["model"] == OURS
    folder = Folder(gateway, plan_id)
    assert f"{OURS}.model" in folder.files
    assert folder.read("model_card.json")["model"] == OURS

    ran_in = images_of(gateway, plan_id)
    assert {id for id, image in ran_in.items() if image == IMAGE} == {
        "baseline", "rounds.mine", "rounds.train", "rounds.evaluate", "best-on-benchmark",
        "start-on-benchmark",
    }  # fmt: skip
    assert set(ran_in.values()) == {IMAGE, *(IMAGES[name] for name in ("data_services", "pytorch"))}
    made_of = {profile.image for profile in gateway.site.docker().profiles.values()}
    assert made_of == set(ran_in.values())  # that is what the containers were made of


def test_a_search_knows_the_settings_of_such_a_model(own):
    """KHAI chooses the settings of each trial, and they have to fit the model."""
    gateway = own(model={"gain": 0.0001})
    gateway.ask_images()
    search = {"trials": 4, "space": {"params": dict.fromkeys(f"train.optim.{name}" for name in OTHERS)}}
    plan_id = gateway.start(**ASK, **train(evaluate_after_train=True), gears={"hpo": search})
    gateway.finish(plan_id)
    trials = gateway.finish(plan_id, "hpo")["delivery"]["trials"]
    assert {one["settings"].get(SCHEDULER) for one in trials} == {None, "linear", "constant"}


def test_a_model_is_refused_until_its_image_has_answered(own):
    gateway = own()
    assert catalog(gateway)["not_ready"] == {OURS: NOT_ASKED}
    assert OURS not in [row["id"] for row in catalog(gateway)["models"]]
    error = gateway.refused(**ASK)
    assert (error.code, error.info.retryable) == ("model_not_ready", True)
    assert error.message == f"The model {OURS} cannot be used yet: {NOT_ASKED}"
    gateway.ask_images()
    assert gateway.approve(**ASK)


def test_a_proposal_waits_for_the_new_image_of_its_model(own):
    """The user has seen it, but not said yes yet, when the admin changes the image."""
    gateway = own()
    gateway.ask_images()
    gateway.service.propose(ANNA, gateway.key(), gateway.task(**ASK))
    new_image(gateway, NEWER, renamed(OURS))
    with pytest.raises(KhaiError, match=NOT_ASKED) as error:
        gateway.service.approve(ANNA, gateway.key())
    assert error.value.code == "model_not_ready"
    gateway.ask_images()
    assert gateway.service.approve(ANNA, gateway.key())["plan_id"]


def test_a_model_whose_image_cannot_say_what_it_is_like(own):
    gateway = own()
    gateway.site.docker().answers.clear()
    gateway.ask_images()
    [(name, reason)] = catalog(gateway)["not_ready"].items()
    assert (
        name == OURS and "KHAI could not ask its image ours what it is like: The program ended with" in reason
    )
    assert "No such file or directory" in reason  # what the program has printed
    assert reason.endswith("It asks again when the gateway starts")


def test_the_driver_of_the_plans_asks_the_images(own):
    """As the gateway does: nobody has to call anything."""
    gateway = own()
    gateway.plans.driver.start()
    try:
        until(lambda: not gateway.plans.models.waiting(), "the image has answered")
    finally:
        gateway.plans.driver.stop(10)
    assert not gateway.plans.questions.asking()


def test_a_gateway_that_closes_asks_no_image_any_more(own):
    gateway = own()
    gateway.site.docker().images.clear()  # so KHAI waits for minutes before it tries again
    gateway.plans.questions.start()
    until(lambda: "asks again at" in catalog(gateway)["not_ready"][OURS], "KHAI waits")
    gateway.plans.close()
    assert not gateway.plans.questions.asking()


def test_a_site_without_models_of_its_own_runs_nothing_for_them(cv_gateway):
    gateway = cv_gateway()
    gateway.ask_images()
    assert gateway.site.docker().profiles == {}
    assert not (gateway.site.folder / "images").exists()


# ---- a plan that runs while the site changes ---------------------------------------------------------------
def test_a_plan_goes_on_in_the_new_image_of_its_model(own):
    """Nobody has to wait for the answer of the new image: the plan knows what the model was like."""
    gateway = own()
    gateway.ask_images()
    plan_id = gateway.start(**ASK)
    new_image(gateway, NEWER, renamed(OURS))
    assert catalog(gateway)["not_ready"] == {OURS: NOT_ASKED}
    assert gateway.view(plan_id)["models"][0]["model"] == OURS
    assert gateway.finish(plan_id)["status"] == "candidate_found"
    assert images_of(gateway, plan_id)["rounds.train"] == NEWER


def test_a_plan_gets_the_new_description_at_its_next_gear(own):
    """Its domain is kept between two calls, so it has to hear of the answer."""
    gateway = own()
    gateway.ask_images()
    plan_id = gateway.start(**ASK)
    new_image(gateway, NEWER, renamed(OURS, title="A better one"))
    domain = gateway.plans.domain(plan_id)
    assert domain.context.models.get(OURS).title != "A better one"
    gateway.ask_images()
    assert gateway.plans.domain(plan_id).context.models.get(OURS).title == "A better one"


def test_a_gear_that_runs_keeps_its_model_and_its_image(own):
    """Its workflow has been compiled. What the admin writes into the site file is for the next one."""
    gateway = own()
    gateway.ask_images()
    plan_id = gateway.start(**ASK)
    gateway.run(plan_id)
    gateway.site.own_models = {}
    gateway.restart()
    gateway.carry_on(plan_id)
    assert gateway.view(plan_id)["status"] == "candidate_found"
    assert images_of(gateway, plan_id)["rounds.train"] == IMAGE


def test_a_plan_whose_model_is_gone_can_be_read_but_not_go_on(own):
    gateway = own()
    gateway.ask_images()
    plan_id = gateway.start(**ASK)
    document = gateway.write(plan_id)
    gateway.site.own_models = {}
    gateway.restart()
    assert gateway.view(plan_id)["models"][0]["model"] == OURS
    with pytest.raises(KhaiError) as error:
        gateway.compile(plan_id, document=document)
    assert (error.value.code, error.value.info.retryable) == ("unknown_model", False)
    assert error.value.message.startswith(f"The site has no model {OURS}. It has: ")
    assert gateway.view(plan_id)["status"] == "awaiting_decision"  # nothing has run


def test_a_plan_waits_for_an_image_that_has_the_model_again(own):
    """The admin has put a wrong image into the site file. That is no reason to end a plan."""
    clock = RunningClock()
    gateway = own(own_models={OURS: NAME, "their-retrieval": NAME}, clock=clock)
    gateway.ask_images()
    plan_id = gateway.approve(**ASK)
    new_image(gateway, NEWER, renamed("their-retrieval"))
    gateway.ask_images()
    gateway.service.start(ANNA, plan_id, "executor-1")
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert view["status"] == "running"
    assert view["reason"].startswith(
        f"it waits for a problem outside KHAI: The model {OURS} cannot be used yet: its image {NAME} does not"
        " have it"
    )
    new_image(gateway, IMAGE)
    clock.ahead = 60
    gateway.carry_on(plan_id)
    assert gateway.finish(plan_id)["status"] == "candidate_found"


# ---- a model of KHAI in another image ----------------------------------------------------------------------
def test_a_site_can_run_a_model_of_khai_in_an_image_of_its_own(own):
    gateway = own(own_models={MODEL: NAME})
    gateway.site.docker().answers[IMAGE] = image_answer(renamed(MODEL))
    assert gateway.refused().code == "model_not_ready"  # and not the image of KHAI in its place
    gateway.ask_images()
    plan_id = gateway.start()
    assert gateway.finish(plan_id)["status"] == "candidate_found"
    assert images_of(gateway, plan_id)["rounds.train"] == IMAGE
    assert outputs(gateway, plan_id, "rounds.train", 1)["checkpoint"]
