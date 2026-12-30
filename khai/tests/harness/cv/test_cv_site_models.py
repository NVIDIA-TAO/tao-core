# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The models that the images of a site bring along (``khai.harness.cv.site_models``): how KHAI asks an image,
what it reads in the answer, and what it says while a model cannot be used."""

import json
import logging
import threading
import time
from contextlib import contextmanager

import pytest
from cv_plan_support import MODEL
from cv_request_support import image_answer, renamed
from workflow_support import RTX, Site, ends, fails, runs, until, worker

from khai.core.cv.config import ConfigSpec
from khai.core.cv.container import MANIFESTS, VERSIONS
from khai.core.errors import KhaiError
from khai.core.workflow.files import parse_lock
from khai.core.workflow.names import Cause
from khai.harness.cv.registries.models import catalog_specs
from khai.harness.cv.site_models import PLAN_ID, ImageQuestions, SiteModels, read_answer
from khai.op import plugins
from khai.op.container import describe
from khai.op.plugins import StackPlugin

# KHAI asks on threads of its own, where pytest does not see an error by itself
pytestmark = pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")

OURS, THEIRS = "our-retrieval", "their-retrieval"
IMAGE, NEWER = (f"registry.example.com/my-pytorch@sha256:{letter * 64}" for letter in "ab")
KHAI = {spec.id: spec for spec in catalog_specs()}


class Gateway:
    """The part of a gateway that asks images: an engine on the programs of a test, and the site's models."""

    def __init__(self, folder, *, models=None, images=None, pauses=(), workers=(worker("w1", RTX),), **plays):
        self.site = Site(folder, **plays)
        self.site.fleet.connected = list(workers)
        self.wanted, self.images, self.pauses = models or {OURS: "ours"}, images or {"ours": IMAGE}, pauses
        self.changes = []
        self._open()

    def _open(self):
        self.models = SiteModels(self.wanted, self.images, self.site.store)
        self.questions = ImageQuestions(
            self.models,
            self.site.engine,
            self.site.folder / "images",
            changed=lambda: self.changes.append(self.models.known()),
            pauses=self.pauses,
        )

    @property
    def asked(self):
        """How often an image was asked."""
        return len(self.site.programs.started)

    @property
    def ids(self):
        """The models that a plan can use."""
        return {spec.id for spec in self.models.known().specs}

    def why(self, model=OURS):
        """Why a model cannot be used yet."""
        return self.models.waiting()[model]

    def stop(self):
        """What the gateway does when it stops."""
        self.site.engine.close()
        self.questions.stop(10)

    def restart(self, *, models=None, images=None):
        """Start the gateway again, perhaps with a site file that has changed."""
        self.stop()
        self.site.restart()
        self.wanted, self.images = models or self.wanted, images or self.images
        self._open()

    @contextmanager
    def asking(self):
        """While this lasts, KHAI asks the images."""
        self.questions.start()
        yield
        self.stop()

    def ask(self):
        """Ask every image, and wait until nothing more happens."""
        with self.asking():
            until(lambda: not self.questions.asking(), "every image has answered or is not asked again")


@pytest.fixture
def gateway(tmp_path):
    """Makes the one gateway of a test, and stops it in the end."""
    opened = []

    def make(**options):
        opened.append(Gateway(tmp_path, **options))
        return opened[-1]

    yield make
    for one in opened:
        one.stop()


def answers(*specs, **capabilities):
    """A program that says which models its image has."""
    return ends(answer=image_answer(*specs, **capabilities))


# ---- what an image says ------------------------------------------------------------------------------------
def test_an_answer_describes_every_model_of_the_image():
    ours, theirs = renamed(OURS, title="Ours"), renamed(THEIRS)
    answer = read_answer(image_answer(ours, theirs))
    assert (dict(answer.specs), answer.problem_of(OURS)) == ({OURS: ours, THEIRS: theirs}, None)
    assert [(one.manifest, one.sources) for one in answer.specs.values()] == [
        (one.manifest, one.sources) for one in (ours, theirs)
    ]


def test_what_a_real_image_says_about_a_model_that_its_stack_brings(tmp_path):
    """The other side of the contract: ``khai-op describe`` with a plug-in as another repository makes it."""
    (tmp_path / "segformer").mkdir()  # its programs, which nobody needs for this
    config = ConfigSpec(name="test", models="fixture_models")
    stack = StackPlugin("model", frozenset(), tmp_path, lambda tables: None, config=config)
    with plugins.installed(stack):
        said = json.loads(json.dumps(describe()))
    [found] = read_answer(said).specs.values()
    known = KHAI["segformer"]
    assert (found, found.manifest, found.sources) == (known, known.manifest, known.sources)


def test_an_image_that_does_not_have_the_model():
    answer = read_answer(image_answer(renamed(THEIRS), KHAI[MODEL]))
    assert answer.problem_of(OURS) == f"does not have it. It has: {MODEL}, {THEIRS}"
    assert read_answer(image_answer()).problem_of(OURS) == "does not have it. It has no models"


def test_an_image_that_was_built_before_it_could_tell():
    answer = image_answer(renamed(OURS))
    del answer["capabilities"][MANIFESTS]
    found = read_answer(answer)
    assert (found.specs, found.problem_of(OURS)) == (
        {},
        "was built with an older KHAI, and cannot tell what its models are like. Build it again",
    )


@pytest.mark.parametrize("versions", [{"khai.core": "9", "cv_contract": 2}, {}, "none"])
def test_an_image_for_another_version_of_the_contract(versions):
    found = read_answer(image_answer(renamed(OURS), **{VERSIONS: versions}))
    had = 2 if versions and versions != "none" else None
    assert (found.specs, found.problem_of(OURS)) == (
        {},
        f"follows version {had} of KHAI's CV contract, and this KHAI needs version 1. Build it again",
    )


@pytest.mark.parametrize("answer", ["Usage: my-program", None, [1], {"models": [OURS]}])
def test_an_image_that_says_something_else(answer):
    found = read_answer(answer)
    assert found.specs == {}
    assert found.problem_of(OURS).startswith("does not answer as an image of KHAI does: Invalid describe: ")


def _with_defaults(**defaults):
    return {"defaults": {**KHAI[MODEL].manifest["defaults"], **defaults}}


@pytest.mark.parametrize(
    ("lines", "problem"),
    [
        ({"operations": ["fly"]}, "Invalid description: operations.0: Input should be"),
        ({"colour": "green"}, "Invalid description: colour: Extra inputs are not permitted"),
        ({"id": THEIRS}, f"it is the description of {THEIRS}"),
        ({"tasks": ["pose.6d.v1"]}, "Unknown task profile: pose.6d.v1"),
        ({"data_format": "voc"}, "Pack data format voc differs from task format"),
        ({"config_schema": {"type": "thing"}}, "'thing' is not valid under any of the given schemas"),
        (_with_defaults(model=5), f"Invalid {OURS} configuration: model: 5 is not of type 'object'"),
    ],
)
def test_a_description_that_khai_cannot_use_spoils_no_other_model(lines, problem):
    answer = image_answer(renamed(OURS), renamed(THEIRS))
    answer["capabilities"][MANIFESTS][OURS] |= lines
    found = read_answer(answer)
    assert list(found.specs) == [THEIRS]
    assert found.problem_of(OURS).startswith(f"describes it in a way that KHAI cannot use: {problem}")


# ---- asking ------------------------------------------------------------------------------------------------
def test_an_image_is_asked_once_and_its_model_can_be_used(gateway):
    site = gateway(describe=answers(renamed(OURS), renamed(THEIRS)))
    assert site.ids == set(KHAI)
    assert site.why() == "KHAI has not asked its image ours yet what it is like"
    with pytest.raises(KhaiError, match="cannot be used yet"):
        site.models.get(OURS)
    site.ask()
    assert (site.ids, site.models.waiting()) == ({*KHAI, OURS}, {})
    assert (site.models.get(OURS), site.models.get(OURS).image) == (renamed(OURS), "ours")
    assert [spec.id for spec in site.changes[0].specs] == [*KHAI, OURS] and len(site.changes) == 1

    site.restart()  # the answer is saved
    assert (site.ids, site.models.waiting(), site.models.questions()) == ({*KHAI, OURS}, {}, [])
    site.ask()
    assert (site.asked, len(site.changes)) == (1, 1)


def test_an_answer_that_somebody_else_got(gateway):
    """``khai workflow check`` has it from a file. The database is not asked and does not get it."""
    one = gateway()
    one.models.tell("ours", read_answer(image_answer(renamed(OURS))))
    assert OURS in one.ids and one.models.waiting() == {} and one.models.questions() == []
    assert one.models.get(OURS).image == "ours"
    one.models.read()  # as when another image has answered
    assert OURS in one.ids
    assert one.site.store.runs(PLAN_ID) == []


def test_the_question_is_a_program_that_needs_no_gpu(gateway):
    site = gateway(describe=answers(renamed(OURS)))
    [question] = site.models.questions()
    [step] = parse_lock(question.lock).steps
    assert (step.task["image"], step.gpus, step.requirements) == (IMAGE, 0, {"gpu": 0})
    assert step.task["command"][2] == 'khai-op describe > "$1"'
    site.ask()
    [run] = site.site.store.runs(PLAN_ID)
    assert (run.run_id, run.folder) == (question.run_id, site.site.folder / "images" / question.run_id)
    assert (run.folder / "steps/describe/result.json").is_file()


def test_a_new_image_is_asked_as_well(gateway):
    site = gateway(describe=answers(renamed(OURS, title="Before")))
    site.ask()
    site.site.programs.plays["describe"] = answers(renamed(OURS, title="Now"))
    site.restart(images={"ours": NEWER})
    assert site.ids == set(KHAI) and "has not asked" in site.why()
    before = site.models.get(OURS)
    assert (before.title, before.image) == ("Before", "ours")  # the plans of before go on, with the new image
    site.ask()
    assert (site.models.get(OURS).title, site.models.known().specs[-1].title) == ("Now", "Now")
    site.restart(images={"ours": IMAGE})  # the first one again: its answer is still there
    assert (site.models.get(OURS).title, site.models.questions(), site.asked) == ("Before", [], 2)


def test_the_name_of_an_image_makes_no_other_question(gateway):
    names = {"ours": IMAGE, "the_same": IMAGE}
    site = gateway(
        images=names,
        models={OURS: "ours", THEIRS: "the_same"},
        describe=answers(renamed(OURS), renamed(THEIRS)),
    )
    assert len(site.models.questions()) == 1
    site.ask()
    assert (site.asked, site.models.waiting()) == (1, {})
    assert [site.models.get(name).image for name in (OURS, THEIRS)] == ["ours", "the_same"]


def test_a_site_can_have_its_own_version_of_a_model_of_khai(gateway):
    site = gateway(models={MODEL: "ours"}, describe=answers(renamed(MODEL, title="Ours")))
    assert site.ids == KHAI.keys() - {MODEL}  # a plan does not get another one than the site names
    assert (site.models.get(MODEL), site.models.get(MODEL).image) == (KHAI[MODEL], "ours")
    site.ask()
    assert (site.ids, site.models.get(MODEL).title) == (set(KHAI), "Ours")


def test_a_model_that_the_site_does_not_name_any_more(gateway):
    site = gateway(models={OURS: "ours", THEIRS: "ours"}, describe=answers(renamed(OURS), renamed(THEIRS)))
    site.ask()
    site.restart(models={THEIRS: "ours"})
    assert (site.ids, site.models.waiting()) == ({*KHAI, THEIRS}, {})
    gone = site.models.get(OURS)
    assert (gone, gone.image) == (renamed(OURS), None)  # the plans of before can be read, but not go on


def test_a_new_image_that_has_lost_the_model(gateway):
    site = gateway(describe=answers(renamed(OURS)))
    site.ask()
    site.site.programs.plays["describe"] = answers(renamed(THEIRS))
    site.restart(images={"ours": NEWER})
    site.ask()
    assert site.why() == f"its image ours does not have it. It has: {THEIRS}"
    assert (site.models.get(OURS), site.models.get(OURS).image) == (renamed(OURS), None)


def test_only_the_models_that_the_site_names_can_be_used(gateway):
    site = gateway(describe=answers(renamed(OURS), renamed(THEIRS)))
    site.ask()
    assert THEIRS not in site.ids


def test_several_images_are_asked_side_by_side(gateway):
    site = gateway(
        images={"ours": IMAGE, "theirs": NEWER}, models={OURS: "ours", THEIRS: "theirs"}, describe=runs
    )
    with site.asking():
        until(lambda: len(site.site.programs.running()) == 2, "both images are asked")
        for program in site.site.programs.started:
            program.succeed(answer=image_answer(renamed(OURS), renamed(THEIRS)))
        until(lambda: not site.models.waiting(), "both images have answered")
    assert [run.number for run in site.site.store.runs(PLAN_ID)] == [1, 2]


def test_a_site_without_models_of_its_own_asks_nothing(gateway):
    site = gateway(describe=answers())
    site.wanted = {}
    site.restart()
    site.ask()
    assert (site.asked, site.ids) == (0, set(KHAI))


# ---- why a model cannot be used yet ------------------------------------------------------------------------
def test_the_reason_says_what_the_question_waits_for(gateway):
    site = gateway(workers=(), describe=runs)
    asks = "KHAI asks its image ours what it is like"
    with site.asking():
        until(lambda: site.why() == f"{asks}, and that waits for a worker (none is connected)", "it waits")
        site.site.fleet.connected.append(worker("w1"))  # one without a GPU will do
        site.site.programs.program("describe")
        assert site.why() == asks
        site.site.programs.program("describe").succeed(answer=image_answer(renamed(THEIRS)))
        until(lambda: site.why() != asks, "it has answered")
    assert site.why() == f"its image ours does not have it. It has: {THEIRS}"
    assert OURS not in site.ids


def test_a_problem_outside_the_image_is_tried_again(gateway):
    """The admin logs the worker in, for example. Nobody has to tell KHAI."""
    pull = fails(Cause.IMAGE_PULL_FAILED, "Worker w1 cannot pull it", times=4, then=answers(renamed(OURS)))
    site = gateway(describe=pull, pauses=(0.01, 0.01))
    site.ask()
    assert (site.models.waiting(), site.asked) == ({}, 5)  # three tries at first, and then one each time


def test_the_reason_says_when_khai_asks_again(gateway):
    site = gateway(describe=fails(Cause.WORKER_NOT_READY, "The disk of w1 is full"), pauses=(3600,))
    failed = "KHAI could not ask its image ours what it is like: The disk of w1 is full. It asks again "
    before = time.time()
    with site.asking():
        until(lambda: "asks again at" in site.why(), "KHAI waits")
        words = site.why()
    assert words.startswith(f"{failed}at 20")
    at = time.strptime(words[len(failed) :], "at %Y-%m-%dT%H:%M:%SZ")
    assert before + 3590 < time.mktime(at) - time.timezone < before + 3700
    site.restart()
    assert site.why() == f"{failed}when the gateway starts"


def test_khai_does_not_ask_again_and_again_without_an_end(gateway):
    site = gateway(describe=fails(Cause.WORKER_LOST, "w1 is gone"), pauses=(0.01,) * 4)
    site.ask()
    assert site.asked == 7  # three tries at first, and then one after each pause
    assert site.why().endswith("w1 is gone. It asks again when the gateway starts")


def test_a_program_that_fails_is_not_asked_again_before_the_gateway_starts(gateway):
    """The same image fails the same way again. A start is the admin's way to have it asked once more."""
    site = gateway(
        describe=fails(message="exit code 127", times=1, then=answers(renamed(OURS))), pauses=(0.01,)
    )
    site.ask()
    assert site.asked == 1
    assert site.why().endswith("exit code 127. It asks again when the gateway starts")
    site.restart()
    site.ask()
    assert (site.asked, site.models.waiting()) == (2, {})


def test_a_program_that_fails_after_other_problems(gateway):
    lost_first = fails(Cause.WORKER_LOST, times=3, then=fails(message="exit code 127"))
    site = gateway(describe=lost_first, pauses=(0.01, 0.01))
    site.ask()
    assert site.asked == 4
    assert site.why().endswith("exit code 127. It asks again when the gateway starts")


def test_an_error_in_khai_itself_is_logged_and_tried_again(gateway, monkeypatch, caplog):
    site = gateway(describe=answers(renamed(OURS)), pauses=(0.01,))
    real, calls = site.site.engine.advance, []

    def advance(run_id):
        calls.append(run_id)
        if len(calls) == 1:
            raise OSError("no space left")
        return real(run_id)

    monkeypatch.setattr(site.site.engine, "advance", advance)
    site.ask()
    assert (site.models.waiting(), len(calls)) == ({}, 2)
    assert "The image ours could not be asked" in caplog.text and "no space left" in caplog.text


# ---- the gateway stops -------------------------------------------------------------------------------------
def test_a_gateway_that_stops_leaves_the_question_and_the_next_one_goes_on(gateway):
    site = gateway(describe=runs)
    with site.asking():
        program = site.site.programs.program("describe")
    assert not site.questions.asking()
    site.restart()
    with site.asking():
        until(lambda: site.why() == "KHAI asks its image ours what it is like", "the question goes on")
        program.succeed(answer=image_answer(renamed(OURS)))
        until(lambda: not site.models.waiting(), "it has answered")
    assert site.asked == 1


def test_a_gateway_that_stops_does_not_wait_for_a_pause(gateway):
    site = gateway(describe=fails(Cause.WORKER_LOST), pauses=(3600,))
    with site.asking():
        until(lambda: "asks again at" in site.why(), "KHAI waits")
        since = time.monotonic()
    assert not site.questions.asking() and time.monotonic() - since < 5


def test_an_error_after_the_gateway_has_stopped_is_no_mistake_of_khai(gateway, monkeypatch, caplog):
    """The gateway waits only for a while, and then closes the database."""
    caplog.set_level(logging.INFO)
    site, closed = gateway(describe=runs, pauses=(3600,)), threading.Event()

    def advance(run_id):
        assert closed.wait(10)
        raise RuntimeError("the database is closed")

    monkeypatch.setattr(site.site.engine, "advance", advance)
    site.questions.start()
    site.questions.stop(0)
    closed.set()
    until(lambda: not site.questions.asking(), "nobody asks any more")
    assert "The gateway stopped while it asked the image ours: the database is closed" in caplog.text
    assert not [one for one in caplog.records if one.levelno >= logging.ERROR]
