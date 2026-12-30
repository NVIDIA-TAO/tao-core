# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The images of a workflow file are pulled before its first step starts, and stay the same for the run."""

import sqlite3
import threading

import pytest
from workflow_support import A100, RTX, Site, lock, loop, runs, step, until, worker

from khai.core.contracts.images import ImageState, PullState, is_pinned
from khai.core.errors import ProviderError
from khai.core.workflow.names import RunState
from khai.harness.workflow.schema import SCHEMA_VERSION
from khai.harness.workflow.store import WorkflowStore

TRAIN, SCORE = "example.com/train:v1.0", "example.com/score:v1.0"


def pinned(image: str, build: int = 1) -> str:
    """The digest of a build of an image."""
    return f"{image.partition('@')[0].rpartition(':')[0]}@sha256:{build:064x}"


class Registry:
    """Stands in for the workers' pulls. ``slow``: images that are pulled until the test says ``ready``.
    ``wrong``: why a worker cannot get an image, by worker or for all (``None``). ``builds``: which build the
    tag of an image stands for."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []
        self.slow: set[str] = set()
        self.wrong: dict[tuple[str | None, str], str] = {}
        self.builds: dict[str, int] = {}
        self.away: dict[str, int] = {}  # how often a worker does not answer
        self.lock = threading.Lock()

    def pull(self, worker_id: str, image: str) -> ImageState:
        with self.lock:
            self.asked.append((worker_id, image))
            if self.away.get(worker_id, 0) > 0:
                self.away[worker_id] -= 1
                raise ProviderError("worker_unavailable", "The worker does not answer")
            error = self.wrong.get((worker_id, image)) or self.wrong.get((None, image))
            if error:
                return ImageState(image=image, state=PullState.FAILED, error=error)
            if image in self.slow:
                return ImageState(image=image, state=PullState.PULLING)
            found = image if is_pinned(image) else pinned(image, self.builds.get(image, 1))
            return ImageState(image=image, state=PullState.READY, pinned=found)


def image_step(name: str, image: str, **more):
    return step(name, task={"image": image, "command": ["true"]}, **more)


@pytest.fixture
def registry() -> Registry:
    return Registry()


@pytest.fixture
def site(tmp_path, registry) -> Site:
    return Site(tmp_path, worker("w1", RTX), worker("w2", A100), images=registry)


def used(site: Site) -> dict[str, str]:
    """The image that each program ran in, by its step."""
    return {site.programs.named(one.key): one.image for one in site.programs.started}


def test_nothing_starts_before_every_image_is_there(site, registry):
    registry.slow = {TRAIN, SCORE}
    document = lock(image_step("train", TRAIN), image_step("score", SCORE, needs=["train"]))
    site.create(document)
    with site.background():
        said = until(lambda: site.store.tries("run-1"), "a step waits")[0].waiting_for
        assert said == f"the image {TRAIN}, which KHAI pulls on the workers w1 and w2"
        registry.slow = {SCORE}
        until(lambda: site.events("image_ready"), "the first image is there")
        until(lambda: SCORE in site.store.tries("run-1")[0].waiting_for, "it waits for the second image")
        assert not site.programs.started  # nor does the step whose image is there
        registry.slow = set()
    assert used(site) == {"train": pinned(TRAIN), "score": pinned(SCORE)}
    assert site.store.run("run-1").images == {TRAIN: pinned(TRAIN), SCORE: pinned(SCORE)}
    assert site.store.run("run-1").state is RunState.ENDED


def test_only_workers_that_can_take_the_step_pull_its_image(site, registry):
    needs = {"gpu_type": "A100"}
    site.run(lock(image_step("train", TRAIN, gpu=1, requirements=needs), image_step("score", SCORE)))
    assert {name for name, image in registry.asked if image == TRAIN} == {"w2"}
    assert {name for name, image in registry.asked if image == SCORE} == {"w1", "w2"}


def test_a_step_that_runs_in_khai_needs_no_image(site, registry):
    site.rules["count"] = lambda call: {"out": 1}
    site.run(lock(step("count", type="code", task={"function": "count"})))
    assert registry.asked == []


def test_one_worker_with_the_image_is_enough(site, registry):
    registry.wrong = {("w1", TRAIN): "image_pull_failed: no such host"}
    assert site.run(lock(image_step("train", TRAIN))).state is RunState.ENDED
    [failed] = site.events("image_failed")
    assert (failed["worker"], failed["name"], failed["message"]) == (
        "w1",
        TRAIN,
        "image_pull_failed: no such host",
    )


def test_an_image_that_nobody_can_pull_ends_the_start_and_the_run_can_go_on(site, registry):
    registry.wrong = {(None, SCORE): "image_pull_failed: manifest unknown"}
    document = lock(image_step("train", TRAIN), image_step("score", SCORE, needs=["train"]))
    run = site.run(document)
    assert run.state is RunState.ATTENTION
    assert not site.programs.started  # no GPU time is lost on the first step
    [failure] = run.detail["failures"]
    assert failure["cause"] == "image_pull_failed"
    assert failure["message"] == (
        f"KHAI could not pull the image {SCORE}, in which score runs. The worker w1: image_pull_failed:"
        " manifest unknown. The worker w2: image_pull_failed: manifest unknown"
    )
    registry.wrong = {}
    site.engine.retry("run-1", repair=False)
    assert site.engine.advance("run-1").state is RunState.ENDED
    assert used(site) == {"train": pinned(TRAIN), "score": pinned(SCORE)}


def test_the_tag_can_move_but_the_run_stays_with_its_image(site, registry):
    site.programs.plays["rounds.train#1"] = runs
    document = lock(loop("rounds", [image_step("train", TRAIN, reuse="never")], max_rounds=2))
    document["deliver"] = {"result": "${steps.train.outputs.out}"}
    site.create(document)
    with site.background():
        site.programs.program("rounds.train#1")
        registry.builds[TRAIN] = 2  # somebody pushes a new build
        site.engine.close()
    site.restart()
    with site.background():
        site.programs.program("rounds.train#1").succeed(out="model")
    assert used(site) == {"rounds.train#1": pinned(TRAIN), "rounds.train#2": pinned(TRAIN)}
    # Another run takes the image as it is then
    site.run(lock(image_step("train", TRAIN), plan="plan-2"), run_id="run-2", plan_id="plan-2")
    assert site.store.run("run-2").images == {TRAIN: pinned(TRAIN, 2)}


def test_a_worker_that_does_not_answer_is_asked_again(site, registry):
    site.fleet.connected = site.fleet.connected[:1]
    registry.away = {"w1": 3}
    assert site.run(lock(image_step("train", TRAIN))).state is RunState.ENDED
    assert len(registry.asked) == 4


def test_a_step_without_a_worker_says_so_and_does_not_hold_up_the_others(site, registry):
    needs = {"gpu_type": "H200"}
    far = image_step("far", SCORE, gpu=1, requirements=needs)
    site.create(lock(image_step("train", TRAIN), far))
    with site.background():
        until(lambda: site.states().get("train") == "succeeded", "the other step ends")
        waiting = {one.key.step: one.waiting_for for one in site.store.tries("run-1")}
        assert waiting["far"] == "a worker with a H200 GPU (none of the connected workers has that)"
        site.fleet.connected.append(worker("w3", "NVIDIA H200"))
    assert ("w3", SCORE) in registry.asked
    assert used(site)["far"] == pinned(SCORE)


def test_an_image_named_by_its_digest_is_pulled_first_and_stays_as_it_is(site, registry):
    image = pinned(TRAIN, 7)
    site.run(lock(image_step("train", image)))
    assert ("w1", image) in registry.asked
    assert used(site) == {"train": image}


def test_the_test_set_part_pulls_its_own_images(site, registry):
    document = lock(image_step("train", TRAIN), final=[image_step("test", SCORE)])
    site.run(document)
    assert SCORE not in {image for _, image in registry.asked}
    assert site.engine.score("run-1").state is RunState.ENDED
    assert used(site)["test"] == pinned(SCORE)


def test_a_failed_pull_takes_away_only_its_own_final_step(site, registry):
    registry.wrong = {(None, SCORE): "denied"}
    final = [image_step("test", SCORE), image_step("other", TRAIN)]
    site.run(lock(image_step("train", TRAIN), final=final))
    site.engine.score("run-1")
    assert site.states() == {"train": "succeeded", "test": "failed", "other": "succeeded"}


def test_a_stop_does_not_wait_for_the_pull(site, registry):
    registry.slow = {TRAIN}
    site.create(lock(image_step("train", TRAIN)))
    with site.background() as ended:
        until(lambda: site.store.tries("run-1"), "a step waits")
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED


def test_a_database_from_before_gets_the_column(tmp_path):
    store = WorkflowStore(tmp_path / "engine.sqlite")
    store.close()
    with sqlite3.connect(tmp_path / "engine.sqlite") as db:
        db.execute("ALTER TABLE runs DROP COLUMN images")
        db.execute("PRAGMA user_version = 2")
    store = WorkflowStore(tmp_path / "engine.sqlite")
    with store.reading() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert "images" in [row["name"] for row in db.execute("PRAGMA table_info(runs)")]
    store.close()
