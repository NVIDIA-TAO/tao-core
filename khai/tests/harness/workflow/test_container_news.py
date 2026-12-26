# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A running container step says how it goes, and its program can end by itself when the step has to stop."""

import json
from dataclasses import replace

import pytest
from container_support import Bench, Machine, benches, both_ways, program
from workflow_support import RTX, lock, until

from khai.core.errors import ProviderError
from khai.core.workflow.names import RunState, StepState
from khai.harness.workflow import containers
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.exchange import Exchange

# Says how far it is in its step's own folder, and then does what the files in the folder ``desk`` tell it.
TALKS = """
import time
out, desk, line = sys.argv[1:]
own = os.path.dirname(out)
told = lambda name: os.path.exists(desk + "/" + name)
print("the first line", flush=True)
open(own + "/progress.jsonl", "a").write(line + "\\n")
open(desk + "/runs", "w").close()
printed = False
while not told("may-end"):
    if told("print") and not printed:
        printed = print("the next line", flush=True) is None
    if os.path.exists(own + "/cancel") and not told("deaf"):
        print("asked to end", flush=True)
        while told("busy"):
            time.sleep(0.01)
        sys.exit(10)
    time.sleep(0.01)
json.dump("done", open(out + "/report.json", "w"))
"""
LINE = {"t": "2026-10-26T10:00:00.000Z", "phase": "train", "step": 3, "of": 9, "epoch": None}
LINE |= {"metrics": {"loss": 0.5}, "message": None}
SHOWN = {name: value for name, value in LINE.items() if value is not None}


class Talks(CommandTask):
    """A program that knows both files in its step's own folder."""

    def program(self, call, files, worker):
        made = super().program(call, files, worker)
        return replace(
            made, progress=str(files.folder / "progress.jsonl"), cancel=str(files.folder / "cancel")
        )


class TalkingBench(Bench):
    def tasks(self):
        return {
            "command": Talks(Exchange(self.objects), SkillFolders(self.skills), lambda plan_id: self.services)
        }


@pytest.fixture
def bench(tmp_path):
    with benches(tmp_path, TalkingBench) as make:
        yield make


class Desk:
    """A step whose program does what the test tells it."""

    def __init__(self, site, name="train", line=LINE):
        self.site, self.name = site, name
        self.folder = site.folder / f"desk-{name}"
        self.folder.mkdir()
        self.line = line if isinstance(line, str) else json.dumps(line)

    def step(self, **options):
        return program(self.name, TALKS, "${step.outputs}", str(self.folder), self.line, **options)

    def tell(self, *names):
        for name in names:
            (self.folder / name).touch()

    def runs(self):
        until((self.folder / "runs").exists, f"{self.name} runs")

    def view(self):
        """What the user sees of the step."""
        return next(one for one in self.site.engine.status("run-1")["steps"] if one["step"] == self.name)

    def log(self):
        file = self.site.step_folder(self.name) / "log.txt"
        return file.read_text() if file.is_file() else ""


def exit_codes(site):
    """How the programs of the worker have ended."""
    return [one["process"].wait(20) for one in site.docker().programs.values()]


# ---- how it goes -------------------------------------------------------------------------------------------
@both_ways
def test_a_running_step_shows_how_far_it_is_and_its_log(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage, site={"news_seconds": 0.05})
    train = Desk(site)
    site.create(lock(train.step(gpu=1), deliver={"report": "${steps.train.outputs.report}"}))
    with site.background() as ended:
        until(lambda: "progress" in train.view(), "the step says how far it is")
        assert train.view()["progress"] == SHOWN
        until(lambda: train.log() == "the first line\n", "the log is here")
        train.tell("print")
        until(lambda: train.log().endswith("the next line\n"), "the log goes on")
        assert train.view()["state"] == "running"
        train.tell("may-end")
    assert ended[0].delivered == {"report": "done"}, site.error("train")
    assert "progress" not in train.view()  # it is over
    assert train.log() == "the first line\nthe next line\n"


def test_only_what_is_in_the_right_form_is_shown_and_no_secret(bench):
    site = bench(site={"news_seconds": 0.02})
    lines = {
        "no-json": "epoch 3 of 9",
        "a-list": "[1, 2]",
        "other": '{"loss": 0.5}',
        "no-number": '{"phase": "train", "metrics": {"loss": NaN, "map": 0.5}}',
        "secret": '{"phase": "load", "message": "get https://host/file?key=1 with api_key=sk-secretsecret1"}',
    }
    desks = {name: Desk(site, name, line) for name, line in lines.items()}
    site.create(lock(*(desk.step(settings={"line": name}) for name, desk in desks.items())))
    with site.background():
        for name, desk in desks.items():
            until(desk.log, f"the news of {name}")
        seen = {name: desk.view().get("progress") for name, desk in desks.items()}
        for desk in desks.values():
            desk.tell("may-end")
    assert seen == {
        "no-json": None,
        "a-list": None,
        "other": None,
        "no-number": {"phase": "train", "metrics": {"loss": None, "map": 0.5}},
        "secret": {"phase": "load", "message": "get https://host/file?[redacted] with api_key=[redacted]"},
    }


@pytest.mark.parametrize("code, has_log", [("job_file_unavailable", True), ("worker_reply_timeout", False)])
def test_news_that_cannot_be_read_cost_nothing(bench, monkeypatch, code, has_log):
    asked = []

    def refuse(container):
        asked.append(container.name)
        raise ProviderError(code, "No news")

    monkeypatch.setattr(containers.Container, "progress", refuse)
    site = bench(site={"news_seconds": 0.02})
    train = Desk(site)
    site.create(lock(train.step()))
    with site.background() as ended:
        until(lambda: len(asked) > 2, "the news were asked for more than once")
        assert bool(train.log()) is has_log
        assert "progress" not in train.view()
        train.tell("may-end")
    assert ended[0].state is RunState.ENDED and train.log() == "the first line\n"


# ---- a stop ------------------------------------------------------------------------------------------------
@both_ways
def test_a_program_that_has_to_stop_ends_by_itself(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    train = Desk(site)
    site.create(lock(train.step(gpu=1)))
    with site.background() as ended:
        train.runs()
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED and site.states() == {"train": "cancelled"}
    assert exit_codes(site) == [10] and train.log() == "the first line\nasked to end\n"
    assert site.docker().open_containers() == []
    (record,) = site.store.tries("run-1")
    assert record.gpu_seconds > 0 and record.error is None


def test_a_program_that_does_not_end_in_time_is_stopped(bench):
    site = bench(site={"ending_seconds": 0.2})
    train = Desk(site)
    train.tell("deaf")
    site.create(lock(train.step(gpu=1)))
    with site.background() as ended:
        train.runs()
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED and site.states() == {"train": "cancelled"}
    assert exit_codes(site) == [-9] and train.log() == "the first line\n"
    assert site.docker().open_containers() == []


def test_a_program_that_ends_well_although_it_was_asked_to_stop_has_succeeded(bench):
    site = bench()
    train = Desk(site)
    train.tell("deaf")
    site.create(lock(train.step(gpu=1)))
    with site.background():
        train.runs()
        site.engine.stop("run-1")
        until(lambda: list(site.jobs.glob("*/cancel")), "the program is asked to end")
        train.tell("may-end")
    assert site.states() == {"train": "succeeded"} and site.outputs("train") == {"report": "done"}
    assert exit_codes(site) == [0]


def test_a_gateway_that_starts_again_during_a_stop_knows_that_it_was_one(bench):
    site = bench()
    train = Desk(site)
    train.tell("busy")
    site.create(lock(train.step(gpu=1)))
    with site.background():
        train.runs()
        site.engine.stop("run-1")
        until(lambda: list(site.jobs.glob("*/cancel")), "the program is asked to end")
        site.restart()
    (train.folder / "busy").unlink()
    assert exit_codes(site) == [10]
    run = site.engine.advance("run-1")
    assert run.state is RunState.CANCELLED and site.states() == {"train": "cancelled"}
    assert site.store.tries("run-1")[0].state is StepState.CANCELLED
    assert site.docker().open_containers() == []
