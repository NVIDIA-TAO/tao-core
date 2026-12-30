# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which worker a step gets, which GPUs, and what a waiting step says it waits for."""

from dataclasses import replace

import pytest
from workflow_support import A100, RTX, Clock, Workers, lock, step, worker

from khai.core.contracts.worker_channels import NO_SANDBOXES, OutdatedWorker
from khai.core.workflow.files import parse_lock
from khai.core.workflow.names import StepState
from khai.harness.workflow.store import NewRun, StepKey, TryRecord, WorkflowStore
from khai.harness.workflow.workers import NoPlace, Placement, Placer, no_worker


class Desk:
    """A placer with its database, for one run of one plan."""

    def __init__(self, folder, *workers):
        self.fleet, self.clock = Workers(*workers), Clock()
        self.store = WorkflowStore(folder / "engine.sqlite")
        self.placer = Placer(self.store, self.fleet, clock=self.clock)
        document = lock(step("any"))
        self.store.create_run(NewRun("run-1", "plan-1", "data_gear", 1, folder / "run", "", document))

    def place(self, name="train", gpu=1, near=(), run="run-1", most=None, **wanted):
        """Place a step; the worker it gets then has one more step that runs."""
        one = parse_lock(lock(step(name, gpu=gpu, requirements=wanted))).steps[0]
        key = StepKey(run, name, 0, 1)
        place = self.placer.place(key, one, near, most)
        if isinstance(place, Placement):
            self.store.save_try(TryRecord(key, "main", StepState.RUNNING, place.worker_id, place.gpus))
        return place


def test_the_worker_with_the_least_work_is_taken_and_each_gpu_once(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX, RTX), worker("w2", RTX))
    assert desk.place("a") == Placement("w1", (0,))
    assert desk.place("b") == Placement("w2", (0,))
    assert desk.place("c") == Placement("w1", (1,))
    assert desk.place("d") == NoPlace("a free GPU")


def test_a_step_goes_where_its_files_are(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX), worker("w2", RTX))
    assert desk.place("a", near=["w2"]).worker_id == "w2"
    assert desk.place("b", near=["w2"]).worker_id == "w1"  # the GPU of w2 is in use


def test_a_step_without_a_gpu_books_none_and_fits_everywhere(tmp_path):
    desk = Desk(tmp_path, worker("w1"), worker("w2", RTX))
    assert desk.place("a", gpu=0) == Placement("w1", ())
    assert desk.place("b", gpu=0) == Placement("w2", ())  # the first one has a step already
    assert desk.store.booked() == {}


@pytest.mark.parametrize(
    ("wanted", "place"),
    [
        ({"gpu_type": "A100"}, Placement("w1", (1,))),
        ({"gpu_type": "RTX PRO 6000"}, Placement("w1", (0,))),
        ({"gpu_devices": [1]}, Placement("w1", (1,))),
        ({"worker": "w2"}, Placement("w2", (0,))),
        ({"gpu": 2, "gpu_type": "RTX PRO 6000"}, Placement("w2", (0, 1))),
        ({"gpu": 3}, NoPlace("a worker with 3 GPUs (none of the connected workers has that)")),
        ({"worker": "w9"}, NoPlace("the worker w9 (it is not connected)")),
        ({"gpu_type": "H200"}, NoPlace("a worker with a H200 GPU (none of the connected workers has that)")),
    ],
)
def test_the_plan_can_name_the_worker_the_type_and_the_gpus(tmp_path, wanted, place):
    desk = Desk(tmp_path, worker("w1", RTX, A100), worker("w2", RTX, RTX))
    assert desk.place(**{"gpu": 1, **wanted}) == place


def test_what_a_step_waits_for_when_the_right_gpus_are_in_use(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX, RTX))
    desk.place("a", gpu=2)
    assert desk.place("b", gpu=1, gpu_type="RTX PRO 6000") == NoPlace("a free RTX PRO 6000 GPU")
    assert desk.place("c", gpu=2, worker="w1") == NoPlace("2 free GPUs on the worker w1")
    assert desk.place("d", gpu=1, gpu_devices=[1]) == NoPlace("GPU 1 to be free")
    assert desk.place("e", gpu=1, gpu_devices=[0, 1]) == NoPlace("1 of the GPUs 0, 1 to be free")


def test_the_scripts_of_an_agent_need_a_worker_that_has_sandboxes(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX, RTX))
    wait = NoPlace(
        "a worker that can run the scripts of its agent"
        " (w1: it did not say whether it can run the scripts of agents)"
    )
    assert desk.place("a", sandbox="gpu") == wait
    desk.fleet.connected.append(replace(worker("w2", RTX), sandbox_error=None))
    assert desk.place("b", sandbox="gpu") == Placement("w2", (0,))
    assert desk.place("c", sandbox="gpu") == NoPlace("a free GPU")
    assert desk.place("d", sandbox="gpu", gpu=2) == wait  # only the worker without them has two
    assert desk.place("e", sandbox="gpu", gpu=3) == NoPlace(
        "a worker with 3 GPUs (none of the connected workers has that)"
    )
    assert desk.place("f", sandbox="gateway", gpu=0) == Placement("w1", ())  # these scripts stay here


def test_a_plan_has_no_more_gpus_at_a_time_than_the_user_allows(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX, RTX, RTX), worker("w2", RTX, RTX))
    desk.store.create_run(NewRun("run-2", "plan-2", "data", 1, tmp_path / "2", "", lock(step("any"))))
    assert desk.place("other", gpu=2, run="run-2").worker_id == "w1"  # what others use does not count
    assert desk.place("a", gpu=2, most=3) == Placement("w2", (0, 1))
    wait = NoPlace("another step of the plan to end (it may use 3 GPUs at the same time)")
    assert desk.place("b", gpu=2, most=3) == wait
    assert desk.place("c", gpu=1, most=3) == Placement("w1", (2,))
    assert desk.place("d", gpu=1, most=3) == wait
    assert desk.place("e", gpu=0, most=3).gpus == ()  # it needs none


def test_a_step_that_runs_alone_gets_what_its_card_says(tmp_path):
    """It would wait for ever otherwise."""
    assert Desk(tmp_path, worker("w1", RTX, RTX)).place(gpu=2, most=1) == Placement("w1", (0, 1))


def test_no_worker_at_all(tmp_path):
    assert Desk(tmp_path).place() == NoPlace("a worker (none is connected)")


@pytest.mark.parametrize(
    "wanted, text",
    [
        ({"gpu": 2}, None),
        ({"gpu": 0}, None),
        ({"gpu": 1, "gpu_type": "RTX"}, None),
        ({"gpu": 3}, "a worker with 3 GPUs (none of the connected workers has that)"),
        ({"gpu": 1, "gpu_type": "A100"}, "a worker with a A100 GPU (none of the connected workers has that)"),
        (
            {"gpu": 1, "sandbox": "gpu"},
            "a worker that can run the scripts of its agent (w1: it has no OpenShell)",
        ),
        ({"gpu": 0, "sandbox": "gateway"}, None),
    ],
)
def test_what_no_connected_worker_has_can_be_told_before_a_plan_starts(wanted, text):
    """Also while its GPUs are busy."""
    said = no_worker(wanted, [replace(worker("w1", RTX, RTX), sandbox_error=NO_SANDBOXES)])
    assert (said or "").replace(NO_SANDBOXES, "it has no OpenShell") == (text or "")
    assert no_worker(wanted, []) == "a worker (none is connected)"


OLD = OutdatedWorker(worker_id="old", gpus=worker("old", A100).gpus, service_version="v0.9")


def test_an_outdated_worker_gets_no_step_and_is_named_when_it_would_fit(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX))
    desk.fleet.outdated = [OLD]
    said = desk.place(gpu=1, gpu_type="A100").waiting_for
    offered = "a worker with a A100 GPU (none of the connected workers has that)"
    assert said.startswith(f"{offered}; the worker old")
    assert "has version v0.9 of the worker service" in said and "Upgrade the worker service" in said
    assert desk.place("b", worker="old").waiting_for.count("the worker old has version") == 1


@pytest.mark.parametrize("wanted", [{"gpu": 2}, {"gpu": 1, "gpu_type": "H200"}, {"gpu": 1, "worker": "w9"}])
def test_an_outdated_worker_that_would_not_fit_either_is_not_named(wanted):
    assert "v0.9" not in no_worker(wanted, [], [OLD])
    assert "v0.9" in no_worker({"gpu": 1}, [], [OLD])
    assert no_worker({"gpu": 1}, [worker("w1", RTX)], [OLD]) is None


def test_a_worker_that_could_not_take_a_step_is_passed_over_and_then_comes_last(tmp_path):
    desk = Desk(tmp_path, worker("w1", RTX))
    key = StepKey("run-1", "train", 0, 1)
    desk.placer.avoid(key, "w1", 60.0, "a GPU that another program uses")
    assert desk.place() == NoPlace("a GPU that another program uses")
    assert desk.place(gpu=2) == NoPlace("a worker with 2 GPUs (none of the connected workers has that)")
    assert desk.place("another").worker_id == "w1"  # other steps still use it
    desk.placer.release(StepKey("run-1", "another", 0, 1))
    desk.clock.now += 61
    desk.fleet.connected.append(worker("w2", RTX))
    assert desk.place().worker_id == "w2"
    desk.placer.release(key)
    desk.fleet.connected.pop()
    assert desk.place().worker_id == "w1"  # with no other worker it is better than none
