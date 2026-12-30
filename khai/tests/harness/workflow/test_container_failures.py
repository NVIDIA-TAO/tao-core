# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Container steps when something goes wrong: the program, its worker, the object storage or the gateway."""

from dataclasses import replace

import pytest
from container_support import IMAGE, PROBLEM_SECONDS, REPORT, Machine, all_ways, program
from workflow_support import A100, FAST, RTX, lock, until

from khai.core.contracts.images import ImageState, PullState
from khai.core.errors import ProviderError
from khai.core.workflow.names import Reason, RunState, StepState
from khai.harness.workflow import containers, files
from khai.harness.workflow.steps import docker

# Notes that it runs, and ends once the test has made the file ``<flag>``.
UNTIL_FLAG = """
import time
out, flag = sys.argv[1:]
open(flag + ".runs", "w").close()
while not os.path.exists(flag):
    time.sleep(0.01)
json.dump("done", open(out + "/report.json", "w"))
"""


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Short waits."""
    monkeypatch.setattr(containers, "SLICE_SECONDS", 0.1)
    monkeypatch.setattr(containers, "STOP_SECONDS", 2.0)
    monkeypatch.setattr(docker, "UNCONFIRMED_SECONDS", 0.2)
    monkeypatch.setattr(docker, "FETCH_PAUSES", (0.01, 0.01))


class Waiting:
    """A step whose program runs until the test lets it end."""

    def __init__(self, site, name="train"):
        self.flag = site.folder / f"{name}-may-end"
        self.site, self.name = site, name

    def step(self, **options):
        return program(self.name, UNTIL_FLAG, "${step.outputs}", str(self.flag), **options)

    def runs(self):
        """Wait until the program runs."""
        until((self.flag.parent / f"{self.flag.name}.runs").exists, f"{self.name} runs")

    def end(self):
        self.flag.touch()

    def again(self):
        """Forget that it ran."""
        (self.flag.parent / f"{self.flag.name}.runs").unlink()


def told(site, name):
    """What the user is told about a step."""
    return next(view for view in site.engine.status("run-1")["steps"] if view["step"] == name)


# ---- the program -------------------------------------------------------------------------------------------
@all_ways
def test_a_program_that_fails_says_why(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    train = program("train", "print('loading'); print('no such class: cat'); sys.exit(3)", outputs=REPORT)
    run = site.run(lock(train))
    assert run.state is RunState.ATTENTION
    error = site.error("train")
    assert error["cause"] == "program_error"
    assert (
        error["message"]
        == "The program ended with exit code 3; its last output: loading | no such class: cat"
    )
    assert error["details"] == {"worker_id": "w1", "exit_code": 3}
    assert (site.step_folder("train") / "log.txt").read_text() == "loading\nno such class: cat\n"
    assert site.docker().open_containers() == []


def test_a_program_that_was_killed_is_not_called_wrong(bench):
    site = bench()
    site.run(lock(program("train", "import signal; os.kill(os.getpid(), signal.SIGKILL)")))
    error = site.error("train")
    assert error["cause"] == "killed" and "most likely because its memory was full" in error["message"]


@pytest.mark.parametrize("gpu", [1, 0], ids=["the worker stops it", "the engine stops it"])
def test_a_program_that_runs_too_long_is_stopped(bench, gpu):
    site = bench(options=replace(FAST, poll_seconds=0.02, grace_seconds=0.1))
    train = Waiting(site)
    site.run(lock(train.step(timeout=1, gpu=gpu)))
    error = site.error("train")
    assert error["cause"] == "timeout"
    assert error["message"] == "The step ran longer than 1 s and was stopped"
    assert site.docker().open_containers() == []
    (record,) = site.store.tries("run-1")
    assert record.gpu_seconds == pytest.approx(gpu * record.program_seconds)
    assert 1.0 <= record.program_seconds < 3.0


# ---- the worker is not ready -------------------------------------------------------------------------------
def test_an_image_that_cannot_be_pulled_ends_the_try_at_once(bench):
    site = bench()
    missing, broken = (f"registry.example/{name}@sha256:{'b' * 64}" for name in ("missing", "broken"))
    site.docker().registry[broken] = ProviderError("image_pull_failed", "the disk is full")
    site.run(lock(program("train", "", image=missing), program("score", "", image=broken)))
    assert site.error("train")["cause"] == site.error("score")["cause"] == "image_pull_failed"
    assert "The registry has no such image" in site.error("train")["message"]
    assert site.docker().started() == [] and site.docker().open_containers() == []


def test_the_user_sees_at_once_that_the_worker_pulls_the_image(bench, monkeypatch):
    monkeypatch.setattr(containers, "SLICE_SECONDS", 1000.0)
    site = bench()
    image = f"registry.example/large@sha256:{'c' * 64}"
    site.docker().registry[image] = None
    site.docker().may_pull.clear()
    train = Waiting(site)
    site.create(lock(train.step(image=image)))
    with site.background():
        until(lambda: "waiting_for" in told(site, "train"), "the step waits")
        assert told(site, "train")["state"] == "running"
        assert told(site, "train")["waiting_for"] == "its image, which the worker w1 pulls"
        site.docker().may_pull.set()
        train.runs()
        until(lambda: "waiting_for" not in told(site, "train"), "nothing is in its way any more")
        train.end()
    assert site.states() == {"train": "succeeded"}


def test_a_step_waits_for_a_gpu_that_another_program_uses(bench):
    site = bench()
    site.docker().busy_gpus.add("0")
    site.create(lock(program("train", "json.dump(1, open(sys.argv[1] + '/report.json', 'w'))",
                             "${step.outputs}", gpu=1)))  # fmt: skip
    with site.background():
        until(lambda: "outside KHAI" in told(site, "train").get("waiting_for", ""), "the step waits")
        assert told(site, "train")["waiting_for"] == (
            "its GPUs on the worker w1, which a program outside KHAI uses"
        )
        site.docker().busy_gpus.clear()
    (record,) = site.store.tries("run-1")
    assert record.state is StepState.SUCCEEDED and record.key.attempt == 1
    assert site.docker().open_containers() == []


def test_a_worker_without_room_on_its_disk_starts_nothing(bench):
    site = bench(site={"min_free_bytes": 1e18})
    site.run(lock(program("train", "")))
    error = site.error("train")
    assert error["cause"] == "worker_not_ready"
    assert "GB free, and a step needs 1e+09 GB. Free some space there" in error["message"]
    assert site.docker().profiles == {}


def test_a_worker_that_gets_no_files_starts_nothing(bench):
    site = bench(Machine("w1", RTX, shared=False))
    site.computes.relay = None  # a gateway that carries no files itself
    site.run(lock(program("train", "")))
    error = site.error("train")
    assert error["cause"] == "worker_not_ready"
    assert "The worker w1 does not have the gateway's folders" in error["message"]
    assert f"{site.jobs}: " in error["message"] and "has neither object storage nor" in error["message"]
    assert site.docker().profiles == {}


# ---- the worker goes away ----------------------------------------------------------------------------------
@all_ways
@pytest.mark.parametrize("ends", ["before", "after"])
def test_a_program_goes_on_while_its_worker_starts_again(bench, storage, ends):
    """``ends``: whether the program ends before the worker service is back."""
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    train = Waiting(site)
    site.create(lock(train.step(gpu=1), deliver={"report": "${steps.train.outputs.report}"}))
    with site.background() as ended:
        train.runs()
        site.machines["w1"].stop()
        if ends == "before":
            train.end()
            site.docker().wait()
        site.machines["w1"].start()
        train.end()
    assert ended[0].delivered == {"report": "done"}, site.error("train")
    assert len(site.docker().started()) == 1 and site.docker().open_containers() == []


def test_a_worker_that_starts_again_goes_on_with_the_image(bench):
    site = bench()
    image = f"registry.example/large@sha256:{'c' * 64}"
    site.docker().registry[image] = None
    site.docker().may_pull.clear()
    train = Waiting(site)
    train.end()
    site.create(lock(train.step(image=image)))
    with site.background() as ended:
        until(lambda: "waiting_for" in told(site, "train"), "the worker pulls the image")
        site.machines["w1"].stop()
        site.docker().may_pull.set()
        site.machines["w1"].start()
    assert ended[0].state is RunState.ENDED, site.error("train")
    assert len(site.docker().started()) == len(site.docker().profiles) == 1


def test_a_program_whose_start_was_cut_off_is_given_up(bench, monkeypatch):
    """The worker went down as it started the program, so nobody knows whether it ran."""
    site = bench()
    train = Waiting(site)
    site.create(lock(train.step(attempts=2, retry_on=["worker_lost"])))
    start_exec, cut_off = site.docker().start_exec, []

    def start(exec_id):
        if not cut_off:
            cut_off.append(exec_id)
            raise ProviderError("docker_unavailable", "Docker does not answer")
        return start_exec(exec_id)

    monkeypatch.setattr(site.docker(), "start_exec", start)
    with site.background():
        train.runs()
        train.end()
    first, second = site.store.tries("run-1")
    assert first.error["cause"] == "worker_lost" and "job_start_uncertain" in first.error["message"]
    assert second.state is StepState.SUCCEEDED and site.docker().open_containers() == []


def test_a_worker_that_loses_count_of_its_gpu_time_is_no_fault_of_the_program(bench):
    """It stops every container then, and starts again. The step does so too, and nobody has to decide
    anything."""
    site = bench()
    train = Waiting(site)
    site.create(lock(train.step(attempts=2, retry_on=["worker_lost"], gpu=1)))
    with site.background() as ended:
        train.runs()
        site.machines["w1"].lose_count()
        assert site.docker().open_containers() == []
        train.end()
        site.machines["w1"].start()
    first, second = site.store.tries("run-1")
    assert first.error["cause"] == "worker_lost"
    assert first.error["message"].startswith("The worker w1 lost the program (accounting_unavailable)")
    assert second.state is StepState.SUCCEEDED and ended[0].state is RunState.ENDED


def test_a_step_moves_to_another_worker_when_its_own_is_gone(bench):
    site = bench(Machine("w1", RTX), Machine("w2", A100))
    train = Waiting(site)
    site.create(lock(train.step(attempts=2, retry_on=["worker_lost"], gpu=1)))
    with site.background():
        train.runs()
        (lost,) = [record.worker_id for record in site.store.tries("run-1")]
        site.machines[lost].stop()
        train.again()
        train.runs()
        train.end()
    first, second = site.store.tries("run-1")
    assert first.error["cause"] == "worker_lost" and second.state is StepState.SUCCEEDED
    assert {first.worker_id, second.worker_id} == {"w1", "w2"}

    # its container is closed when it is back, at the latest when the plan ends
    assert len(site.docker(lost).open_containers()) == 1
    site.machines[lost].start()
    until(lambda: lost in site.connected(), "the worker is back")
    site.containers.close_plan("plan-1")
    until(lambda: site.docker(lost).open_containers() == [], "the container is closed")


def test_a_program_that_the_worker_may_have_is_never_sent_again(bench, monkeypatch):
    site = bench()
    look = containers.Container.look
    since_the_start = []

    def unsure(container):
        if site.docker().started():
            since_the_start.append(container.name)
        if len(since_the_start) < 5:
            raise containers.NotConfirmed
        return look(container)

    monkeypatch.setattr(containers.Container, "look", unsure)
    monkeypatch.setattr(docker, "UNCONFIRMED_SECONDS", PROBLEM_SECONDS)
    train = Waiting(site)
    train.end()
    assert site.run(lock(train.step())).state is RunState.ENDED
    assert len(since_the_start) >= 5 and len(site.docker().started()) == 1

    def never(container):
        raise containers.NotConfirmed

    monkeypatch.setattr(containers.Container, "look", never)
    monkeypatch.setattr(docker, "UNCONFIRMED_SECONDS", 0.2)
    site.run(lock(Waiting(site, "other").step()), run_id="run-2", number=2)
    error = site.store.tries("run-2")[0].error
    assert error["cause"] == "worker_lost"
    assert error["message"] == "The worker w1 never confirmed that it got the program"
    assert len(site.docker().started()) == 2 and site.docker().open_containers() == []


# ---- the gateway starts again ------------------------------------------------------------------------------
@all_ways
def test_a_program_goes_on_while_the_gateway_starts_again(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    train = Waiting(site)
    site.create(lock(train.step(gpu=1), deliver={"report": "${steps.train.outputs.report}"}))
    with site.background():
        train.runs()
        site.restart()
    train.end()
    run = site.engine.advance("run-1")
    assert run.state is RunState.ENDED and run.delivered == {"report": "done"}, site.error("train")
    assert len(site.docker().started()) == 1 and site.docker().open_containers() == []


def test_an_upload_goes_on_while_the_gateway_starts_again(bench, monkeypatch):
    """The worker asks for the URL of the next part before the restarted gateway has made its first call. The
    Job is one that the gateway has sent, so the worker gets it."""
    monkeypatch.setattr(files, "PART_BYTES", 40)
    site = bench(Machine("w1", RTX, shared=False), storage=True)
    train = Waiting(site)
    train.end()
    start_engine = site._engine

    def parts():
        return sum("/archive/" in url for url in site.bucket.objects)

    def start_later():
        site.bucket.may_upload.set()
        until(lambda: parts() > 2, "the worker uploads the other parts")
        return start_engine()

    monkeypatch.setattr(site, "_engine", start_later)
    site.create(lock(train.step(gpu=1), deliver={"report": "${steps.train.outputs.report}"}))
    site.bucket.may_upload.clear()
    with site.background():
        until(lambda: site.bucket.uploading, "the worker uploads the first part")
        assert parts() == 0
        site.restart()
    assert site.engine.advance("run-1").delivered == {"report": "done"}, site.error("train")
    assert len(site.docker().started()) == 1


@all_ways
def test_a_container_that_was_being_opened_is_used_after_a_restart(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    image = f"registry.example/large@sha256:{'c' * 64}"
    site.docker().registry[image] = None
    site.docker().may_pull.clear()
    train = Waiting(site)
    train.end()
    site.create(lock(train.step(image=image)))
    with site.background():
        until(lambda: "waiting_for" in told(site, "train"), "the worker pulls the image")
        site.restart()
    site.docker().may_pull.set()
    assert site.engine.advance("run-1").state is RunState.ENDED, site.error("train")
    assert len(site.docker().profiles) == len(site.docker().started()) == 1


def test_outputs_that_were_saved_are_not_fetched_again(bench, monkeypatch):
    """The gateway stops after it has saved the outputs and closed the container, before the engine knows."""
    site = bench()
    train = Waiting(site)
    train.end()
    outputs = docker.DockerSteps.outputs

    def cut_off(steps, call):
        saved = outputs(steps, call)
        site.engine.close()
        until(lambda: not site.engine.driven(), "the engine has stopped")
        return saved  # to nobody

    monkeypatch.setattr(docker.DockerSteps, "outputs", cut_off)
    site.create(lock(train.step(), deliver={"report": "${steps.train.outputs.report}"}))
    with site.background():
        pass
    assert site.states() == {"train": "running"}
    monkeypatch.setattr(docker.DockerSteps, "outputs", outputs)
    site.restart()
    assert site.engine.advance("run-1").delivered == {"report": "done"}
    assert len(site.docker().started()) == 1


# ---- the user stops the plan -------------------------------------------------------------------------------
@all_ways
def test_a_stop_ends_the_program(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    train = Waiting(site)
    site.create(lock(train.step(gpu=1)))
    with site.background() as ended:
        train.runs()
        site.engine.stop("run-1")
    assert (ended[0].state, ended[0].reason) == (RunState.CANCELLED, Reason.USER)
    assert site.states() == {"train": "cancelled"} and site.docker().open_containers() == []
    (record,) = site.store.tries("run-1")
    assert record.gpu_seconds > 0


def test_a_stop_does_not_wait_for_an_image(bench):
    site = bench()
    image = f"registry.example/large@sha256:{'c' * 64}"
    site.docker().registry[image] = None
    site.docker().may_pull.clear()
    site.create(lock(program("train", "", image=image)))
    with site.background() as ended:
        until(lambda: "waiting_for" in told(site, "train"), "the worker pulls the image")
        site.engine.stop("run-1")
        until(lambda: ended, "the run ends while the worker still pulls")
    assert ended[0].state is RunState.CANCELLED and site.docker().started() == []


# ---- the object storage ------------------------------------------------------------------------------------
def test_outputs_are_fetched_again_when_the_storage_did_not_answer(bench):
    site = bench(Machine("w1", RTX, shared=False), storage=True)
    train = Waiting(site)
    train.end()
    site.bucket.lose_downloads = 2
    assert site.run(lock(train.step())).state is RunState.ENDED, site.error("train")
    assert site.bucket.lose_downloads == 0 and len(site.docker().started()) == 1

    site.bucket.lose_downloads = 3
    site.run(lock(train.step(settings={"again": 1})), run_id="run-2", number=2)
    assert site.store.tries("run-2")[0].error["cause"] == "worker_not_ready"


def test_a_file_is_sent_once_and_again_only_when_it_is_gone(bench):
    site = bench(Machine("w1", RTX, shared=False), storage=True)
    model = site.objects.put_json("a large model", "model")
    url = f"s3://khai-test/engine/objects/{model['sha256']}"

    def use(number):
        read = "json.dump(json.load(open(sys.argv[2])), open(sys.argv[1] + '/report.json', 'w'))"
        step = program("use", read, "${step.outputs}", "${inputs.model}", inputs={"model": model},
                       settings={"number": number})  # fmt: skip
        document = lock(step, deliver={"report": "${steps.use.outputs.report}"})
        run = site.run(document, run_id=f"run-{number}", number=number)
        assert run.delivered == {"report": "a large model"}, site.store.tries(f"run-{number}")[0].error
        return site.bucket.uploaded.count(url), site.bucket.fetched.count(url)

    assert use(1) == (1, 1)
    assert use(2) == (1, 1)
    held = [path for path in (site.folder / "w1" / "data").rglob(model["sha256"]) if path.is_file()]
    assert held
    for path in held:
        path.unlink()
    assert use(3) == (1, 2)  # the worker has lost it
    for path in (site.folder / "w1" / "data").rglob(model["sha256"]):
        path.unlink()
    del site.bucket.objects[url]
    assert use(4) == (2, 3)  # the object storage has lost it too


@pytest.mark.parametrize("down_for", [2, 3], ids=["for a while", "for too long"])
def test_the_worker_sends_the_outputs_again(bench, down_for):
    """A program that has ended is not run again because the storage does not answer for a while."""
    site = bench(Machine("w1", RTX, shared=False), storage=True)
    site.bucket.lose_uploads = down_for
    train = Waiting(site)
    train.end()
    run = site.run(lock(train.step(), deliver={"report": "${steps.train.outputs.report}"}))
    assert len(site.docker().started()) == 1 and site.docker().open_containers() == []
    if down_for == 2:
        assert run.delivered == {"report": "done"}
    else:
        error = site.error("train")
        assert error["cause"] == "worker_not_ready"
        assert error["message"] == (
            "The outputs did not get from the worker w1 to the gateway (storage_unavailable)"
        )


def test_a_worker_that_starts_again_while_it_sends_the_outputs(bench):
    site = bench(Machine("w1", RTX, shared=False), storage=True)
    train = Waiting(site)
    train.end()
    site.bucket.may_upload.clear()
    site.create(lock(train.step(), deliver={"report": "${steps.train.outputs.report}"}))
    with site.background() as ended:
        until(lambda: site.bucket.uploading, "the worker sends the outputs")
        site.machines["w1"].stop(killed=True)
        site.bucket.may_upload.set()
        site.machines["w1"].start()
    assert ended[0].delivered == {"report": "done"}, site.error("train")
    assert len(site.docker().started()) == 1


# ---- several steps -----------------------------------------------------------------------------------------
def test_steps_run_on_two_workers_at_once(bench):
    site = bench(Machine("w1", RTX), Machine("w2", RTX))
    first, second = Waiting(site, "first"), Waiting(site, "second")
    site.create(lock(first.step(gpu=1), second.step(gpu=1)))
    with site.background():
        first.runs()
        second.runs()
        assert {told(site, name)["worker"] for name in ("first", "second")} == {"w1", "w2"}
        first.end()
        second.end()
    assert site.states() == {"first": "succeeded", "second": "succeeded"}


def test_a_saved_result_is_used_while_its_files_exist(bench):
    site = bench()
    write = program(
        "write",
        "open(sys.argv[1] + '/rows.jsonl', 'w').write('{}')",
        "${step.outputs}",
        outputs={"rows": {"format": "rows.v1", "path": "rows.jsonl"}},
    )
    document = lock(write, deliver={"rows": "${steps.write.outputs.rows}"})
    rows = site.run(document).delivered["rows"]
    assert site.run(document, run_id="run-2", number=2).delivered["rows"] == rows
    assert len(site.docker().started()) == 1
    (site.objects.root / rows["sha256"]).unlink()
    assert site.run(document, run_id="run-3", number=3).delivered["rows"] == rows
    assert len(site.docker().started()) == 2
    assert IMAGE in site.docker().images


# ---- the pull of an image ----------------------------------------------------------------------------------
def pulled(site, image):
    """How the pull of an image on the worker ends."""
    compute, seen = site.computes.for_worker("w1"), []

    def ended():
        seen.append(containers.pull_image(compute, image))
        return seen[-1].state is not PullState.PULLING

    until(ended, f"the pull of {image} ends")
    return seen[-1]


def test_a_worker_says_which_image_a_tag_stands_for(bench):
    site = bench()
    site.docker().registry[IMAGE], site.docker().tags["images.example/cv:v1.0"] = None, IMAGE
    assert pulled(site, "images.example/cv:v1.0") == ImageState(
        image="images.example/cv:v1.0", state=PullState.READY, pinned=IMAGE
    )


def test_an_image_that_no_registry_has_fails_with_the_reason(bench):
    state = pulled(bench(), "images.example/cv:v9.9")
    assert (state.state, state.pinned) == (PullState.FAILED, None)
    assert "The registry has no such image" in state.error
