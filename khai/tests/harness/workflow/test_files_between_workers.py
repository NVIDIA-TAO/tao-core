# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A step on one worker reads what a step on another worker made, at a site without shared folders and without
object storage: the files go through the gateway, over the workers' connections, and nothing stays in transit
there."""

import hashlib

import pytest
from container_support import CHANNEL, REPORT, Machine, benches, program
from workflow_support import RTX, lock, until

from khai.core.workflow.names import RunState
from khai.harness.workflow import files
from khai.integrations.compute.object_part_messages import PART_BYTES
from khai.integrations.compute.object_url_messages import ObjectAccess

THOR = "NVIDIA Jetson AGX Thor"
DEPLOY = f"registry.example/large@sha256:{'c' * 64}"
MODEL_BYTES = 3 * PART_BYTES + 17  # several parts
TRAIN = f"""
import random
content = random.Random(7).randbytes({MODEL_BYTES})
open(sys.argv[1] + "/model.bin", "wb").write(content)
"""
OPTIMIZE = """
import hashlib
content = open(here(sys.argv[2]), "rb").read()
found = {"sha256": hashlib.sha256(content).hexdigest(), "gpu": json.loads(os.environ["KHAI_TEST_GPUS"]),
         "image": os.environ["KHAI_TEST_IMAGE"]}
json.dump(found, open(sys.argv[1] + "/report.json", "w"))
"""
MODEL = {"model": {"format": "file", "path": "model.bin"}}


@pytest.fixture
def bench(tmp_path):
    with benches(tmp_path) as make:
        yield make


def two_workers(bench):
    """An RTX machine and a Jetson, which share nothing with the gateway."""
    site = bench(
        Machine("trainer", RTX, shared=False, here=False),
        Machine("jetson", THOR, shared=False, here=False),
        storage=CHANNEL,
    )
    site.docker("jetson").registry[DEPLOY] = None  # it can be pulled there
    return site


def plan(**more):
    train = program(
        "train", TRAIN, "${step.outputs}", outputs=MODEL, gpu=1, requirements={"gpu": 1, "gpu_type": RTX}
    )
    optimize = program(
        "optimize",
        OPTIMIZE,
        "${step.outputs}",
        "${inputs.model}",
        needs=["train"],
        inputs={"model": "${steps.train.outputs.model}"},
        outputs=REPORT,
        image=DEPLOY,
        gpu=1,
        requirements={"gpu": 1, "gpu_type": "Jetson AGX Thor"},
        **more,
    )
    return lock(train, optimize, deliver={"report": "${steps.optimize.outputs.report}"})


def in_transit(site):
    """What is still in the gateway's relay folder."""
    return sorted(site.relay_folder.iterdir()) if site.relay_folder.exists() else []


def errors(site):
    return [(record.key.step, record.error) for record in site.store.tries("run-1")]


def where(site):
    return {record.key.step: record.worker_id for record in site.store.tries("run-1")}


def test_each_step_runs_on_its_kind_of_worker_in_its_own_image(bench):
    site = two_workers(bench)
    run = site.run(plan())
    assert run.state is RunState.ENDED, errors(site)
    model = site.outputs("train")["model"]
    assert run.delivered["report"] == {"sha256": model["sha256"], "gpu": [THOR], "image": DEPLOY}
    assert where(site) == {"train": "trainer", "optimize": "jetson"}
    # the image was pulled on the one worker that needs it
    assert DEPLOY in site.docker("jetson").images and DEPLOY not in site.docker("trainer").images

    assert in_transit(site) == []
    assert site.relay._offered == site.relay._incoming == {} and site.relay._accepted == []
    left = [path for path in site.jobs.rglob("*") if path.is_file() and path.stat().st_size >= PART_BYTES]
    assert left == []  # neither the archive nor the unpacked outputs
    for name in ("trainer", "jetson"):
        assert site.docker(name).open_containers() == []
        steps = site.folder / name / "data" / "khai" / "steps"
        assert not steps.exists() or list(steps.iterdir()) == []


def test_a_gateway_that_starts_again_in_the_middle_of_a_copy(bench, monkeypatch):
    """What had arrived is deleted, and the worker sends the file again from the beginning."""
    monkeypatch.setattr(files, "PART_BYTES", 1 << 30)
    site = two_workers(bench)
    answer, seen = type(site.relay).answer, []

    def slow(relay, request):
        reply = answer(relay, request)
        if request.access is ObjectAccess.WRITE:
            seen.append((relay, request.offset, in_transit(site)))
        return reply

    monkeypatch.setattr(type(site.relay), "answer", slow)
    site.create(plan())
    first = site.relay
    with site.background():
        until(lambda: any(offset > 0 for _, offset, _ in seen), "the gateway has a part of the model")
        site.restart()
    assert site.relay is not first
    run = site.engine.advance("run-1")
    assert run.state is RunState.ENDED, errors(site)
    assert run.delivered["report"]["sha256"] == site.outputs("train")["model"]["sha256"]
    assert any(folder for _, _, folder in seen)  # it was there while it was on its way
    assert in_transit(site) == []
    assert len(site.docker("trainer").started()) == 1  # nothing was trained twice


def test_a_worker_that_is_lost_in_the_middle_of_a_copy_leaves_nothing_here(bench, monkeypatch):
    site = two_workers(bench)
    answer, cut = type(site.relay).answer, []

    def cut_off(relay, request):
        reply = answer(relay, request)
        if request.access is ObjectAccess.WRITE and request.offset > 0 and len(cut) < 2:
            cut.append(request.offset)
            site.machines["trainer"].bench.loop.loop.call_soon_threadsafe(
                site.listener._connections["trainer"].channel.abort
            )
        return reply

    monkeypatch.setattr(type(site.relay), "answer", cut_off)
    run = site.run(plan())
    assert run.state is RunState.ENDED, errors(site)
    assert len(cut) == 2 and in_transit(site) == []
    assert len(site.docker("trainer").started()) == 1


def test_a_stop_in_the_middle_of_a_copy_leaves_nothing_here(bench, monkeypatch):
    site = two_workers(bench)
    answer, parts = type(site.relay).answer, []

    def stop(relay, request):
        reply = answer(relay, request)
        if request.access is ObjectAccess.WRITE:
            parts.append(request.offset)
            if len(parts) == 1:
                site.engine.stop("run-1")
        return reply

    monkeypatch.setattr(type(site.relay), "answer", stop)
    run = site.run(plan())
    assert run.state is RunState.CANCELLED
    assert parts and in_transit(site) == []
    assert "optimize" not in where(site)


def test_a_full_disk_of_the_gateway_is_named(bench, monkeypatch):
    monkeypatch.setattr("khai.harness.workflow.steps.docker.FETCH_PAUSES", (0.0,))
    site = two_workers(bench)
    site.relay.spare_bytes = 1 << 60
    site.run(plan())
    error = site.error("train")
    assert error["cause"] == "worker_not_ready" and "gateway_disk_full" in error["message"]
    assert in_transit(site) == []


def test_a_large_input_goes_to_a_worker_only_once(bench):
    """And it is read where it is: the gateway makes no copy of it."""
    site = two_workers(bench)
    content = b"m" * (2 * PART_BYTES)
    (site.data / "model.bin").write_bytes(content)
    asked, answer = [], site.relay.answer
    site.relay.answer = lambda request: asked.append(request.url) or answer(request)
    url = f"khai://gateway/khai/objects/{hashlib.sha256(content).hexdigest()}"
    read = "json.dump(len(open(here(sys.argv[2]), 'rb').read()), open(sys.argv[1] + '/report.json', 'w'))"
    for number in (1, 2):
        step = program(
            "read",
            read,
            "${step.outputs}",
            "${inputs.model}",
            inputs={"model": str(site.data / "model.bin")},
            folders=["model"],
            settings={"number": number},
            requirements={"gpu": 1, "gpu_type": RTX},
            gpu=1,
        )
        document = lock(step, deliver={"report": "${steps.read.outputs.report}"})
        run = site.run(document, run_id=f"run-{number}", number=number)
        assert run.delivered == {"report": len(content)}, site.store.tries(f"run-{number}")[0].error
    assert asked.count(url) == 2  # its two parts, once
    assert in_transit(site) == []
