# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The large files that no plan needs any more are deleted from KHAI's file store, and no other file."""

import os
import time
from dataclasses import replace

import pytest
from plan_support import ANNA, BEN, PlanBench, scores
from workflow_support import until

from khai.core.errors import ConflictError
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.plans.cleanup import FileCleanup
from khai.harness.workflow.plans.driver import PlanDriver

DAY = 86400.0
LARGE = 1000


class Store(ObjectStore):
    CONTAINERS = frozenset({"list.v1"})


@pytest.fixture
def bench(tmp_path):
    return PlanBench(tmp_path, **scores(0.5, 0.95))


@pytest.fixture
def objects(tmp_path):
    return Store(tmp_path / "objects")


@pytest.fixture
def cleanup(bench, objects):
    return FileCleanup(objects, bench.store, bench.engine_store, 7 * DAY, large_bytes=LARGE)


def stored(bench, objects, name, size=LARGE, schema="model.v1", days_ago=30.0):
    """A file that nobody has used for some days."""
    path = objects.root.parent / name
    path.write_bytes(name.encode().ljust(size, b"."))
    return aged(bench, objects, objects.put_file(path, schema), days_ago)


def aged(bench, objects, reference, days_ago=30.0):
    then = bench.clock.now - days_ago * DAY
    os.utime(objects.root / reference["sha256"], (then, then))
    return reference


def there(objects, *references):
    """Which files are still there. It does not count as a use, as ``has`` does."""
    return [(objects.root / one["sha256"]).is_file() for one in references]


def ended(bench, owner=ANNA, *, days_ago, status="candidate_found", **changes):
    plan_id = bench.approve(owner)
    at = bench.clock.now - days_ago * DAY
    bench.store.update(plan_id, status=status, ended_at=at, **changes)
    return plan_id


def test_files_of_plans_that_ended_long_ago_are_deleted(bench, objects, cleanup):
    old, small, recent, live, nobody = (
        stored(bench, objects, name, size)
        for name, size in (("old", LARGE), ("small", 10), ("recent", LARGE), ("live", LARGE), ("none", LARGE))
    )
    ended(bench, days_ago=8, prepared={"model": old, "score": small})
    ended(bench, BEN, days_ago=6, prepared={"model": recent})
    bench.store.update(bench.approve(), prepared={"deep": [{"model": {**live, "name": "best"}}]})
    assert cleanup.clean() == 2 * LARGE
    assert there(objects, old, small, recent, live, nobody) == [False, True, True, True, False]
    assert cleanup.clean() == 0


def test_a_file_that_was_used_not_long_ago_stays(bench, objects, cleanup):
    """Also when no plan names it yet: its step may be about to start."""
    asked, again = stored(bench, objects, "asked"), stored(bench, objects, "again")
    bench.clock.now = time.time()
    assert objects.has(asked["sha256"])
    assert objects.put_file(objects.root.parent / "again", "model.v1") == again
    assert cleanup.clean() == 0
    assert there(objects, asked, again) == [True, True]


def test_the_files_that_a_file_names_stay_with_it(bench, objects, cleanup):
    image = stored(bench, objects, "image")
    listing = aged(bench, objects, objects.put_json({"images": [image]}, "list.v1"))
    bench.store.update(bench.approve(), prepared={"data": listing})
    assert cleanup.clean() == 0
    assert there(objects, image) == [True]


def test_what_a_plan_builds_on_stays_as_long_as_that_plan_goes_on(bench, objects, cleanup):
    model = stored(bench, objects, "model")
    earlier = ended(bench, days_ago=100, prepared={"model": model})
    later = bench.approve(continues=earlier)
    assert cleanup.clean() == 0
    bench.store.update(later, status="stopped", ended_at=bench.clock.now - 8 * DAY)
    assert cleanup.clean() == LARGE
    assert there(objects, model) == [False]


def test_what_the_steps_of_a_plan_have_made_stays_while_it_runs(bench, objects, cleanup):
    model = stored(bench, objects, "model")
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    [run] = bench.engine_store.runs(plan_id)
    record = bench.engine_store.tries(run.run_id)[0]
    bench.engine_store.save_try(replace(record, outputs={"model": model}))
    assert cleanup.clean() == 0
    bench.store.update(plan_id, ended_at=bench.clock.now - 8 * DAY)
    assert cleanup.clean() == LARGE


def test_a_file_that_is_used_at_this_moment_is_not_deleted(bench, objects, cleanup, monkeypatch):
    model, before = stored(bench, objects, "model"), bench.clock.now - 7 * DAY
    named = objects.named
    monkeypatch.setattr(objects, "named", lambda value: objects.has(model["sha256"]) and named(value))
    bench.clock.now = time.time() + DAY
    cleanup.clean()
    assert there(objects, model) == [True]
    assert not objects.delete(model["sha256"], before)


def test_other_files_in_the_folder_are_left_alone(bench, objects, cleanup):
    stored(bench, objects, "model")
    for name in ("notes.txt", ".pending-1"):
        (objects.root / name).write_bytes(b"x" * LARGE)
        os.utime(objects.root / name, (0, 0))
    cleanup.clean()
    assert sorted(path.name for path in objects.root.iterdir()) == [".pending-1", "notes.txt"]


def test_a_container_file_that_lost_its_files_does_not_count_as_there(bench, objects):
    """Otherwise a plan would take over a result that it cannot read."""
    image = stored(bench, objects, "image")
    listing = objects.put_json({"images": [image]}, "list.v1")
    assert objects.holds({"data": listing})
    (objects.root / image["sha256"]).unlink()
    assert not objects.holds({"data": listing})


def test_a_failed_plan_whose_files_are_gone_is_not_resumed(bench, objects):
    plan_id = ended(bench, days_ago=30, status="failed")
    bench.service.parts = replace(bench.parts, holds=lambda value: False)
    with pytest.raises(ConflictError, match="A new plan can go on from it") as caught:
        bench.service.resume(ANNA, bench.key(), plan_id)
    assert caught.value.info.code == "plan_files_deleted"
    assert bench.status(plan_id) == "failed"
    bench.service.parts = bench.parts
    bench.service.resume(ANNA, bench.key(), plan_id)
    assert bench.status(plan_id) == "running"


def test_it_goes_on_beside_the_plans_and_an_error_does_not_end_it(bench, objects, cleanup, caplog):
    model, looks, named = stored(bench, objects, "model"), [], objects.named
    cleanup._every = 0.01

    def broken_once(value):
        looks.append(1)
        if len(looks) == 1:
            raise OSError("the disk does not answer")
        return named(value)

    objects.named = broken_once
    driver = PlanDriver(bench.work, tick_seconds=0.01, beside=(cleanup,))
    driver.start()
    try:
        until(lambda: there(objects, model) == [False], "the old file is deleted")
    finally:
        driver.stop(timeout=10)
    assert "trying again later" in caplog.text
    assert not cleanup._thread.is_alive()
