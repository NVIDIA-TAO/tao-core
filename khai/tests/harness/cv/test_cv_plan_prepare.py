# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI gets for a gear before its workflow file is written: the model's files, the data that is there,
and the worker with the GPUs that the user named."""

import shutil

import pytest
from cv_gateway_support import ModelFolder
from cv_plan_support import MODEL
from cv_request_support import cv_request
from workflow_support import RTX, worker

from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.prepare import MODELS, SKIPPED, WORKER, Preparation
from khai.harness.cv.plan.spec import PlannedWork

BACKBONE = "hf://google/siglip2-so400m-patch16-256@main"  # the weights and the start model of the only model
DETECTOR = "ngc://nvidia/tao/peoplenet"


class Site:
    """The preparation on ``desk``'s site, with a folder of model files that are made up."""

    def __init__(self, desk):
        self.desk = desk
        self.objects = ObjectStore(desk.data.parent / "objects")
        self.files = ModelFolder(desk.models, b"the weights of the start model")
        self.said = []

    def prepare(self, before=None, *, gear="data", files=True, task=None, **request):
        """Prepare a gear of the plan for a request. ``before``: what was prepared for it so far."""
        new = self.desk.create(task or cv_request(self.desk.data, **request))
        work = PlannedWork.of_plan(new.spec, self.desk.context.workflows)
        model = self.desk.requests.models.model(work, MODEL)
        found = Preparation(
            self.desk.context, self.objects, self.files if files else None, lambda: self.desk.workers
        )
        return found.run(work, {gear: model}, before or {}, self.said.append)


@pytest.fixture
def site(desk):
    return Site(desk)


# ---- the model ---------------------------------------------------------------------------------------------
def test_the_loop_gets_its_start_model_its_weights_and_the_person_detector(site):
    prepared = site.prepare()
    assert prepared[GEARS] == {"data": MODEL}
    assert prepared[SKIPPED] == [] and WORKER not in prepared
    model = prepared[MODELS][MODEL]
    start = site.objects.path(model["checkpoint"])  # in KHAI's own store, under its checksum
    assert start.read_bytes() == site.files.content
    folder = model["files"][BACKBONE]
    assert folder["pinned"] == "revision-1"
    assert folder["folder"] in str(model["config"])  # the Jobs read the weights from there
    assert model["detector"].startswith(str(site.desk.models))
    assert BACKBONE in site.files.asked
    assert any(uri.startswith(DETECTOR) for uri in site.files.asked)


def test_work_that_makes_no_images_needs_no_detector(site):
    model = site.prepare(workflow={"intent": {"analyze": True}})[MODELS][MODEL]
    assert "detector" not in model
    assert not any(uri.startswith(DETECTOR) for uri in site.files.asked)


def test_work_that_only_makes_images_needs_no_model(site):
    model = site.prepare(workflow={"intent": {"generate": ["shoe color=grey"]}})[MODELS][MODEL]
    assert "checkpoint" not in model and model["detector"].startswith(str(site.desk.models))
    assert [uri for uri in site.files.asked if not uri.startswith(DETECTOR)] == []


def test_the_user_hears_how_far_a_download_is(site):
    site.files.play = lambda uri, progress: (
        progress(uri, 1_000_000, 4_000_000),
        progress(uri, 5_000_000, None),
    )
    site.prepare()
    assert f"KHAI downloads {BACKBONE}: 25 %" in site.said
    assert f"KHAI downloads {BACKBONE}: 5 MB" in site.said


def test_a_second_preparation_keeps_the_start_model(site):
    """The files at the source can change while a plan runs, but not the model that it started from."""
    first = site.prepare()
    site.files.content = b"a newer version"
    shutil.rmtree(site.files.folder)
    again = site.prepare(first, gear="data-2")
    assert again[MODELS][MODEL]["checkpoint"] == first[MODELS][MODEL]["checkpoint"]
    assert again[GEARS] == {"data": MODEL, "data-2": MODEL}


def test_every_gear_that_may_run_next_is_prepared_and_each_model_once(site):
    """The plan supervisor chooses one of them only then."""
    first, second = MODEL, "siglip2-pas-b"
    site.desk.change(bindings=[{"id": second, "model": MODEL}])
    work = site.desk.work(gears={"hpo": {}})
    models = site.desk.requests.models
    gears = {"data-2": models.model(work, second), "hpo": models.model(work, first)}
    preparation = Preparation(site.desk.context, site.objects, site.files, None)
    before = site.prepare()
    site.files.asked.clear()
    prepared = preparation.run(work, gears, before, site.said.append)
    assert prepared[GEARS] == {"data": first, "data-2": second, "hpo": first}
    assert set(prepared[MODELS]) == {first, second}
    start = prepared[MODELS][first]["checkpoint"]
    assert start == before[MODELS][first]["checkpoint"]

    alone = {"hpo": gears["hpo"], "hpo-2": gears["hpo"]}
    site.files.asked.clear()
    preparation.run(work, {"hpo": gears["hpo"]}, before, site.said.append)
    once = list(site.files.asked)
    site.files.asked.clear()
    preparation.run(work, alone, before, site.said.append)
    assert site.files.asked == once


def test_the_users_own_checkpoint_is_the_file_that_they_approved(site):
    own = site.desk.data / "own.pth"
    own.write_text("the user's weights")
    task = cv_request(site.desk.data, model={"checkpoint": str(own)})
    first = site.prepare(task=task)[MODELS][MODEL]["checkpoint"]
    assert site.objects.path(first).read_text() == "the user's weights"
    assert site.prepare(task=task)[MODELS][MODEL]["checkpoint"] == first


@pytest.mark.parametrize(
    ("change", "error", "code"),
    [
        (lambda file: file.write_text("other weights"), ConflictError, "checkpoint_changed"),
        (lambda file: file.unlink(), ValidationError, "invalid_checkpoint"),
    ],
    ids=["changed", "gone"],
)
def test_a_checkpoint_that_is_not_there_any_more_ends_the_preparation(site, change, error, code):
    own = site.desk.data / "own.pth"
    own.write_text("the user's weights")
    new = site.desk.create(cv_request(site.desk.data, model={"checkpoint": str(own)}))
    work = PlannedWork.of_plan(new.spec, site.desk.context.workflows)
    model = site.desk.requests.models.model(work, MODEL)
    change(own)
    preparation = Preparation(site.desk.context, site.objects, site.files, None)
    with pytest.raises(error) as failed:
        preparation.run(work, {"data": model}, {}, site.said.append)
    assert failed.value.code == code


def test_a_site_that_cannot_download_says_which_file_is_missing(site):
    with pytest.raises(ValidationError) as failed:
        site.prepare(files=False)
    assert failed.value.code == "model_source_missing" and BACKBONE in failed.value.message


# ---- the data ----------------------------------------------------------------------------------------------
def test_data_to_use_if_it_is_there_is_looked_for_once(site):
    test_set = site.desk.data / "benchmark"
    maybe = {"uri": str(test_set), "if_present": True}
    request = {"data": {"benchmark": maybe}}
    assert site.prepare(**request)[SKIPPED] == []

    kept = test_set.rename(test_set.with_name("elsewhere"))
    first = site.prepare(**request)
    assert first[SKIPPED] == ["benchmark"]
    kept.rename(test_set)  # too late: the plan has begun without a test set
    assert site.prepare(first, **request)[SKIPPED] == ["benchmark"]


def test_data_that_has_gone_since_the_approval_ends_the_preparation(site):
    task = cv_request(site.desk.data)
    new = site.desk.create(task)
    work = PlannedWork.of_plan(new.spec, site.desk.context.workflows)
    model = site.desk.requests.models.model(work, MODEL)
    shutil.rmtree(site.desk.data / "mining_pool")
    preparation = Preparation(site.desk.context, site.objects, site.files, None)
    with pytest.raises(ValidationError) as failed:
        preparation.run(work, {"data": model}, {}, site.said.append)
    assert failed.value.code == "dataset_not_found" and "mining_pool" in failed.value.message
    assert site.files.asked == []  # nothing was downloaded for it


# ---- the GPUs ----------------------------------------------------------------------------------------------
def test_gpus_that_the_user_named_belong_to_one_worker(site):
    site.desk.workers = [worker("w1", RTX), worker("w2", RTX, RTX)]
    first = site.prepare(gpu_devices=[1])
    assert first[WORKER] == "w2"
    site.desk.workers.insert(0, worker("w3", RTX, RTX))
    assert site.prepare(first, gpu_devices=[1])[WORKER] == "w2"  # an index means nothing on another machine


def test_a_plan_waits_for_the_worker_with_its_gpus(site):
    site.desk.workers = [worker("w2", RTX, RTX)]
    new = site.desk.create(cv_request(site.desk.data, gpu_devices=[1]))
    work = PlannedWork.of_plan(new.spec, site.desk.context.workflows)
    model = site.desk.requests.models.model(work, MODEL)
    preparation = Preparation(site.desk.context, site.objects, site.files, lambda: [worker("w1", RTX)])
    with pytest.raises(ProviderError) as failed:
        preparation.run(work, {"data": model}, {}, site.said.append)
    assert failed.value.code == "worker_not_ready" and "the GPUs 1 of the plan" in failed.value.message
