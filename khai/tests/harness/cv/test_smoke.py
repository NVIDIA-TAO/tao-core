# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPU smoke test (``khai.harness.cv.smoke``) on a gateway with one worker: its small workflow runs with
KHAI's own engine and worker service, in made-up images. ``test_gpu_smoke`` has the gateway's side of it."""

import hashlib
import json
import shutil
import threading
from types import SimpleNamespace

import pytest
from container_support import STORAGE_URL, all_ways
from cv_bench_support import WorkerImages
from cv_bench_support import machine as cv_machine
from cv_plan_support import IMAGES
from cv_request_support import image_answer
from workflow_support import RTX, until

from khai.core.errors import CapabilityError, ProviderError
from khai.harness.cv.smoke import FRACTAL_SCRIPT, PLAN_ID, SmokeTests

WEIGHTS = b"weights" * 100
SHA256 = hashlib.sha256(WEIGHTS).hexdigest()
PICTURE = b"a picture of a fractal"
DRAWS = (
    f"import json, os, sys; open(sys.argv[1], 'wb').write({PICTURE!r});"
    " print('drawn on', *json.loads(os.environ['KHAI_TEST_GPUS']))"
)


class SmokeImages(WorkerImages):
    """KHAI's images. The one that trains draws the picture without PyTorch. ``draws``: what its program does.
    ``hides``: the images in which the model files are others than the gateway has."""

    def __init__(self, folder, answers=None):
        super().__init__(folder, answers={image: image_answer() for image in IMAGES.values()})
        self.draws, self.hides = DRAWS, ()

    def process(self, argv, environment):
        if FRACTAL_SCRIPT in argv:
            argv = [self.draws if one == FRACTAL_SCRIPT else one for one in argv]
        if environment["KHAI_TEST_IMAGE"] in self.hides:
            other = self.folder / "other.pth"
            other.write_text("another file")
            argv = [str(other) if one.endswith(".pth") else one for one in argv]
        return super().process(argv, environment)


class Model:
    """The site's folder of model files, into which one small model is downloaded."""

    def __init__(self, folder):
        self.folder, self.asked = folder / "small", []

    def ensure(self, uri, progress):
        self.asked.append(uri)
        self.folder.mkdir(exist_ok=True)
        (self.folder / "model.pth").write_bytes(WEIGHTS)
        return SimpleNamespace(folder=self.folder, files=({"path": "model.pth", "sha256": SHA256},))


def machine(**options):
    made = cv_machine("w1", RTX, **options)
    made.runtime = SmokeImages
    return made


@pytest.fixture
def smoke(cv_site):
    """Makes a site and its smoke tests."""

    def make(*machines, **options):
        bench = cv_site(*(machines or (machine(),)), **options)
        return bench, site_tests(bench)

    return make


def site_tests(bench):
    folder = bench.folder / "runs"
    return SmokeTests(bench.engine, bench.containers, bench.objects, IMAGES, Model(bench.models), folder)


def run(tests, **options):
    """One whole test."""
    test = tests.create("w1", tests.download("ngc://org/small:1"), **options)
    return test, tests.carry_out(test)


@all_ways
def test_a_worker_that_is_fine_passes(smoke, storage):
    bench, tests = smoke(machine(shared=not storage), storage=storage)
    test, found = run(tests)

    assert tests.model_files.asked == ["ngc://org/small:1"]
    assert (found.worker_id, found.way) == ("w1", {False: "folders", True: "storage"}.get(storage, "channel"))
    assert found.model_files == {str(bench.models / "small" / "model.pth"): SHA256}
    assert found.images == tuple(IMAGES)
    assert found.picture.read_bytes() == PICTURE and found.picture.is_relative_to(bench.folder / "runs")
    assert (found.picture_bytes, found.picture_sha256) == (len(PICTURE), hashlib.sha256(PICTURE).hexdigest())

    docker = bench.docker()
    assert docker.open_containers() == []
    gpus = {profile.image: profile.resources.gpu_devices for profile in docker.profiles.values()}
    assert set(gpus) == set(IMAGES.values())
    with_gpu = [profile.image for profile in docker.profiles.values() if profile.resources.gpu_devices]
    assert with_gpu == [IMAGES["pytorch"]]  # only the step that draws gets one
    assert tests.engine.status(test.run_id)["state"] == "ended"


def test_the_caller_hears_of_every_step_once(smoke):
    _, tests = smoke()
    test, _ = run(tests)
    news = tests.news(test)
    assert "render has ended well" in news and "check has ended well" in news
    assert {f"look-{image} has ended well" for image in IMAGES} <= set(news)
    assert f"render printed 'drawn on {RTX}'" in news
    assert tests.news(test) == []


def test_a_test_can_ask_for_the_object_storage_on_a_worker_that_shares_the_folders(smoke):
    """The worker asks the gateway to sign its URLs, as it does for a site with a bucket."""
    bench, tests = smoke(storage=True)
    _, found = run(tests, storage_url=f"{STORAGE_URL}smoke/")
    assert found.way == "storage"
    assert any(url.startswith(f"{STORAGE_URL}smoke/") for url in bench.bucket.uploaded)
    assert any(url.startswith(f"{STORAGE_URL}smoke/") for url in bench.bucket.fetched)

    assert run(tests)[1].way == "folders"  # it was only for that test


def failing(tests, **options):
    with pytest.raises(ProviderError) as failed:
        run(tests, **options)
    return failed.value


def test_a_gpu_program_that_fails_fails_the_test(smoke):
    bench, tests = smoke()
    bench.docker().draws = "import sys; sys.exit('CUDA is not available in this container')"
    error = failing(tests)
    assert (error.code, error.info.details["step"]) == ("gpu_smoke_failed", "render")
    assert error.info.details["cause"] == "program_error"
    assert "CUDA is not available" in error.info.message
    assert bench.docker().open_containers() == []
    draws = [argv for argv in bench.docker().started() if FRACTAL_SCRIPT in argv]
    assert len(draws) == 1  # nothing is tried twice


def test_an_image_that_reads_another_file_fails_the_test(smoke):
    bench, tests = smoke()
    bench.docker().hides = (IMAGES["deploy"],)
    error = failing(tests)
    assert (error.code, error.info.details["image"]) == ("gpu_smoke_checksum_mismatch", "deploy")


def test_an_image_that_is_none_of_khai_fails_the_test(smoke):
    bench, tests = smoke()
    bench.docker().answers[IMAGES["deploy"]] = {"hello": "world"}
    error = failing(tests)
    assert (error.code, error.info.details["image"]) == ("gpu_smoke_wrong_image", "deploy")


def test_an_image_that_cannot_be_pulled_fails_the_test(smoke):
    bench, tests = smoke()
    docker, image = bench.docker(), IMAGES["data_services"]
    docker.images.discard(image)
    docker.registry[image] = ProviderError("image_pull_failed", "The registry says no")
    error = failing(tests)
    assert (error.code, error.info.details["step"]) == ("gpu_smoke_failed", "look-data_services")
    assert error.info.details["cause"] == "image_pull_failed"


def waiting(bench, tests):
    """A test in the middle of its GPU program, on a thread of its own, and how it has ended."""
    bench.docker().draws = "import time; print('starts', flush=True); time.sleep(600)"
    test, ends = tests.create("w1", tests.download("ngc://org/small:1")), []

    def carry_out():
        try:
            ends.append(tests.carry_out(test))
        except ProviderError as error:
            ends.append(error)

    thread = threading.Thread(target=carry_out)
    thread.start()
    until(lambda: any(FRACTAL_SCRIPT in argv for argv in bench.docker().started()), "the GPU program runs")
    return test, thread, ends


def test_a_test_that_is_cancelled_ends_when_its_containers_have_stopped(smoke):
    bench, tests = smoke()
    test, thread, ends = waiting(bench, tests)
    tests.cancel(test)
    thread.join(20)
    assert not thread.is_alive()
    [error] = ends
    assert error.code == "gpu_smoke_stopped"
    assert bench.docker().open_containers() == []


def test_a_test_that_a_gateway_has_left_is_stopped_by_the_next_one(smoke):
    """Nobody waits for it any more, but it would keep its GPU."""
    bench, tests = smoke()
    test, thread, _ = waiting(bench, tests)
    bench.restart()
    thread.join(20)
    assert bench.docker().open_containers()

    again = site_tests(bench)
    again.start()
    until(lambda: not bench.docker().open_containers(), "the containers have stopped")
    again.stop(5)
    assert again.engine.status(test.run_id)["state"] in ("ended", "cancelled")


def test_a_site_without_a_folder_for_model_files_is_refused(smoke):
    _, tests = smoke()
    tests.model_files = None
    with pytest.raises(CapabilityError) as refused:
        tests.download("ngc://org/small:1")
    assert refused.value.code == "gpu_smoke_no_model_store"


def test_its_runs_belong_to_no_plan(smoke):
    bench, tests = smoke()
    first, second = run(tests)[0], run(tests)[0]
    assert [one.run_id for one in bench.store.runs(PLAN_ID)] == [first.run_id, second.run_id]
    shutil.rmtree(bench.folder / "runs" / first.run_id)
    assert json.dumps(bench.engine.status(second.run_id))
