# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gear sessions' execution config (``cv/site.py``): images and routing, the injected
compute, opening a session's containers, and releasing a plan's compute Projects when its session
ends."""

import asyncio
import json
import logging
import time
from pathlib import Path
from unittest import mock

import pytest
from harness_support import dataset_folder

from khai.core.cv.container import JobState
from khai.core.errors import NotFoundError, ProviderError, ValidationError
from khai.harness.agents.khai_cv_tool import run_action_async
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.cv.context import CvContext
from khai.harness.cv.gear_session import GearSessions, GearSite, SessionState, _preparation_phase
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.records import DEFAULT_OWNER
from khai.harness.cv.loop.session import service_session
from khai.harness.cv.segment_session import SegmentSessions
from khai.harness.cv.site import CvConfig, GearExecution
from khai.harness.logs import FIELDS_ATTRIBUTE, CorrelationFilter

PYTORCH = "registry.example/tao-pytorch@sha256:" + "a" * 64
DATA_SERVICES = "registry.example/tao-data-services@sha256:" + "b" * 64
COMPUTE = {
    "images": {"pytorch": PYTORCH, "data_services": DATA_SERVICES},
    "default_image": "pytorch",
}
WAIT_SECONDS = 5.0


def write_config(root: Path, data_gear: dict) -> Path:
    stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
    (root / "site.json").write_text(json.dumps({"bindings": [], "stores": stores}))
    (root / "scenario.json").write_text(json.dumps({}))
    path = root / "khai-cv.json"
    path.write_text(
        json.dumps(
            {
                "db": "state/loop.sqlite",
                "workspace": "state/work",
                "site": "site.json",
                "domain": "production",
                "data_gear": {"root": "gears", **data_gear},
                "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
            }
        )
    )
    return path


def load_error(root: Path, data_gear: dict) -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        CvConfig.load(write_config(root, data_gear))
    return raised.value


class FakeCompute:
    """The gateway's compute (``RegisteredCompute``): ``call`` runs on this fake controller, which
    records the plans it was asked to close or cancel."""

    def __init__(self) -> None:
        self.closed, self.cancelled = [], []

    def call(self, work):
        return asyncio.run(work(self))

    async def close_plan(self, plan_id: str) -> None:
        self.closed.append(plan_id)

    async def cancel_plan(self, plan_id: str) -> None:
        self.cancelled.append(plan_id)


def built_sites():
    """Record the gear sites the actions build (and build them)."""
    return mock.patch("khai.harness.cv.loop.session.GearSite", wraps=GearSite)


def test_the_compute_backend_reads_its_images_and_routing(tmp_path):
    section = {**COMPUTE, "operation_images": {"probe": "data_services"}}
    config = CvConfig.load(write_config(tmp_path, {"execution": section, "gpus": 1}))
    assert config.gpus == 1
    assert config.gear_execution == GearExecution(
        {"pytorch": PYTORCH, "data_services": DATA_SERVICES},
        "pytorch",
        {"probe": "data_services"},
        root=tmp_path / "gears" / "compute",
    )
    assert config.gear_execution.docker_options() == {"init": True}  # the image's user, Docker's /dev/shm
    assert config.gear_execution.key_for("probe") == "data_services"
    assert config.gear_execution.key_for("train") == "pytorch"


def test_the_execution_names_the_worker_and_the_containers_user_and_shm(tmp_path):
    section = {**COMPUTE, "worker_id": "worker-1", "container_user": "1003:984", "shm_size": "16g"}
    execution = CvConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.worker_id == "worker-1"
    assert execution.docker_options() == {"init": True, "user": "1003:984", "shm_size": "16g"}


@pytest.mark.parametrize("data_gear", [{}, {"khai_op": ["khai-op"], "execution": COMPUTE}])
def test_data_gear_needs_the_compute_execution_and_nothing_local(tmp_path, data_gear):
    error = load_error(tmp_path, data_gear)
    assert error.code == "invalid_config"


@pytest.mark.parametrize(
    ("execution", "issue"),
    [
        (
            {**COMPUTE, "images": {"pytorch": "registry.example/tao-pytorch:khai"}},
            "images/pytorch",
        ),  # unpinned
        ({**COMPUTE, "images": {"PyTorch": PYTORCH}}, "images"),
        ({**COMPUTE, "images": {}}, "images"),
        ({**COMPUTE, "operation_images": {"not_an_operation": "pytorch"}}, "operation_images"),
        ({key: value for key, value in COMPUTE.items() if key != "default_image"}, "default_image"),
        ({**COMPUTE, "khai_op": ["khai-op"]}, "khai_op"),
        ({**COMPUTE, "container_user": "1003:984:1"}, "container_user"),
        ({**COMPUTE, "shm_size": "0"}, "shm_size"),
        ({**COMPUTE, "shm_size": "16 gb"}, "shm_size"),
        ({**COMPUTE, "worker_id": ""}, "worker_id"),
    ],
)
def test_an_invalid_execution_section_is_refused_with_the_field(tmp_path, execution, issue):
    error = load_error(tmp_path, {"execution": execution})
    assert error.code == "invalid_config"
    assert any(issue in item for item in error.info.details["issues"]), error.info.details


@pytest.mark.parametrize(
    "execution",
    [{**COMPUTE, "default_image": "deploy"}, {**COMPUTE, "operation_images": {"compile": "deploy"}}],
)
def test_a_route_to_an_image_not_configured_is_refused(tmp_path, execution):
    error = load_error(tmp_path, {"execution": execution})
    assert error.code == "invalid_config"
    assert list(error.info.details["unknown_images"]) == ["deploy"]


def test_the_default_route_sends_every_operation_to_one_image():
    images = GearExecution({"pytorch": PYTORCH}, "pytorch")
    assert {images.key_for(operation) for operation in ("train", "probe", "compile")} == {"pytorch"}


def test_the_actions_hand_the_injected_compute_the_configured_images(tmp_path):
    config = write_config(tmp_path, {"execution": COMPUTE})
    compute = FakeCompute()
    with built_sites() as built:
        run_action(config, "s1", "catalog", {}, compute=compute)
    (site,) = [call.kwargs for call in built.call_args_list]
    assert site["compute"] is compute
    assert dict(site["execution"].images) == COMPUTE["images"]
    assert site["execution"].key_for("snapshot") == "pytorch"
    assert site["execution"].transfers_url is None


def test_the_free_space_a_workers_disk_needs_is_200_gb_unless_the_execution_says(tmp_path):
    execution = CvConfig.load(write_config(tmp_path, {"execution": COMPUTE})).gear_execution
    assert execution.min_free_gb == 200
    section = {**COMPUTE, "min_free_gb": 50.5}
    execution = CvConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.min_free_gb == 50.5
    for value in (-1, "200"):
        error = load_error(tmp_path, {"execution": {**COMPUTE, "min_free_gb": value}})
        assert any("min_free_gb" in issue for issue in error.info.details["issues"]), value


def test_the_execution_may_name_an_s3_location_for_the_transfers_check(tmp_path):
    section = {**COMPUTE, "transfers_url": "s3://khai-bucket/transfers/"}
    execution = CvConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.transfers_url == "s3://khai-bucket/transfers/"
    for url in ("s3://khai-bucket/transfers", "ftp://host/bucket/", "s3://user@host/bucket/"):
        error = load_error(tmp_path, {"execution": {**COMPUTE, "transfers_url": url}})
        assert any("transfers_url" in issue for issue in error.info.details["issues"]), url


def test_the_actions_refuse_a_compute_config_without_a_backend(tmp_path):
    config = write_config(tmp_path, {"execution": COMPUTE})
    with pytest.raises(ValidationError) as raised:
        run_action(config, "s1", "catalog", {})
    assert raised.value.code == "compute_backend_unavailable"


def test_the_tools_pass_their_compute_backend_to_the_actions(tmp_path):
    compute = FakeCompute()
    config = write_config(tmp_path, {"execution": COMPUTE})
    settings = KhaiCvToolSettings(config_path=config, compute=compute)
    with built_sites() as built:
        asyncio.run(run_action_async(settings, "s1", "catalog", {}))
    assert built.call_args.kwargs["compute"] is compute


def write_site_values(root: Path, data_gear: dict) -> None:
    """Give ``root``'s site file (``write_config``'s) this machine's ``data_gear`` values."""
    site = json.loads((root / "site.json").read_text())
    (root / "site.json").write_text(json.dumps({**site, "data_gear": data_gear}))


def test_the_relative_paths_resolve_against_the_folder_given(tmp_path):
    config_folder, work = tmp_path / "config", tmp_path / "work"
    config_folder.mkdir(), work.mkdir()
    path = write_config(config_folder, {"execution": COMPUTE})
    config = CvConfig.load(path, work)
    assert (config.db, config.site) == (work / "state" / "loop.sqlite", work / "site.json")
    assert config.gear_execution.root == work / "gears" / "compute"
    assert CvConfig.load(path).site == config_folder / "site.json"  # default: the file's own folder


def test_the_site_file_sets_this_machines_gear_values(tmp_path):
    path = write_config(tmp_path, {"execution": {**COMPUTE, "shm_size": "8g"}, "gpus": 1})
    values = {
        "worker_id": "worker-2",
        "container_user": "1000:1001",
        "transfers_url": "s3://khai-bucket/transfers/",
        "min_free_gb": 50,
    }
    write_site_values(tmp_path, {"gpus": 4, "execution": values})
    config = CvConfig.load(path)
    execution = config.gear_execution
    assert config.gpus == 4
    assert (execution.worker_id, execution.container_user, execution.transfers_url) == (
        "worker-2",
        "1000:1001",
        "s3://khai-bucket/transfers/",
    )
    assert (execution.min_free_gb, execution.shm_size) == (
        50,
        "8g",
    )  # the config's value where the site has none
    assert dict(execution.images) == COMPUTE["images"]


@pytest.mark.parametrize(
    ("data_gear", "issue"),
    [
        ({"execution": {"images": {"pytorch": PYTORCH}}}, "images"),
        ({"execution": {"default_image": "data_services"}}, "default_image"),
        ({"root": "elsewhere"}, "root"),
        ({"execution": {"container_user": "1000:1001:1"}}, "container_user"),
        ({"gpus": -1}, "gpus"),
    ],
)
def test_the_site_file_cannot_change_the_images_or_set_invalid_values(tmp_path, data_gear, issue):
    path = write_config(tmp_path, {"execution": COMPUTE})
    write_site_values(tmp_path, data_gear)
    with pytest.raises(ValidationError) as raised:
        CvConfig.load(path)
    assert raised.value.code == "invalid_config"
    assert any(issue in item for item in raised.value.info.details["issues"]), raised.value.info.details


def test_the_tools_run_the_actions_on_their_working_folder(tmp_path):
    config_folder, work = tmp_path / "config", tmp_path / "work"
    config_folder.mkdir(), work.mkdir()
    path = write_config(config_folder, {"execution": COMPUTE})
    write_config(work, {"execution": COMPUTE})  # the site file the working folder holds
    write_site_values(work, {"execution": {"container_user": "1000:1001"}})
    settings = KhaiCvToolSettings(config_path=path, work_dir=work, compute=FakeCompute())
    with built_sites() as built:
        asyncio.run(run_action_async(settings, "s1", "catalog", {}))
    assert built.call_args.kwargs["execution"].container_user == "1000:1001"
    assert (work / "state" / "loop.sqlite").is_file()
    assert not (config_folder / "state").exists()


def test_a_relative_working_folder_is_refused(tmp_path):
    with pytest.raises(ValidationError) as raised:
        KhaiCvToolSettings(config_path=tmp_path / "khai-cv.json", work_dir=Path("work"))
    assert raised.value.code == "invalid_cv_setting"


class EndingGear(GearSessions):
    """A gear whose run ends at once in the state the request names."""

    part = "Ending Gear"
    request_schema = {"type": "object"}

    def _run(self, job_id, record):
        return {**record, "state": record["job"]["ends"]}


@pytest.mark.parametrize(
    ("state", "closed", "cancelled"),
    [
        (SessionState.SUCCEEDED, ["plan-a"], []),
        (SessionState.FAILED, [], ["plan-a"]),
        (SessionState.CANCELLED, [], ["plan-a"]),
    ],
)
def test_an_ended_session_releases_its_plans_resources(tmp_path, state, closed, cancelled):
    backend = FakeCompute()
    sessions = EndingGear(GearSite(CvContext(None), tmp_path, backend))
    job_id = f"plan-a.1.{state}"
    sessions.submit(job_id, {"plan_id": "plan-a", "ends": state})
    deadline = time.monotonic() + WAIT_SECONDS
    while not (sessions.status(job_id).state.terminal and (backend.closed or backend.cancelled)):
        assert time.monotonic() < deadline, "the session did not end and release"
        time.sleep(0.01)
    assert (backend.closed, backend.cancelled) == (closed, cancelled)


def test_a_failed_release_is_logged_and_the_session_keeps_its_outcome(tmp_path, caplog):
    class Unreachable(FakeCompute):
        async def close_plan(self, plan_id: str) -> None:
            raise ConnectionError("worker unreachable")

    site = GearSite(CvContext(None), tmp_path, Unreachable())
    site.release("plan-a", SessionState.SUCCEEDED)
    assert "could not release the execution resources of plan plan-a" in caplog.text


def test_only_a_cancelled_session_that_kept_what_it_completed_has_a_stopped_result(tmp_path):
    """QAA-165: a cancelled session's ``stopped`` record (by default, cancelled with its run's reason; the
    Data Gear adds the result of what its run completed) is what the run bridge reads back through
    ``stopped_result``; ``result`` stays a succeeded session's only."""
    sessions = EndingGear(GearSite(CvContext(None), tmp_path, FakeCompute()))
    run = {"id": "run-a", "status": "cancelled", "reason": "budget_exhausted"}
    stopped = sessions.stopped({"job": {"plan_id": "plan-a"}}, None, run)
    assert (stopped["state"], stopped["error"]) == (SessionState.CANCELLED, "budget_exhausted")
    best = {"status": "cancelled", "metrics": {"miou": 0.5}, "checkpoint": "file:///start.pt"}
    records = {
        "kept": {**stopped, "result": best},
        "plain": stopped,
        "succeeded": {**stopped, "state": SessionState.SUCCEEDED, "result": best},
    }
    for job_id, record in records.items():
        sessions._save(job_id, record)

    assert [sessions.stopped_result(job_id) for job_id in (*records, "unknown")] == [best, None, None, None]
    with pytest.raises(NotFoundError):
        sessions.result("kept")


class UnsharedSite:
    """A gear site whose worker passes its preflight check (``preflight``: ``checked``) but shares none
    of its folders: ``open`` refuses."""

    def __init__(self, root: Path) -> None:
        self.root, self.opened, self.released, self.checked = root, [], [], []
        self.context, self.model_store, self.providers = CvContext(None), None, None
        self.compute = None  # as a site without gear execution: no worker to choose

    def preflight(self, plan_id: str, project_id: str) -> dict:
        self.checked.append((plan_id, project_id))
        return {"worker_id": "gpu-2", "sharing": "mounts"}

    def open(self, plan_id: str, project_id: str) -> None:
        self.opened.append((plan_id, project_id))
        raise ProviderError("worker_files_unshared", "Worker gpu-2 does not share the gear's folders")

    def release(self, plan_id: str, session_state: str) -> None:
        self.released.append((plan_id, session_state))


class OpeningGear(GearSessions):
    part = "Opening Gear"
    request_schema = {"type": "object"}


def test_a_session_opens_its_containers_first_and_a_refusal_fails_it_with_the_reason(tmp_path):
    site = UnsharedSite(tmp_path)
    sessions = OpeningGear(site)
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    deadline = time.monotonic() + WAIT_SECONDS
    while not sessions.status("plan-a.3.data").state.terminal:
        assert time.monotonic() < deadline, "the session did not end"
        time.sleep(0.01)
    status = sessions.status("plan-a.3.data")
    assert (status.state, status.error) == (JobState.FAILED, "Worker gpu-2 does not share the gear's folders")
    assert site.checked == site.opened == [("plan-a", "r3")]
    assert site.released == [("plan-a", SessionState.FAILED)]
    assert sessions.progress("plan-a.3.data")["phase"] == "preparing the model files"  # no longer opening


class BoundSite(UnsharedSite):
    """An ``UnsharedSite`` that keeps the ids bound to the lines logged while it opens the containers: what
    the session's driver thread binds for its steps and Jobs."""

    def open(self, plan_id: str, project_id: str) -> None:
        record = logging.LogRecord("khai.harness.cv", logging.INFO, __file__, 0, "opened", None, None)
        CorrelationFilter().filter(record)
        self.bound = getattr(record, FIELDS_ATTRIBUTE)
        super().open(plan_id, project_id)


def test_the_lines_a_session_logs_name_its_gear_and_plan(tmp_path):
    site = BoundSite(tmp_path)
    sessions = OpeningGear(site)
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    assert wait_ended(sessions, "plan-a.3.data").state == JobState.FAILED  # the site shares no folder
    assert site.bound == {"gear": "Opening Gear", "plan_id": "plan-a"}


class FailingPreflightSite(UnsharedSite):
    """A gear site whose worker fails its preflight check."""

    REPORT = "Worker gpu-2 failed the preflight check, so plan plan-a did not start its gear (1 check failed)"

    def preflight(self, plan_id: str, project_id: str) -> dict:
        self.checked.append((plan_id, project_id))
        raise ProviderError("worker_preflight_failed", self.REPORT)


def wait_ended(sessions: GearSessions, job_id: str):
    deadline = time.monotonic() + WAIT_SECONDS
    while not sessions.status(job_id).state.terminal:
        assert time.monotonic() < deadline, "the session did not end"
        time.sleep(0.01)
    return sessions.status(job_id)


def test_a_failed_preflight_check_fails_the_session_with_its_code_and_opens_no_container(tmp_path):
    site = FailingPreflightSite(tmp_path)
    sessions = OpeningGear(site)
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    status = wait_ended(sessions, "plan-a.3.data")
    assert (status.state, status.error, status.error_code) == (
        JobState.FAILED,
        FailingPreflightSite.REPORT,
        "worker_preflight_failed",
    )
    assert (site.checked, site.opened) == ([("plan-a", "r3")], [])
    assert site.released == [("plan-a", SessionState.FAILED)]


def test_a_dataset_folder_that_is_not_there_fails_the_session_before_anything_runs(tmp_path):
    """No worker check, container, VLM check or download for a dataset folder that is not there: the
    session fails resumable, naming the role, the folder and the cause; resumed once the folder is there,
    it goes on to the worker check. A missing ``if_present`` role is not a failure."""
    site = UnsharedSite(tmp_path)
    sessions = OpeningGear(site)
    pool = tmp_path / "missingpool"
    data = {
        "proxy": {"uri": dataset_folder(tmp_path, "proxy")},
        "mining_pool": {"uri": str(pool)},
        "benchmark": {"uri": str(tmp_path / "benchmark"), "if_present": True},
    }
    request = {"plan_id": "plan-a", "revision": 3, "data": data}
    sessions.submit("plan-a.3.data", request)

    status = wait_ended(sessions, "plan-a.3.data")

    assert (status.state, status.error_code) == (JobState.FAILED, "worker_preflight_failed")
    assert status.error == (
        "Plan plan-a's data failed the preflight check, so its gear cannot run (1 dataset folder):\n"
        f"- The mining_pool dataset folder {pool} does not exist on the gateway's machine. Give the folder"
        " that holds the mining_pool annotations.jsonl and images/\n"
        "Nothing ran. Put the dataset there and resume the plan, or ask for a new plan with the right folder."
    )
    assert (site.checked, site.opened) == ([], [])

    dataset_folder(tmp_path, "missingpool")
    sessions.submit("plan-a.3.data", request)  # its plan resumed
    assert wait_ended(sessions, "plan-a.3.data").error_code == "worker_files_unshared"
    assert site.checked == site.opened == [("plan-a", "r3")]


def test_the_preflight_check_runs_each_time_the_session_starts_or_resumes(tmp_path):
    """A resume (a gateway restart, an answered decision, a resumed plan) checks the worker again."""

    class SharedSite(UnsharedSite):
        def open(self, plan_id: str, project_id: str) -> None:
            self.opened.append((plan_id, project_id))

    site = SharedSite(tmp_path)
    sessions = OpeningGear(site)
    record = {"job": {"plan_id": "plan-a", "revision": 3}, "state": SessionState.SUBMITTED}
    sessions._save("plan-a.3.data", record)
    record = sessions._opened("plan-a.3.data", record)
    assert record["preflight"] == {"worker_id": "gpu-2", "sharing": "mounts"}
    assert "opening" not in record
    sessions._opened("plan-a.3.data", record)  # resumed
    assert site.checked == site.opened == [("plan-a", "r3")] * 2


def test_a_session_checking_its_worker_says_so():
    checking = _preparation_phase({"opening": "worker"})
    assert checking.startswith("checking the worker (its preflight check")
    opening = "opening the gear containers (the worker pulls their images)"
    assert _preparation_phase({"opening": "containers"}) == _preparation_phase({"opening": True}) == opening


class FlakyWorkerSite(UnsharedSite):
    """A gear site whose worker fails its preflight check until ``fixed``; it then shares no folders."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.fixed = False

    def preflight(self, plan_id: str, project_id: str) -> dict:
        self.checked.append((plan_id, project_id))
        if not self.fixed:
            raise ProviderError("worker_preflight_failed", FailingPreflightSite.REPORT)
        return {"worker_id": "gpu-2", "sharing": "mounts"}


def test_a_session_its_failed_preflight_check_ended_resumes_when_submitted_again(tmp_path):
    """Its plan was resumed: the session goes on from where it stopped, checking the worker again."""
    site = FlakyWorkerSite(tmp_path)
    sessions = OpeningGear(site)
    request = {"plan_id": "plan-a", "revision": 3}
    sessions.submit("plan-a.3.data", request)
    assert wait_ended(sessions, "plan-a.3.data").error_code == "worker_preflight_failed"
    sessions.submit("plan-a.3.data", request)  # the worker still fails: it fails again
    assert wait_ended(sessions, "plan-a.3.data").error_code == "worker_preflight_failed"
    assert len(site.checked) == 2

    site.fixed = True
    sessions.submit("plan-a.3.data", request)
    status = wait_ended(sessions, "plan-a.3.data")
    assert (status.error, status.error_code) == (
        "Worker gpu-2 does not share the gear's folders",
        "worker_files_unshared",
    )  # the check passed, so it went on to open the containers
    assert (len(site.checked), site.opened) == (3, [("plan-a", "r3")])
    sessions.submit("plan-a.3.data", request)  # a session that failed for another reason is left alone
    time.sleep(0.05)
    assert len(site.checked) == 3


class StagingGear(GearSessions):
    """A gear whose staging sees the session's cancel first, as staging Jobs do."""

    part = "Staging Gear"
    request_schema = {"type": "object"}

    def _runner(self, job):
        return None, None

    def spec(self, job, bound, providers, control):
        control.check_cancelled()
        raise AssertionError("a cancelled session stages nothing")


def test_a_session_cancelled_before_its_driver_ran_opens_no_container(tmp_path):
    """Cancelling must not first pull and start a container of every image (or need the worker)."""
    site = UnsharedSite(tmp_path)
    sessions = StagingGear(site)
    marker = tmp_path / "sessions" / "staging_gear" / "plan-a.3.data.cancel"
    marker.parent.mkdir(parents=True)
    marker.touch()
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    deadline = time.monotonic() + WAIT_SECONDS
    while not sessions.status("plan-a.3.data").state.terminal:
        assert time.monotonic() < deadline, "the session did not end"
        time.sleep(0.01)
    assert sessions.status("plan-a.3.data").state is JobState.CANCELLED
    assert (site.opened, site.released) == ([], [("plan-a", SessionState.CANCELLED)])


SESSION = {"job": {"plan_id": "plan-a"}, "run_id": "run-a"}


class RunningGear(GearSessions):
    """A gear whose run finished its first step and runs its second again (its first Job was lost
    with its worker), the third still to run."""

    part = "Running Gear"
    request_schema = {"type": "object"}

    def _run_of(self, record):
        graph = [{"id": name, "component": "train"} for name in ("prepare", "i1_train", "i1_mine")]
        steps = {
            "prepare": {"status": "completed", "attempt": 0},
            "i1_train": {"status": "running", "attempt": 1},
            "i1_mine": {"status": "pending", "attempt": 0},
        }
        return {"id": "run-a", "status": "running", "graph": {"steps": graph}, "steps": steps}


def test_a_running_session_shows_each_step_with_its_status_and_attempt(tmp_path):
    """A status view shows that a step finished while the next one runs, and that the running one
    runs again (its attempt), not only how many steps are done."""
    sessions = RunningGear(UnsharedSite(tmp_path))
    sessions._save("plan-a.1.data", {**SESSION, "spec": {}, "state": SessionState.RUNNING})

    progress = sessions.progress("plan-a.1.data")

    assert progress["steps"] == [
        {"step": "prepare", "status": "completed", "attempt": 1},
        {"step": "i1_train", "status": "running", "attempt": 2},
        {"step": "i1_mine", "status": "pending", "attempt": 1},
    ]
    assert (progress["steps_done"], progress["running"], progress["next"]) == (1, ["i1_train"], "i1_mine")


class DrivenGear(GearSessions):
    """A gear whose driver records each run of the session (``drives``) and leaves it as it was."""

    part = "Driven Gear"
    request_schema = {"type": "object"}

    def __init__(self, site) -> None:
        super().__init__(site)
        self.drives = []

    def _run(self, job_id, record):
        self.drives.append(job_id)
        return dict(record)


@pytest.mark.parametrize(
    ("state", "driven"),
    [
        (SessionState.SUBMITTED, True),
        (SessionState.RUNNING, True),  # after a gateway restart, the next status resumes it
        (SessionState.SUCCEEDED, False),
        (SessionState.FAILED, False),  # only a resume (``submit`` again) runs it again
        (SessionState.CANCELLED, False),
    ],
)
def test_a_driver_runs_only_a_session_with_work_to_do(tmp_path, state, driven):
    sessions = DrivenGear(UnsharedSite(tmp_path))
    sessions._save("plan-a.1.data", {"job": {"plan_id": "plan-a"}, "run_id": "run-a", "state": state})
    sessions._advance("plan-a.1.data")
    assert sessions.drives == (["plan-a.1.data"] if driven else [])


class RecoveringRunner:
    """A runner whose run needs recovery with the given step states (``retry_step`` / ``reattach_step``
    record what the session asked)."""

    def __init__(self, steps, status="needs_recovery"):
        self.run = {"status": status, "steps": steps}
        self.asked = []
        self.runs = mock.Mock(get=lambda run_id: self.run)

    def reattach_step(self, run_id, step):
        self.asked.append(("reattach", step))

    def retry_step(self, run_id, step):
        self.asked.append(("retry", step))


def recovered(steps, status="needs_recovery", retry_code=None):
    """What the session's recovery asks of a run with ``steps``, and whether it recovered it."""
    sessions = GearSessions.__new__(GearSessions)
    sessions.part = "Data Gear"
    runner = RecoveringRunner(steps, status)
    return sessions._recover("job-1", runner, "run-1", retry_code), runner.asked


def test_a_step_its_vlm_endpoint_rate_limited_runs_again_only_once_its_plan_was_resumed():
    """The first time it fails the session (the plan waits for its automatic resume); after the
    resume it gets a new attempt, whatever attempt it is on."""
    detail = {"error_code": "vlm_rate_limited", "retryable": True}
    limited = {"status": "failed", "attempt": 4, "error_detail": detail}
    steps = {"baseline": {"status": "completed", "attempt": 0}, "i1_gap": limited}
    assert recovered(steps) == (False, [])
    assert recovered(steps, retry_code="vlm_rate_limited") == (True, [("retry", "i1_gap")])


def test_a_step_its_host_killed_runs_again_only_once_its_plan_was_resumed():
    """A killed Job's step is not retried by itself (the host may still lack the memory): it runs again
    as a new attempt only once the user resumed the plan, and a step that failed otherwise does not."""
    killed = {"status": "failed", "attempt": 0, "error_detail": {"error_code": "job_killed"}}
    other = {"status": "failed", "attempt": 0, "error_detail": {"error_code": "op_failed"}}
    steps = {"baseline": {"status": "completed", "attempt": 0}, "i4_train": killed, "i4_evaluate": other}
    assert recovered(steps) == (False, [])
    assert recovered(steps, retry_code="job_killed") == (True, [("retry", "i4_train")])


def test_a_step_its_worker_stopped_on_an_accounting_failure_runs_again_only_once_its_plan_was_resumed():
    """Its worker stopped every Project (and restarts): the step is not retried by the session itself,
    whose containers are gone; it runs again as a new attempt once the plan resumed (by itself)."""
    detail = {"error_code": "worker_accounting_unavailable"}
    stopped = {"status": "failed", "attempt": 0, "error_detail": detail}
    steps = {"baseline": {"status": "completed", "attempt": 0}, "i4_train": stopped}
    assert recovered(steps) == (False, [])
    assert recovered(steps, retry_code="worker_accounting_unavailable") == (True, [("retry", "i4_train")])


def test_a_step_killed_before_job_killed_existed_runs_again_once_its_plan_was_resumed():
    """Recorded as ``op_failed`` with exit code 137, it is a killed Job's step all the same."""
    message = (
        "Job j failed: operation_failed: Container operation returned a nonzero exit code (exit code 137)"
    )
    killed = {
        "status": "failed", "attempt": 0, "error_detail": {"error_code": "op_failed", "message": message}
    }
    exited = {"error_code": "op_failed", "message": "exit code 1"}
    other = {"status": "failed", "attempt": 0, "error_detail": exited}
    steps = {"i4_train": killed, "i4_evaluate": other}
    assert recovered(steps, retry_code="job_killed") == (True, [("retry", "i4_train")])


def test_a_session_its_killed_job_ended_before_job_killed_existed_resumes_with_its_step_retried():
    sessions = GearSessions.__new__(GearSessions)
    sessions.part = "Data Gear"
    error = "Job j failed: operation_failed: Container operation returned a nonzero exit code (exit code 137)"
    records = {"job-1": {"state": SessionState.FAILED, "error_code": "op_failed", "error": error, "spec": {}}}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)
    sessions._drive = lambda job_id: None

    sessions.submit("job-1", {"plan_id": "plan-a", "revision": 1})

    assert records["job-1"] == {"state": SessionState.RUNNING, "spec": {}, "retry_on_resume": "job_killed"}


def test_a_session_takes_new_runtime_settings_for_its_steps_still_to_run_and_records_them():
    sessions = GearSessions.__new__(GearSessions)
    sessions.part = "Data Gear"
    config = {"dataset": {"train": {"batch_size": 32}}, "inference": {"num_workers": 8}}
    records = {"job-1": {"state": SessionState.FAILED, "error_code": "job_killed", "job": {"config": config}}}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)

    sessions.change_runtime_config("job-1", {"dataset": {"train": {"num_workers": 4}}})

    record = records["job-1"]
    assert record["job"]["config"] == {
        "dataset": {"train": {"batch_size": 32, "num_workers": 4}},
        "inference": {"num_workers": 8},
    }
    changes = [change["config"] for change in record["runtime_changes"]]
    assert changes == [{"dataset": {"train": {"num_workers": 4}}}]
    assert record["state"] == SessionState.FAILED  # resuming it is the plan's resume


@pytest.mark.parametrize("code", ["vlm_rate_limited", "job_killed", "worker_accounting_unavailable"])
def test_a_session_a_rate_limit_or_a_killed_job_ended_resumes_with_its_step_retried_once(code):
    sessions = GearSessions.__new__(GearSessions)
    sessions.part = "Data Gear"
    failed = {"state": SessionState.FAILED, "error_code": code, "error": "ended", "spec": {}}
    records = {"job-1": failed}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)
    driven = []
    sessions._drive = driven.append

    sessions.submit("job-1", {"plan_id": "plan-a", "revision": 1})

    assert driven == ["job-1"]
    assert records["job-1"] == {"state": SessionState.RUNNING, "spec": {}, "retry_on_resume": code}


def lost(attempt):
    return {"status": "failed", "attempt": attempt, "error_detail": {"error_code": "job_execution_uncertain"}}


def test_a_step_its_gateway_interrupted_re_attaches_and_one_its_worker_lost_runs_again():
    """Gateway crash: the interrupted step re-attaches its Job. Worker crash: the lost Job's step gets a
    new attempt, up to three attempts; completed steps are kept."""
    steps = {
        "baseline": {"status": "completed", "attempt": 0},
        "i1_predict": {"status": "uncertain", "attempt": 0},
    }
    assert recovered(steps) == (True, [("reattach", "i1_predict")])
    steps = {"baseline": {"status": "completed", "attempt": 0}, "i1_train": lost(0)}
    assert recovered(steps) == (True, [("retry", "i1_train")])
    assert recovered({"i1_train": lost(1)}) == (True, [("retry", "i1_train")])
    assert recovered({"i1_train": lost(2)}) == (False, [])  # its third attempt was the last


def test_a_failure_of_the_work_itself_or_a_run_that_needs_no_recovery_is_left_as_it_is():
    oom = {"status": "failed", "attempt": 0, "error_detail": {"error_code": "op_failed", "retryable": False}}
    assert recovered({"i1_train": oom}) == (False, [])
    assert recovered({"i1_predict": {"status": "uncertain", "attempt": 0}}, status="failed") == (False, [])


def test_running_session_reports_saved_active_usage_and_new_sessions_keep_their_allowance(tmp_path):
    sessions = OpeningGear(GearSite(CvContext(None), tmp_path))
    sessions._drive = lambda job_id: None
    request = {"plan_id": "plan", "revision": 1, "budget": {"gpu_hours": 2.0}}
    sessions.submit("session", request)
    saved = sessions._load("session")
    assert saved["job"]["execution_budget_seconds"] == 7200.0
    assert saved["job"]["execution_budget_group"] == "r1"
    sessions._save("session", {**saved, "state": SessionState.RUNNING, "gpu_seconds": 3601.0})
    sessions.submit("session", {**request, "budget": {"gpu_hours": 8.0}})
    assert sessions.status("session").gpu_seconds == 3601.0
    assert sessions._load("session")["job"]["execution_budget_seconds"] == 7200.0


def test_session_live_usage_includes_worker_duration_and_waits_for_stop_confirmation(tmp_path):
    class UsageCompute(FakeCompute):
        used = 3601.0
        settled = False

        async def execution_usage(self, plan_id, project_id):
            assert (plan_id, project_id) == ("plan", "r1")
            return self.used

        async def execution_settled(self, plan_id, project_id):
            return self.settled

    compute = UsageCompute()
    sessions = OpeningGear(GearSite(CvContext(None), tmp_path, compute))
    sessions._drive = lambda job_id: None
    sessions.submit("session", {"plan_id": "plan", "revision": 1, "budget": {"gpu_hours": 2.0}})
    record = sessions._load("session")
    assert sessions.status("session").gpu_seconds == 3601.0
    sessions._save("session", {**record, "state": SessionState.CANCELLED, "gpu_seconds": 3601.0})
    assert sessions.status("session").state is JobState.RUNNING
    assert compute.cancelled == ["plan"]
    compute.settled, compute.used = True, 3602.0
    assert sessions.status("session").state is JobState.CANCELLED
    assert sessions.status("session").gpu_seconds == 3602.0


def test_legacy_budget_session_keeps_profile_but_fences_new_jobs(tmp_path):
    from khai.core.errors import ConflictError

    compute = mock.Mock()
    compute.call.return_value = None  # the prospective Job was never accepted
    sessions = OpeningGear(GearSite(CvContext(None), tmp_path, compute))
    site = sessions._budget_site({"budget": {"gpu_hours": 8.0}})
    assert site.execution_budget_seconds is None  # old immutable profile remains replayable
    with pytest.raises(ConflictError, match="saved session predates"):
        site.submit({})
    compute.call.return_value = object()  # an accepted old Job is reattached, never repeated
    site.submit({})


def test_each_image_project_receives_the_same_persisted_session_allowance(tmp_path):
    from khai.core.contracts.compute_projects import ProjectKey
    from khai.core.contracts.jobs import ContainerSpec
    from khai.core.contracts.scope import AccessScope

    sessions = OpeningGear(GearSite(CvContext(None), tmp_path))
    sessions._drive = lambda job_id: None
    sessions.submit("session", {"plan_id": "plan", "revision": 2, "budget": {"gpu_hours": 0.5}})
    site = sessions._budget_site(sessions._load("session")["job"])
    key = ProjectKey(
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="target",
        plan_id="plan",
        project_id="r2",
    )
    container = ContainerSpec(image=PYTORCH, argv=("idle",))
    with mock.patch.object(GearSite, "_container", return_value=container):
        profiles = [site.project(key, image) for image in ("pytorch", "data_services")]
    assert [profile.execution_budget_seconds for profile in profiles] == [1800.0, 1800.0]
    assert [profile.execution_budget_group for profile in profiles] == ["r2", "r2"]


def test_production_plans_run_the_plan_supervisors_segments(tmp_path):
    config = CvConfig.load(write_config(tmp_path, {"execution": COMPUTE}))
    with service_session(config, DEFAULT_OWNER, compute=FakeCompute()) as service:
        assert isinstance(service._ports.segments, SegmentSessions)


# --- the final benchmark's session (``cv/benchmark.py``)

DATA_GEAR_JOB = "plan-a.1.data.data_gear"
SNAPSHOT = {"uri": "file:///cache/benchmark", "sha256": "1" * 64, "schema": "khai.dataset.v1"}
START = {"uri": "file:///cache/start.pth", "sha256": "2" * 64, "schema": "model-checkpoint"}
SCORING = {
    "schema_version": 1,
    "request": {
        "teacher": "teacher-a",
        "metric": "miou",
        "checkpoint": "file:///cache/trained.pth",
        "candidate": {"attempt": 1, "stage": "data"},
        "budget": {"gpu_hours": 0.5},
    },
    "plan_id": "plan-a",
    "revision": 3,
    "data_gear": DATA_GEAR_JOB,
}


def benchmark_sessions(site, spec):
    """Benchmark sessions over a Data Gear session that staged ``spec`` (None: staged nothing)."""
    from khai.harness.cv.benchmark import BenchmarkSessions

    data_gear = OpeningGear(site)
    job = {"plan_id": "plan-a", "revision": 1, "binding": "teacher-a", "config": {"weights": "/models/a"}}
    data_gear._save(DATA_GEAR_JOB, {"job": job, "state": SessionState.SUCCEEDED, "spec": spec})
    return BenchmarkSessions(site, data_gear)


def test_a_benchmark_session_scores_the_snapshot_its_data_gear_held_out_on_its_own_allowance(tmp_path):
    staged = {"datasets": {"benchmark": SNAPSHOT}, "checkpoint": START}
    sessions = benchmark_sessions(GearSite(CvContext(None), tmp_path), staged)
    sessions._drive = lambda job_id: None

    sessions.submit("plan-a.1.benchmark.final_benchmark", SCORING)

    job = sessions._load("plan-a.1.benchmark.final_benchmark")["job"]
    assert (job["benchmark"], job["baseline"], job["winner"]) == (SNAPSHOT, START, "file:///cache/trained.pth")
    assert (job["binding"], job["config"], job["metric"]) == ("teacher-a", {"weights": "/models/a"}, "miou")
    # its own allowance and Project, not the plan's ``r3`` group a budget stop may have used up
    assert (job["execution_budget_seconds"], job["execution_budget_group"]) == (1800.0, "r3-final_benchmark")


@pytest.mark.parametrize(
    ("spec", "code"),
    [(None, "unknown_id"), ({"datasets": {"proxy": SNAPSHOT}, "checkpoint": START}, "dataset")],
)
def test_a_benchmark_session_whose_data_gear_staged_no_benchmark_is_refused(tmp_path, spec, code):
    from khai.core.errors import KhaiError

    sessions = benchmark_sessions(GearSite(CvContext(None), tmp_path), spec)

    with pytest.raises(KhaiError) as refused:
        sessions.submit("plan-a.1.benchmark.final_benchmark", SCORING)
    assert refused.value.code == code
    assert sessions.record("plan-a.1.benchmark.final_benchmark") is None


def test_a_benchmark_session_checks_and_opens_the_final_benchmark_project(tmp_path):
    site = UnsharedSite(tmp_path)
    sessions = benchmark_sessions(site, {"datasets": {"benchmark": SNAPSHOT}, "checkpoint": START})
    sessions._budget_site = lambda job: site  # the stand-in site takes no allowance

    sessions.submit("plan-a.1.benchmark.final_benchmark", SCORING)
    wait_ended(sessions, "plan-a.1.benchmark.final_benchmark")

    assert site.checked == site.opened == [("plan-a", "r3-final_benchmark")]
