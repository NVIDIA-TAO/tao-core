# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gear sessions' execution config (``cv/loop/session.py``): images and routing, the injected
compute, opening a session's containers, and releasing a plan's compute Projects when its session
ends."""

import asyncio
import errno
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from describe_fixtures import declarations as fixture_declarations

import khai.harness.cv.sessions.sessions as sessions_module
from khai.core.contracts.compute_projects import ProjectKey, ProjectState
from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import JobState, Stage, execution_project_id
from khai.core.cv.vocab import RunState
from khai.core.cv.workflows.declarations import install
from khai.core.errors import ProviderError, ValidationError
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings, run_action_async
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop import session
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.session import GearExecution, SessionConfig, work_root_owner
from khai.harness.cv.offers.offers import Offers
from khai.harness.cv.offers.store import DescribeStore, digest_of
from khai.harness.cv.sessions import driver
from khai.harness.cv.sessions.driver import _recover
from khai.harness.cv.sessions.records import (
    RESUME_DECISION,
    RETRY_ON_RESUME,
    SessionRecords,
    SessionState,
)
from khai.harness.cv.sessions.sessions import GearSessions, _preparation_phase
from khai.harness.cv.site import placement, warm
from khai.harness.cv.site.site import ExecutionSite, budget_site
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
                "gears": {"data": {"root": "gears", **data_gear}},
                "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
            }
        )
    )
    return path


def load_error(root: Path, data_gear: dict) -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        SessionConfig.load(write_config(root, data_gear))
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
    return mock.patch("khai.harness.cv.loop.session.ExecutionSite", wraps=ExecutionSite)


def describe_store(root: Path) -> None:
    """Fill ``root``'s describe store with the fixture documents of the configured images, as the
    worker check or a describing action's fetch would."""
    store = DescribeStore(root / "gears" / "compute")
    for name in ("pytorch", "data_services"):
        document = json.loads((DESCRIBE_FIXTURES / f"{name}.json").read_text())
        store.save(digest_of(COMPUTE["images"][name]), document)


def test_the_compute_backend_reads_its_images_and_routing(tmp_path):
    section = {**COMPUTE, "operation_images": {"probe": "data_services"}}
    config = SessionConfig.load(write_config(tmp_path, {"execution": section, "gpus": 1}))
    owner = work_root_owner(tmp_path / "gears" / "compute")
    assert config.gpus == 1
    assert config.gear_execution == GearExecution(
        {"pytorch": PYTORCH, "data_services": DATA_SERVICES},
        "pytorch",
        {"probe": "data_services"},
        owner_user=owner,
        root=tmp_path / "gears" / "compute",
    )
    # the Jobs default to the work root's owner as the container user, Docker's /dev/shm
    assert config.gear_execution.docker_options() == {"init": True, "user": owner}


def test_the_execution_names_several_labelled_workers_and_where_each_image_runs(tmp_path):
    section = {
        **COMPUTE,
        "workers": [{"id": "trainer", "labels": {"role": "train"}}, {"id": "dgx", "labels": {"device": "dgx-h100"}}],
        "placement": {"data_services": {"device": "dgx-h100"}},
    }
    execution = SessionConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert [(worker.id, dict(worker.labels)) for worker in execution.workers] == [
        ("trainer", {"role": "train"}),
        ("dgx", {"device": "dgx-h100"}),
    ]
    assert placement.workers_of(execution, "data_services") == ("dgx",)
    assert placement.workers_of(execution, "pytorch") == ("trainer", "dgx")  # no labels: any worker
    assert placement.images_on(execution, "trainer") == ("pytorch",)
    unplaceable = {**section, "placement": {"pytorch": {"gpu": "b200"}}}
    assert load_error(tmp_path, {"execution": unplaceable}).code == "invalid_config"


def test_the_execution_names_the_worker_and_the_containers_user_and_shm(tmp_path):
    section = {**COMPUTE, "worker_id": "worker-1", "container_user": "1003:984", "shm_size": "16g"}
    execution = SessionConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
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
        ({**COMPUTE, "operation_images": {"NotAn-Operation": "pytorch"}}, "operation_images"),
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


def test_an_override_that_breaks_no_tie_is_refused_once_the_images_are_described(tmp_path):
    """``probe`` is offered by the data image only: the documents route it, an override is noise."""
    describe_store(tmp_path)
    root = tmp_path / "gears" / "compute"
    execution = GearExecution(COMPUTE["images"], "pytorch", {"probe": "data_services"}, root=root)
    with pytest.raises(ValidationError) as raised:
        Offers.configured(execution)
    untied = raised.value.info.details["untied"]
    assert list(untied) == ["probe"] and list(untied["probe"]["offered_by"]) == ["data_services"]
    tied = GearExecution(COMPUTE["images"], "pytorch", {"decide": "data_services"}, root=root)
    assert Offers.configured(tied).routing.operation_images == {"decide": "data_services"}  # both answer decide


def test_the_actions_hand_the_injected_compute_the_configured_images(
    tmp_path, restored_declarations
):
    config = write_config(tmp_path, {"execution": COMPUTE})
    describe_store(tmp_path)  # a described store: catalog fetches no describe documents
    compute = FakeCompute()
    with built_sites() as built:
        run_action(config, "s1", "catalog", {}, compute=compute)
    (site,) = [call.kwargs for call in built.call_args_list]
    assert site["compute"] is compute
    assert dict(site["execution"].images) == COMPUTE["images"]
    assert site["execution"].transfers_url is None


def test_the_free_space_a_workers_disk_needs_is_200_gb_unless_the_execution_says(tmp_path):
    execution = SessionConfig.load(write_config(tmp_path, {"execution": COMPUTE})).gear_execution
    assert execution.min_free_gb == 200
    section = {**COMPUTE, "min_free_gb": 50.5}
    execution = SessionConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.min_free_gb == 50.5
    for value in (-1, "200"):
        error = load_error(tmp_path, {"execution": {**COMPUTE, "min_free_gb": value}})
        assert any("min_free_gb" in issue for issue in error.info.details["issues"]), value


def test_the_execution_may_name_an_s3_location_for_the_transfers_check(tmp_path):
    section = {**COMPUTE, "transfers_url": "s3://khai-bucket/transfers/"}
    execution = SessionConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.transfers_url == "s3://khai-bucket/transfers/"
    for url in ("s3://khai-bucket/transfers", "ftp://host/bucket/", "s3://user@host/bucket/"):
        error = load_error(tmp_path, {"execution": {**COMPUTE, "transfers_url": url}})
        assert any("transfers_url" in issue for issue in error.info.details["issues"]), url


def test_the_actions_refuse_a_compute_config_without_a_backend(tmp_path):
    config = write_config(tmp_path, {"execution": COMPUTE})
    with pytest.raises(ValidationError) as raised:
        run_action(config, "s1", "catalog", {})
    assert raised.value.code == "compute_backend_unavailable"


def test_the_tools_pass_their_compute_backend_to_the_actions(tmp_path, restored_declarations):
    compute = FakeCompute()
    config = write_config(tmp_path, {"execution": COMPUTE})
    describe_store(tmp_path)
    settings = KhaiCvToolSettings(config_path=config, compute=compute)
    with built_sites() as built:
        asyncio.run(run_action_async(settings, "s1", "catalog", {}))
    assert built.call_args.kwargs["compute"] is compute


def write_site_values(root: Path, data_gear: dict) -> None:
    """Give ``root``'s site file (``write_config``'s) this machine's ``gears.data`` values."""
    site = json.loads((root / "site.json").read_text())
    (root / "site.json").write_text(json.dumps({**site, "gears": {"data": data_gear}}))


def test_a_data_gear_section_warns_once_per_file(tmp_path, caplog):
    """The old ``data_gear`` key still reads, with one ``site.deprecated_key`` warning per file."""
    session._deprecated_files_warned.clear()
    path = write_config(tmp_path, {"execution": COMPUTE})
    raw = json.loads(path.read_text())
    raw["data_gear"] = raw.pop("gears")["data"]
    path.write_text(json.dumps(raw))
    with caplog.at_level(logging.WARNING, logger="khai.harness.cv.loop.session"):
        SessionConfig.load(path)
        SessionConfig.load(path)  # warned already
    (warned,) = [record for record in caplog.records if record.getMessage() == "site.deprecated_key"]
    assert warned.khai_event_fields["key"] == "data_gear"
    assert warned.khai_event_fields["replacement"] == "gears.data"


def test_gears_data_warns_nothing_and_both_keys_with_equal_values_warn_nothing(tmp_path, caplog):
    session._deprecated_files_warned.clear()
    path = write_config(tmp_path, {"execution": COMPUTE})
    raw = json.loads(path.read_text())
    raw["data_gear"] = dict(raw["gears"]["data"])  # both keys, equal values
    path.write_text(json.dumps(raw))
    with caplog.at_level(logging.WARNING, logger="khai.harness.cv.loop.session"):
        SessionConfig.load(path)
    assert not [record for record in caplog.records if record.getMessage() == "site.deprecated_key"]

    session._deprecated_files_warned.clear()
    caplog.clear()
    site = json.loads((tmp_path / "site.json").read_text())
    (tmp_path / "site.json").write_text(
        json.dumps({**site, "data_gear": {"gpus": 2}, "gears": {"data": {"gpus": 2}}})
    )
    with caplog.at_level(logging.WARNING, logger="khai.harness.cv.loop.session"):
        SessionConfig.load(path)
    assert not [record for record in caplog.records if record.getMessage() == "site.deprecated_key"]


def test_the_relative_paths_resolve_against_the_folder_given(tmp_path):
    config_folder, work = tmp_path / "config", tmp_path / "work"
    config_folder.mkdir(), work.mkdir()
    path = write_config(config_folder, {"execution": COMPUTE})
    config = SessionConfig.load(path, work)
    assert (config.db, config.site) == (work / "state" / "loop.sqlite", work / "site.json")
    assert config.gear_execution.root == work / "gears" / "compute"
    assert SessionConfig.load(path).site == config_folder / "site.json"  # default: the file's own folder


def test_the_site_file_sets_this_machines_gear_values(tmp_path):
    path = write_config(tmp_path, {"execution": {**COMPUTE, "shm_size": "8g"}, "gpus": 1})
    values = {
        "worker_id": "worker-2",
        "container_user": "1000:1001",
        "transfers_url": "s3://khai-bucket/transfers/",
        "min_free_gb": 50,
    }
    write_site_values(tmp_path, {"gpus": 4, "execution": values})
    config = SessionConfig.load(path)
    execution = config.gear_execution
    assert config.gpus == 4
    assert (execution.worker_id, execution.container_user, execution.transfers_url) == (
        "worker-2",
        "1000:1001",
        "s3://khai-bucket/transfers/",
    )
    # the config's value where the site has none
    assert (execution.min_free_gb, execution.shm_size) == (50, "8g")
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
        SessionConfig.load(path)
    assert raised.value.code == "invalid_config"
    assert any(issue in item for item in raised.value.info.details["issues"]), raised.value.info.details


def test_the_tools_run_the_actions_on_their_working_folder(tmp_path, restored_declarations):
    config_folder, work = tmp_path / "config", tmp_path / "work"
    config_folder.mkdir(), work.mkdir()
    path = write_config(config_folder, {"execution": COMPUTE})
    write_config(work, {"execution": COMPUTE})  # the site file the working folder holds
    write_site_values(work, {"execution": {"container_user": "1000:1001"}})
    describe_store(work)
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

    def request_issue(self, job):
        return None  # these sessions take any job: their runs are scripted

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
    sessions = EndingGear(ExecutionSite(CvContext(None), tmp_path, backend), "ending_gear")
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

    site = ExecutionSite(CvContext(None), tmp_path, Unreachable())
    site.release("plan-a", SessionState.SUCCEEDED)
    assert "could not release the execution resources of plan plan-a" in caplog.text


class UnsharedSite:
    """A gear site whose worker passes its preflight check (``preflight``: ``checked``) but shares none
    of its folders: ``open`` refuses."""

    def __init__(self, root: Path) -> None:
        self.root, self.opened, self.released, self.checked = root, [], [], []
        self.context, self.model_store, self.providers = CvContext(None), None, None

    def preflight(self, plan_id: str, project_id: str) -> dict:
        self.checked.append((plan_id, project_id))
        return {"worker_id": "gpu-2", "sharing": "mounts"}

    def open(self, plan_id: str, project_id: str) -> None:
        self.opened.append((plan_id, project_id))
        raise ProviderError("worker_files_unshared", "Worker gpu-2 does not share the gear's folders")

    def release(self, plan_id: str, session_state: str) -> None:
        self.released.append((plan_id, session_state))

    def sweep_jobs(self) -> None:
        pass  # the retention sweep: no Job folders to sweep


class OpeningGear(GearSessions):
    def request_issue(self, job):
        return None  # these sessions take any job: their runs are scripted


def test_a_session_opens_its_containers_first_and_a_refusal_fails_it_with_the_reason(tmp_path):
    site = UnsharedSite(tmp_path)
    sessions = OpeningGear(site, "opening_gear")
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
    sessions = OpeningGear(site, "opening_gear")
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    assert wait_ended(sessions, "plan-a.3.data").state == JobState.FAILED  # the site shares no folder
    assert site.bound == {"gear": "opening_gear", "plan_id": "plan-a"}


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
    sessions = OpeningGear(site, "opening_gear")
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    status = wait_ended(sessions, "plan-a.3.data")
    assert (status.state, status.error, status.error_code) == (
        JobState.FAILED,
        FailingPreflightSite.REPORT,
        "worker_preflight_failed",
    )
    assert (site.checked, site.opened) == ([("plan-a", "r3")], [])
    assert site.released == [("plan-a", SessionState.FAILED)]


def test_the_preflight_check_runs_each_time_the_session_starts_or_resumes(tmp_path):
    """A resume (a gateway restart, an answered decision, a resumed plan) checks the worker again."""

    class SharedSite(UnsharedSite):
        def open(self, plan_id: str, project_id: str) -> None:
            self.opened.append((plan_id, project_id))

    site = SharedSite(tmp_path)
    sessions = OpeningGear(site, "opening_gear")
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
    sessions = OpeningGear(site, "opening_gear")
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


class RecoveringRunner:
    """A runner whose run needs recovery; what the session's recovery asks of it."""

    def __init__(self, steps, status="needs_recovery"):
        self.runs = {"run-1": {"status": status, "steps": steps}}
        self.asked = []

    def reattach_step(self, run_id, step):
        self.asked.append(("reattach", step))

    def retry_step(self, run_id, step):
        self.asked.append(("retry", step))


def recovered(steps, status="needs_recovery", retry_code=None):
    """What the session's recovery asks of a run with ``steps``, and whether it recovered it."""
    records = SessionRecords(Path("/nonexistent"), "data")
    runner = RecoveringRunner(steps, status)
    return _recover(records, "job-1", runner, "run-1", retry_code), runner.asked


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


def test_a_step_its_worker_stopped_runs_again_only_once_its_plan_was_resumed():
    """The step a Job its worker stopped on an accounting failure reports does not retry by itself:
    it runs again once the plan resumed."""
    stopped = {
        "status": "failed",
        "attempt": 0,
        "error_detail": {"error_code": "worker_accounting_unavailable"},
    }
    steps = {"baseline": {"status": "completed", "attempt": 0}, "i1_mine": stopped}
    assert recovered(steps) == (False, [])
    assert recovered(steps, retry_code="worker_accounting_unavailable") == (
        True,
        [("retry", "i1_mine")],
    )


def test_a_step_killed_before_job_killed_existed_runs_again_once_its_plan_was_resumed():
    """Recorded as ``op_failed`` with exit code 137, it is a killed Job's step all the same."""
    message = (
        "Job j failed: operation_failed: "
        "Container operation returned a nonzero exit code (exit code 137)"
    )
    killed = {
        "status": "failed",
        "attempt": 0,
        "error_detail": {"error_code": "op_failed", "message": message},
    }
    other = {
        "status": "failed",
        "attempt": 0,
        "error_detail": {"error_code": "op_failed", "message": "exit code 1"},
    }
    steps = {"i4_train": killed, "i4_evaluate": other}
    assert recovered(steps, retry_code="job_killed") == (True, [("retry", "i4_train")])


def test_a_session_its_killed_job_ended_before_job_killed_existed_resumes_with_its_step_retried():
    sessions = GearSessions.__new__(GearSessions)
    sessions.gear = "data"
    error = "Job j failed: operation_failed: Container operation returned a nonzero exit code (exit code 137)"
    records = {"job-1": {"state": SessionState.FAILED, "error_code": "op_failed", "error": error, "spec": {}}}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)
    sessions._drive = lambda job_id: None

    sessions.submit("job-1", {"plan_id": "plan-a", "revision": 1})

    assert records["job-1"] == {
        "state": SessionState.RUNNING, "spec": {}, RETRY_ON_RESUME: "job_killed"
    }


def test_a_session_takes_new_runtime_settings_for_its_steps_still_to_run_and_records_them():
    sessions = GearSessions.__new__(GearSessions)
    sessions.gear = "data"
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
    assert [change["config"] for change in record["runtime_changes"]] == [
        {"dataset": {"train": {"num_workers": 4}}}
    ]
    assert record["state"] == SessionState.FAILED  # resuming it is the plan's resume


@pytest.mark.parametrize(
    "code", ["vlm_rate_limited", "job_killed", "worker_accounting_unavailable"]
)
def test_a_session_a_rate_limit_or_a_killed_job_ended_resumes_with_its_step_retried_once(code):
    sessions = GearSessions.__new__(GearSessions)
    sessions.gear = "data"
    failed = {
        "state": SessionState.FAILED, "error_code": code, "error": "ended", "spec": {}
    }
    records = {"job-1": failed}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)
    driven = []
    sessions._drive = driven.append

    sessions.submit("job-1", {"plan_id": "plan-a", "revision": 1})

    assert driven == ["job-1"]
    assert records["job-1"] == {
        "state": SessionState.RUNNING, "spec": {}, RETRY_ON_RESUME: code
    }


def test_a_session_its_plan_retried_resumes_with_the_resubmitted_request(tmp_path):
    """A retry resets the failed step whatever its error code (a runtime `dataset` error is no
    plan-failing code): submitted again under the plan's new revision, the session resumes with
    that request — the recorded error is kept in history, not replayed. The resubmitted job is
    enriched like a new submission's, so a plan with a GPU-hour budget can start new Jobs: its
    recorded request carries the run's execution budget. And the recorded
    ``prepared`` is dropped: the resubmitted request's checkpoint arrives in catalog-source form
    again, so the files resolve once more (``ensure`` reuses the held release) rather than the
    checkpoint check refusing the source form."""
    sessions = GearSessions.__new__(GearSessions)
    sessions.gear = "data"
    sessions.request_issue = lambda job: None  # the job arrives already a gear request
    resolved = {
        "schema": "model-checkpoint", "sha256": "810ddc85", "uri": "file:///a/810ddc85"
    }
    failed = {
        "state": SessionState.FAILED,
        "error_code": "dataset",
        "error": "the staged dataset is missing files",
        "job": {
            "plan_id": "plan-a",
            "revision": 3,
            "checkpoint": resolved,
            "config": {"weights": "/models/810ddc85"},
        },
        "prepared": {
            "models": {"hf://org/model@main": {"pinned": "main", "folder": "/models"}},
            "checkpoint": resolved,
        },
    }
    records = {"plan-a.3.data": failed}
    sessions._load = lambda job_id: records.get(job_id)
    sessions._save = lambda job_id, record: records.__setitem__(job_id, record)
    driven = []
    sessions._drive = driven.append

    # submitted again unchanged (the stage runner's warm resume): the error stays the record's
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    assert driven == []
    assert records["plan-a.3.data"]["state"] == SessionState.FAILED

    sessions.submit(
        "plan-a.3.data",
        {
            "plan_id": "plan-a",
            "revision": 4,
            "budget": {"gpu_hours": 4},
            "checkpoint": {"file": "model.safetensors", "source": "hf://org/model@main"},
            "config": {"steps": 10},
        },
    )
    assert driven == ["plan-a.3.data"]
    resumed = records["plan-a.3.data"]
    assert resumed["state"] == SessionState.SUBMITTED
    assert resumed["job"]["revision"] == 4
    assert resumed["job"]["execution_budget_seconds"] == 4 * 3600
    assert resumed["job"]["execution_budget_group"] == execution_project_id(4, Stage.RUN)
    site = ExecutionSite(CvContext(None), tmp_path, FakeCompute())
    assert budget_site(site, resumed["job"]).execution_budget_seconds == 4 * 3600
    assert "error" not in resumed and "error_code" not in resumed
    assert "prepared" not in resumed  # the source-form checkpoint resolves again on drive
    assert resumed["job"]["checkpoint"] == {
        "file": "model.safetensors", "source": "hf://org/model@main"
    }


class SharedContainersSite(UnsharedSite):
    """A gear site whose worker passes the preflight check and mounts the site's folders."""

    def open(self, plan_id: str, project_id: str) -> None:
        self.opened.append((plan_id, project_id))


class UnreadableGear(OpeningGear):
    """A gear whose runner cannot read the site's model checkpoint (mode 600: not the gateway's
    uid, not its group)."""

    def _runner(self, job):
        raise PermissionError(errno.EACCES, "Permission denied", "/localhome/models/start.pth")


def test_an_unreadable_site_input_before_the_run_fails_the_session_resumably(tmp_path):
    """Like a failed preflight check: the session record is FAILED with a plan-failing error code,
    so a resumed plan drives it again."""
    site = SharedContainersSite(tmp_path)
    sessions = UnreadableGear(site, "unreadable_gear")
    request = {"plan_id": "plan-a", "revision": 3}
    sessions.submit("plan-a.3.data", request)
    status = wait_ended(sessions, "plan-a.3.data")
    assert (status.state, status.error_code) == (JobState.FAILED, "site_input_unreadable")
    assert "/localhome/models/start.pth" in status.error
    assert "Make it readable by the gateway" in status.error

    sessions.submit("plan-a.3.data", request)  # its plan was resumed: the session is driven again
    assert wait_ended(sessions, "plan-a.3.data").error_code == "site_input_unreadable"
    assert len(site.checked) == 2


def test_a_channel_error_before_the_run_is_not_reclassified(tmp_path):
    """Only a filesystem error names an unreadable input: a ConnectionError (no filename) from
    the compute channel is recorded as before, with no ``site_input_unreadable``."""

    class ChannelDownGear(OpeningGear):
        def _runner(self, job):
            raise ConnectionError("worker channel closed")

    site = SharedContainersSite(tmp_path)
    sessions = ChannelDownGear(site, "channel_down_gear")
    sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
    status = wait_ended(sessions, "plan-a.3.data")
    assert status.state == JobState.FAILED
    assert "worker channel closed" in status.error
    assert getattr(status, "error_code", None) != "site_input_unreadable"


def test_an_os_error_once_the_run_started_is_not_reclassified(tmp_path):
    """Only an OSError before ``run_revision`` means an unreadable site input: one from the run
    itself keeps its own message and no code."""

    class RunStartedGear(OpeningGear):
        def _runner(self, job):
            return None, None

        def spec(self, job, driver):
            return {"schema_version": 1}

        def sources(self, job):
            return None

    site = SharedContainersSite(tmp_path)
    sessions = RunStartedGear(site, "run_started_gear")
    failure = OSError(errno.EIO, "Input/output error", "/localhome/models/start.pth")
    with mock.patch(
        "khai.harness.cv.sessions.driver.run_revision", side_effect=failure
    ):
        sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
        status = wait_ended(sessions, "plan-a.3.data")
    assert status.state == JobState.FAILED
    assert "Input/output error" in status.error
    assert getattr(status, "error_code", None) != "site_input_unreadable"


class StagingGear(GearSessions):
    """A gear whose staging sees the session's cancel first, as staging Jobs do."""

    def request_issue(self, job):
        return None  # these sessions take any job: their runs are scripted

    def _runner(self, job):
        return None, None

    def spec(self, job, driver):
        driver.control.check_cancelled()
        raise AssertionError("a cancelled session stages nothing")


def test_a_session_cancelled_before_its_driver_ran_opens_no_container(tmp_path):
    """Cancelling must not first pull and start a container of every image (or need the worker)."""
    site = UnsharedSite(tmp_path)
    sessions = StagingGear(site, "staging_gear")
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


class WaitingGear(GearSessions):
    """A gear whose driver records each run of the session (``drives``) and leaves it as it was, whose
    run is parked on its ``baseline_check`` step, and whose runner records each decision answer it
    takes (``answers``)."""

    def __init__(self, site) -> None:
        super().__init__(site, "waiting_gear")
        self.drives, self.answers = [], []

    def request_issue(self, job):
        return None

    def _run(self, job_id, record):
        self.drives.append(job_id)
        return dict(record)

    def _run_of(self, record):
        return {"steps": {"baseline_check": {"status": "awaiting_review"}}}

    def _runner(self, job):
        def answer_decision(run_id, step, answer, metadata):
            self.answers.append((step, answer))

        return SimpleNamespace(runner=SimpleNamespace(answer_decision=answer_decision)), None


PARKED_SESSION = {"job": {"plan_id": "plan-a"}, "run_id": "run-a"}


def parked(deadline_in: float = 3600.0) -> dict:
    """A session parked on its run's decision, which is open for ``deadline_in`` seconds more."""
    decision = {
        "step": "baseline_check",
        "point": "next_branch",
        "decision_deadline": time.time() + deadline_in,
    }
    return {**PARKED_SESSION, "state": SessionState.AWAITING_DECISION, "decision": decision}


def test_a_status_read_from_before_the_session_parked_does_not_run_it_again(tmp_path, monkeypatch):
    """A ``status`` read saw the session running, then waited for the worker's GPU usage while the
    session's driver parked it on a decision and ended. The driver the read started then ran the parked
    session again, saved running meanwhile, so the decision's answer was refused (``decision_not_pending``),
    and each such read started the next one. The session now waits for its answer, which runs it."""
    sessions = WaitingGear(UnsharedSite(tmp_path))
    session = parked()
    sessions._save("plan-a.1.data", {**session, "state": SessionState.RUNNING})  # its driver runs it
    # the driver a status read starts, run here
    sessions._drive = lambda job_id: driver.advance(
        sessions._records, sessions._site, job_id, sessions._run
    )

    def usage(site, record):  # meanwhile, its driver parks the session on the decision and ends
        sessions._save("plan-a.1.data", session)
        return 0.0

    with monkeypatch.context() as patch:
        patch.setattr(sessions_module, "execution_usage", usage)
        assert sessions.status("plan-a.1.data").state is JobState.RUNNING  # as the read saw it
    assert sessions.drives == []
    assert sessions.pending_decision("plan-a.1.data") == session["decision"]
    sessions.answer_decision("plan-a.1.data", "baseline_check", {"branch": "data_gear"}, "agent")
    assert sessions.answers == [("baseline_check", {"branch": "data_gear"})]
    assert sessions.drives == ["plan-a.1.data"]


@pytest.mark.parametrize(
    ("state", "deadline_in", "cancel", "driven"),
    [
        (SessionState.SUBMITTED, None, False, True),
        (SessionState.RUNNING, None, False, True),  # after a gateway restart, the next status resumes it
        (SessionState.AWAITING_DECISION, 3600.0, False, False),  # it waits for its answer
        (SessionState.AWAITING_DECISION, -1.0, False, True),  # past its deadline: its run stops unanswered
        (SessionState.AWAITING_DECISION, 3600.0, True, True),  # asked to stop
        (SessionState.SUCCEEDED, None, False, False),
        (SessionState.FAILED, None, False, False),  # only a resume (``submit`` again) runs it again
        (SessionState.CANCELLED, None, False, False),
    ],
)
def test_a_driver_runs_only_a_session_with_work_to_do(tmp_path, state, deadline_in, cancel, driven):
    sessions = WaitingGear(UnsharedSite(tmp_path))
    record = parked(deadline_in) if deadline_in is not None else {**PARKED_SESSION, "state": state}
    sessions._save("plan-a.1.data", record)
    if cancel:
        sessions._records.cancel_marker("plan-a.1.data").touch()
    driver.advance(sessions._records, sessions._site, "plan-a.1.data", sessions._run)
    assert sessions.drives == (["plan-a.1.data"] if driven else [])


BOUND_ID = "siglip2-pas"  # the described model's catalog binding id is its model id
DESCRIBE_FIXTURES = Path(__file__).parent / "fixtures" / "describe"


def bound_config(root: Path) -> Path:
    """``write_config`` with the compute images configured."""
    return write_config(root, {"execution": COMPUTE})


def stub_describe_fetch(monkeypatch, documents: dict[str, str]) -> list:
    """Stub ``ExecutionSite.fetch_describes_for_planning``: record the call and save each named
    fixture document (image key -> ``fixtures/describe`` name) under its configured digest, as
    the real fetch's describe Jobs do. Returns the list of calls."""
    calls = []

    def fetch(site):
        calls.append(site)
        store = DescribeStore(site.execution.root)
        for key, name in documents.items():
            image = site.execution.images.get(key)
            if image is not None:
                document = json.loads((DESCRIBE_FIXTURES / f"{name}.json").read_text())
                store.save(digest_of(image), document)
        return []

    monkeypatch.setattr(ExecutionSite, "fetch_describes_for_planning", fetch)
    return calls


@pytest.fixture
def restored_declarations():
    # a described ``load_site`` installs the documents' gear declarations process-wide
    yield
    install(fixture_declarations())


def test_a_describing_action_describes_the_configured_images_once(
    tmp_path, monkeypatch, restored_declarations
):
    """On a fresh gateway (empty describe store) ``model`` fetches the configured images'
    documents before the site is loaded, and a following ``catalog`` fetches nothing again."""
    config = bound_config(tmp_path)
    calls = stub_describe_fetch(
        monkeypatch, {"pytorch": "pytorch", "data_services": "data_services"}
    )
    row = run_action(config, "s1", "model", {"model_id": BOUND_ID}, compute=FakeCompute())
    assert row["id"] == BOUND_ID
    catalog = run_action(config, "s1", "catalog", {}, compute=FakeCompute())
    assert any(row["id"] == BOUND_ID for row in catalog["models"])
    assert len(calls) == 1


def test_an_action_that_reads_no_site_models_describes_nothing(
    tmp_path, monkeypatch, restored_declarations
):
    """``status`` runs no describe Jobs: the site loads without its bindings while the describe
    store is empty, and no plan asks for one."""
    config = bound_config(tmp_path)
    calls = stub_describe_fetch(
        monkeypatch, {"pytorch": "pytorch", "data_services": "data_services"}
    )
    status = run_action(config, "s1", "status", {}, compute=FakeCompute())
    assert status is not None
    assert calls == []


def test_queue_succeeds_on_an_undescribed_bound_site_without_fetching(
    tmp_path, monkeypatch, restored_declarations
):
    """``queue`` — the plan threads' polled action — answers on a bound site whose images are
    not described yet, fetching nothing."""
    config = bound_config(tmp_path)
    calls = stub_describe_fetch(
        monkeypatch, {"pytorch": "pytorch", "data_services": "data_services"}
    )
    queue = run_action(config, "s1", "queue", {}, compute=FakeCompute())
    assert queue is not None
    assert calls == []


def test_an_image_still_undescribed_after_the_fetch_fails_undescribed_image(
    tmp_path, monkeypatch, restored_declarations
):
    """The fetch ran but stored no document: the action fails ``undescribed_image`` naming the
    configured images the store still lacks."""
    config = bound_config(tmp_path)
    calls = stub_describe_fetch(monkeypatch, {})
    with pytest.raises(ValidationError) as raised:
        run_action(config, "s1", "model", {"model_id": BOUND_ID}, compute=FakeCompute())
    assert raised.value.code == "undescribed_image"
    assert set(raised.value.info.details["images"]) == {"pytorch", "data_services"}
    assert len(calls) == 1


def test_a_describing_action_without_compute_fetches_nothing(
    tmp_path, monkeypatch, restored_declarations
):
    """compute=None: the service has nothing to run ``khai-op describe`` with — ``catalog``
    answers as before (no bindings: an empty model list), fetching nothing. The scripted
    domain: a production one needs compute for its stage ports regardless of describe."""
    config = bound_config(tmp_path)
    raw = json.loads(config.read_text())
    raw["domain"] = "scripted"
    config.write_text(json.dumps(raw))
    calls = stub_describe_fetch(
        monkeypatch, {"pytorch": "pytorch", "data_services": "data_services"}
    )
    catalog = run_action(config, "s1", "catalog", {}, compute=None)
    assert catalog["models"] == []
    assert calls == []


@pytest.fixture
def logged():
    """The harness log records during the test, after the correlation filter (``khai_fields``)."""
    captured: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            captured.append(record)

    handler = Capture(logging.DEBUG)
    handler.addFilter(CorrelationFilter())
    root = logging.getLogger("khai.harness")
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield captured
    root.removeHandler(handler)
    root.setLevel(level)


class RunEndedGear(OpeningGear):
    """A gear whose runner, run spec, sources and run end are scripted: it runs through the
    driver's pre-run phases and ends succeeded at once."""

    def _runner(self, job):
        return None, SimpleNamespace(work=self._site.root / "work")

    def spec(self, job, driver):
        return {"schema_version": 1}

    def sources(self, job):
        return None

    def finished(self, record, bound, run):
        return {**record, "state": SessionState.SUCCEEDED}


def test_a_sessions_pre_run_phases_are_timed_on_its_log(tmp_path, logged):
    """``gear.session_resumed`` names the session and how long each pre-run phase took."""
    site = SharedContainersSite(tmp_path)
    sessions = RunEndedGear(site, "timed_gear")
    run = {"id": "run-1", "status": RunState.SUCCEEDED}
    with mock.patch("khai.harness.cv.sessions.driver.run_revision", return_value=run):
        sessions.submit("plan-a.3.data", {"plan_id": "plan-a", "revision": 3})
        assert wait_ended(sessions, "plan-a.3.data").state == JobState.SUCCEEDED
    (resumed,) = [record for record in logged if record.getMessage() == "gear.session_resumed"]
    fields = resumed.khai_fields
    assert (fields["gear"], fields["job_id"], fields["warm"]) == (
        "timed_gear",
        "plan-a.3.data",
        False,
    )
    for phase in ("opened_ms", "prepared_ms", "runner_ms", "spec_ms"):
        assert isinstance(fields[phase], int) and fields[phase] >= 0, phase


# --- a resume after an answered decision keeps the warm containers


@pytest.fixture
def warm_projects():
    """The warm plan Projects (``warm._WARM``) empty before and after the test."""
    warm._WARM.clear()
    yield warm._WARM
    warm._WARM.clear()


WARM_SCOPE = AccessScope(user_id="worker-user", workspace_id="worker-space")
WARM_TARGET = "gpu-2"


class WarmCompute:
    """A site's ``compute`` (``RegisteredCompute``) and its controller in one: ``call`` runs the
    work on it; the registered worker's ``wait_for_worker`` and the worker's container Projects
    (``projects``: a generation's project id -> its state) answer ``lookup_project`` and
    ``get_project``; ``ready_error`` is what the Projects' lookup raises (a dead channel)."""

    def __init__(self, worker_id: str = WARM_TARGET, instance_id: str = "instance-1") -> None:
        self.registration = WorkerRegistration(
            worker_id=worker_id,
            instance_id=instance_id,
            scope=WARM_SCOPE,
            target_id=WARM_TARGET,
        )
        self.projects: dict[str, ProjectState] = {}
        self.ready_error: Exception | None = None
        self.timings = SimpleNamespace(worker_wait_seconds=0.01)
        self.plugins = {WARM_TARGET: self}
        self.scope = WARM_SCOPE
        self.worker_id = worker_id
        self.listener = self

    def call(self, work, timeout_seconds=None):
        return asyncio.run(work(self))

    async def wait_for_worker(self, worker_id, timeout_seconds):
        return self.registration

    async def lookup_project(self, key):
        if self.ready_error is not None:
            raise self.ready_error
        return key if key.project_id in self.projects else None

    async def get_project(self, handle):
        return SimpleNamespace(state=self.projects[handle.project_id])


class WarmSite(SharedContainersSite):
    """A gear site whose containers stay open between decisions: its ``compute`` answers the
    registered worker and its container Projects' states (``open`` marks each image's first
    generation ready), its ``execution`` the configured images and ``warm_resume_seconds``."""

    def __init__(self, root: Path, warm_resume_seconds: float = 900) -> None:
        super().__init__(root)
        self.compute = WarmCompute()
        self.execution = SimpleNamespace(
            images={"pytorch": PYTORCH}, warm_resume_seconds=warm_resume_seconds
        )

    def preflight(self, plan_id: str, project_id: str) -> dict:
        self.checked.append((plan_id, project_id))
        return {
            "worker_id": self.compute.registration.worker_id,
            "instance_id": self.compute.registration.instance_id,
            "sharing": "mounts",
        }

    def open(self, plan_id: str, project_id: str) -> None:
        self.opened.append((plan_id, project_id))
        for image_key in self.execution.images:
            self.compute.projects[f"{project_id}.{image_key}.1"] = ProjectState.READY

    def project(self, plan_project, image_key):
        return SimpleNamespace(
            key=replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}")
        )


class ParkedRunner:
    """The decision a parked run waits on (``pending_decision``) and the answer it takes."""

    def __init__(self) -> None:
        self.answered = []

    def pending_decision(self, run_id):
        return {
            "step": "step1",
            "point": "after round 1",
            "question": "go on?",
            "answer_schema": {"type": "object"},
        }

    def answer_decision(self, run_id, step, answer, metadata=None):
        self.answered.append((run_id, step, answer, metadata))


class ParkingGear(OpeningGear):
    """A gear whose run parks on a decision once, then ends succeeded: ``runs`` are what the
    session's ``run_revision`` calls return, in order."""

    def __init__(self, site, gear: str, runs: list) -> None:
        super().__init__(site, gear)
        self.runs, self.decision_runner = iter(runs), ParkedRunner()

    def _runner(self, job):
        bound = SimpleNamespace(runner=self.decision_runner)
        return bound, SimpleNamespace(work=self._site.root / "work")

    def spec(self, job, driver):
        return {"schema_version": 1}

    def sources(self, job):
        return None

    def finished(self, record, bound, run):
        return {**record, "state": SessionState.SUCCEEDED}


def parked_then_ended(sessions: ParkingGear, job_id: str, request: dict, monkeypatch) -> JobState:
    """Script ``run_revision``, submit ``request``, wait until the run is parked, answer its
    decision and return the ended session's status."""
    monkeypatch.setattr(
        "khai.harness.cv.sessions.driver.run_revision",
        lambda bound, spec, sources: next(sessions.runs),
    )
    sessions.submit(job_id, request)
    deadline = time.monotonic() + WAIT_SECONDS
    while sessions.pending_decision(job_id) is None:
        assert time.monotonic() < deadline, "the run did not park on its decision"
        time.sleep(0.01)
    sessions.answer_decision(job_id, "step1", {}, "cv-agent")
    return wait_ended(sessions, job_id)


AWAITING = {"id": "run-1", "status": RunState.AWAITING_REVIEW}
ENDED = {"id": "run-1", "status": RunState.SUCCEEDED}
WARM_JOB = "plan-a.3.data"
WARM_REQUEST = {"plan_id": "plan-a", "revision": 3}


def test_a_session_resuming_an_answered_decision_keeps_its_open_containers(
    tmp_path, monkeypatch, logged, warm_projects
):
    """The decision was answered while the containers stayed open: no worker re-check, no
    reopening — the run continues and succeeds."""
    site = WarmSite(tmp_path)
    sessions = ParkingGear(site, "warm_gear", [AWAITING, ENDED])
    status = parked_then_ended(sessions, WARM_JOB, WARM_REQUEST, monkeypatch)
    assert status.state == JobState.SUCCEEDED
    assert site.checked == site.opened == [("plan-a", "r3")]  # once: the start's full path
    events = [record.khai_fields for record in logged if record.getMessage() == "gear.resumed_warm"]
    (resumed,) = events
    assert (resumed["plan_id"], resumed["project_id"], resumed["worker_id"]) == (
        "plan-a",
        "r3",
        WARM_TARGET,
    )
    assert resumed["age_s"] >= 0
    resumed_events = [
        record.khai_fields for record in logged if record.getMessage() == "gear.session_resumed"
    ]
    assert [fields["warm"] for fields in resumed_events] == [False, True]


@pytest.mark.parametrize(
    "case", ["instance", "expired", "not_ready", "check_fails", "disabled", "images"]
)
def test_a_decision_resume_opens_again_when_what_the_first_open_found_changed(
    tmp_path, monkeypatch, warm_projects, case
):
    """No warm resume when the worker restarted, the window passed, a container ended, the check
    cannot run, ``warm_resume_seconds`` is 0 or the configured images changed: the full path."""
    site = WarmSite(tmp_path, warm_resume_seconds=0 if case == "disabled" else 900)
    sessions = ParkingGear(site, "warm_gear", [AWAITING, ENDED])
    monkeypatch.setattr(
        "khai.harness.cv.sessions.driver.run_revision",
        lambda bound, spec, sources: next(sessions.runs),
    )
    sessions.submit(WARM_JOB, WARM_REQUEST)
    deadline = time.monotonic() + WAIT_SECONDS
    while sessions.pending_decision(WARM_JOB) is None:
        assert time.monotonic() < deadline, "the run did not park on its decision"
        time.sleep(0.01)
    if case == "instance":
        site.compute.registration = WorkerRegistration(
            worker_id=WARM_TARGET,
            instance_id="instance-2",
            scope=WARM_SCOPE,
            target_id=WARM_TARGET,
        )
    elif case == "expired":
        monkeypatch.setattr(warm, "_now", lambda: time.monotonic() + 901)
    elif case == "not_ready":
        site.compute.projects["r3.pytorch.1"] = ProjectState.CLOSED
    elif case == "check_fails":
        site.compute.ready_error = ProviderError("worker_connection_unavailable", "down")
    elif case == "images":
        site.execution.images = {"pytorch": PYTORCH, "data_services": DATA_SERVICES}
    sessions.answer_decision(WARM_JOB, "step1", {}, "cv-agent")
    assert wait_ended(sessions, WARM_JOB).state == JobState.SUCCEEDED
    assert site.checked == site.opened == [("plan-a", "r3")] * 2  # the full path again


def test_a_plan_resumed_session_checks_the_worker_again(tmp_path, monkeypatch, warm_projects):
    """A resume after a plan-failing error always takes the full path, a stale ``resume`` marker
    cleared by ``_resume``: no answered decision parked this run."""
    site = WarmSite(tmp_path)
    sessions = UnreadableGear(site, "warm_gear")
    sessions.submit(WARM_JOB, WARM_REQUEST)
    assert wait_ended(sessions, WARM_JOB).error_code == "site_input_unreadable"
    assert warm_projects  # the first open left the containers warm
    failed = sessions._load(WARM_JOB)
    sessions._save(WARM_JOB, {**failed, "resume": RESUME_DECISION})  # a stale marker
    sessions.submit(WARM_JOB, WARM_REQUEST)  # its plan was resumed: the session is driven again
    assert wait_ended(sessions, WARM_JOB).error_code == "site_input_unreadable"
    assert site.checked == site.opened == [("plan-a", "r3")] * 2  # the full path again
    assert sessions._load(WARM_JOB).get("resume") is None


def test_a_decision_resume_after_a_restart_opens_again(tmp_path, monkeypatch, warm_projects):
    """A restarted gateway kept no warm Project: the marked resume takes the full path."""
    site = WarmSite(tmp_path)
    sessions = ParkingGear(site, "warm_gear", [ENDED])
    monkeypatch.setattr(
        "khai.harness.cv.sessions.driver.run_revision",
        lambda bound, spec, sources: next(sessions.runs),
    )
    record = {
        "job": WARM_REQUEST,
        "state": SessionState.RUNNING,
        "resume": RESUME_DECISION,
        "spec": {"schema_version": 1},
        "preflight": {"worker_id": WARM_TARGET, "sharing": "mounts"},
    }
    sessions._save(WARM_JOB, record)
    sessions._drive(WARM_JOB)
    assert wait_ended(sessions, WARM_JOB).state == JobState.SUCCEEDED
    assert site.checked == site.opened == [("plan-a", "r3")]  # the full path


@pytest.mark.parametrize("ends", ["succeeded", "failed", "cancelled"])
def test_an_ended_session_forgets_the_plans_warm_projects(tmp_path, warm_projects, ends):
    """The containers a terminal session released are no resume's warm ones."""
    warm.remember("plan-a", "r3", WARM_TARGET, "instance-1", ("pytorch",), {})
    site = ExecutionSite(CvContext(None), tmp_path, FakeCompute())
    sessions = EndingGear(site, "ending_warm")
    sessions.submit(WARM_JOB, {"plan_id": "plan-a", "ends": ends})
    wait_ended(sessions, WARM_JOB)
    assert ("plan-a", "r3") not in warm_projects


def test_the_containers_stay_warm_for_15_minutes_unless_the_execution_says(tmp_path):
    execution = SessionConfig.load(write_config(tmp_path, {"execution": COMPUTE})).gear_execution
    assert execution.warm_resume_seconds == 900
    section = {**COMPUTE, "warm_resume_seconds": 60.5}
    execution = SessionConfig.load(write_config(tmp_path, {"execution": section})).gear_execution
    assert execution.warm_resume_seconds == 60.5
    for value in (-1, "900"):
        error = load_error(tmp_path, {"execution": {**COMPUTE, "warm_resume_seconds": value}})
        assert any("warm_resume_seconds" in issue for issue in error.info.details["issues"]), value


def test_running_session_reports_saved_active_usage_and_new_sessions_keep_their_allowance(tmp_path):
    sessions = OpeningGear(ExecutionSite(CvContext(None), tmp_path), "budget_gear")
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
    sessions = OpeningGear(ExecutionSite(CvContext(None), tmp_path, compute), "budget_gear")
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


def test_each_image_project_receives_the_same_persisted_session_allowance(tmp_path):
    sessions = OpeningGear(ExecutionSite(CvContext(None), tmp_path), "budget_gear")
    sessions._drive = lambda job_id: None
    sessions.submit("session", {"plan_id": "plan", "revision": 2, "budget": {"gpu_hours": 0.5}})
    site = budget_site(sessions._site, sessions._load("session")["job"])
    key = ProjectKey(
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="target",
        plan_id="plan",
        project_id="r2",
    )
    spec = ContainerSpec(image=PYTORCH, argv=("idle",))
    with mock.patch("khai.harness.cv.site.site.container", return_value=spec):
        profiles = [site.project(key, image) for image in ("pytorch", "data_services")]
    assert [profile.execution_budget_seconds for profile in profiles] == [1800.0, 1800.0]
    assert [profile.execution_budget_group for profile in profiles] == ["r2", "r2"]
