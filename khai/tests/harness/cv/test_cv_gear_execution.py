# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gear sessions' execution config (``cv/loop/session.py``): images and routing, the injected
``Compute``, and releasing a plan's compute Projects when its session ends."""

import asyncio
import json
import time
from pathlib import Path
from unittest import mock

import pytest

from khai.core.errors import ValidationError
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings, run_action_async
from khai.harness.cv.context import CvContext
from khai.harness.cv.gear_session import GearSessions, GearSite, SessionState
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.session import GearExecution, SessionConfig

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


class FakeSite:
    """A site's Jobs: no Job runs in these tests."""

    def __init__(self, compute: FakeCompute) -> None:
        self.compute = compute


def site_of(compute):
    """Patch the sessions' ComputeSite: the arguments the actions build it with."""
    return mock.patch("khai.harness.cv.loop.session.ComputeSite", side_effect=lambda *args: FakeSite(args[0]))


def test_the_compute_backend_reads_its_images_and_routing(tmp_path):
    section = {**COMPUTE, "operation_images": {"probe": "data_services"}}
    config = SessionConfig.load(write_config(tmp_path, {"execution": section, "gpus": 1}))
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
    with site_of(compute) as built:
        run_action(config, "s1", "catalog", {}, compute=compute)
    ((given, images, _),) = [call.args for call in built.call_args_list]
    assert given is compute
    assert dict(images.images) == COMPUTE["images"]
    assert images.key_for("snapshot") == "pytorch"


def test_the_actions_refuse_a_compute_config_without_a_backend(tmp_path):
    config = write_config(tmp_path, {"execution": COMPUTE})
    with pytest.raises(ValidationError) as raised:
        run_action(config, "s1", "catalog", {})
    assert raised.value.code == "compute_backend_unavailable"


def test_the_tools_pass_their_compute_backend_to_the_actions(tmp_path):
    compute = FakeCompute()
    config = write_config(tmp_path, {"execution": COMPUTE})
    settings = KhaiCvToolSettings(config_path=config, compute=compute)
    with site_of(compute) as built:
        asyncio.run(run_action_async(settings, "s1", "catalog", {}))
    assert built.call_args.args[0] is compute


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
    sessions = EndingGear(GearSite(CvContext(None), tmp_path, FakeSite(backend)))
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

    site = GearSite(CvContext(None), tmp_path, FakeSite(Unreachable()))
    site.release("plan-a", SessionState.SUCCEEDED)
    assert "could not release the execution resources of plan plan-a" in caplog.text
