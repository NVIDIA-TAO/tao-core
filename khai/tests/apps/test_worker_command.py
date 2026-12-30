# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker list`` and the ``GET /v1/workers`` that it asks: the workers of the gateway, and which of them
have to be upgraded."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from khai.apps.cli.main import main
from khai.apps.gateway.app import create_app
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration
from khai.core.worker_version import WORKER_SERVICE_VERSION
from test_cli import serve

H200 = "NVIDIA H200"
UPGRADE = "Upgrade the worker service on that machine"


class Listener:
    """A worker listener that already knows its workers."""

    bind_host, bound_port = "127.0.0.1", 1

    def __init__(self, connected=(), outdated=()):
        self.connected, self.outdated = tuple(connected), tuple(outdated)

    async def start(self):
        pass

    async def close(self):
        pass

    def workers(self):
        return self.connected

    def outdated_workers(self):
        return self.outdated


def gpus(*names):
    return tuple(GpuInfo(index=index, name=name, memory_mib=143_771) for index, name in enumerate(names))


def worker(worker_id, *names, **settings):
    scope = AccessScope(user_id="user", workspace_id="workspace")
    return WorkerRegistration(
        worker_id=worker_id, instance_id="1", scope=scope, target_id=f"{worker_id}-host", gpus=gpus(*names),
        **settings,
    )  # fmt: skip


def khai_worker_list(listener, *arguments):
    out, err = io.StringIO(), io.StringIO()
    # A running workspace can publish an address that overrides the test's loopback port.
    with TemporaryDirectory() as home, serve(create_app(service=None, worker_listener=listener)) as port:
        environment = {
            "HOME": home,
            "KHAI_ENV_FILE": str(Path(home) / "absent.env"),
            "KHAI_GATEWAY_PORT": str(port),
        }
        code = main(["worker", "list", *arguments], environment=environment, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_it_shows_every_worker_with_its_gpus_version_and_state():
    listener = Listener(
        [worker("a", H200, H200, sandbox_error=None), worker("no-gpu", sandbox_error="its Docker is too old")],
        [
            OutdatedWorker(worker_id="old", gpus=gpus(H200), service_version="v0.9"),
            OutdatedWorker(worker_id="older"),
        ],
    )
    code, out, err = khai_worker_list(listener)
    assert code == 0
    assert out.splitlines() == [
        "WORKER  GPUS             VERSION  STATE     SANDBOX",
        f"a       2 x NVIDIA H200  {WORKER_SERVICE_VERSION}     ok        yes",
        f"no-gpu  none             {WORKER_SERVICE_VERSION}     ok        no",
        "old     1 x NVIDIA H200  v0.9     outdated  -",
        "older   none             unknown  outdated  -",
    ]
    assert (
        "warning: KHAI cannot use the worker old: it has version v0.9 of the worker service, and this gateway"
        f" needs {WORKER_SERVICE_VERSION}. {UPGRADE}"
    ) in err
    assert "the worker older: it has a worker service from before there were versions" in err
    assert "info: the worker no-gpu runs no scripts of agents: its Docker is too old\n" in err
    assert "worker a:" not in err and "worker a runs" not in err


def test_a_worker_that_is_newer_than_the_gateway_asks_for_a_new_gateway():
    newer = OutdatedWorker(worker_id="new", service_version="v99.0")
    assert "update the gateway" in khai_worker_list(Listener(outdated=[newer]))[2]


def test_json_is_the_answer_of_the_gateway():
    old = OutdatedWorker(worker_id="old", gpus=gpus(H200), service_version="v0.9")
    listener = Listener([worker("a", H200, sandbox_error=None), worker("b", gpu_error="nvidia-smi failed", sandbox_error="why")], [old])
    code, out, err = khai_worker_list(listener, "--json")
    assert (code, err) == (0, "")
    answer = json.loads(out)
    assert answer["service_version"] == WORKER_SERVICE_VERSION
    gpu = {"index": 0, "name": H200, "memory_mib": 143_771}
    assert answer["workers"] == [
        {
            "worker_id": "a", "gpus": [gpu], "version": WORKER_SERVICE_VERSION, "state": "ok",
            "sandbox_error": None,
        },
        {
            "worker_id": "b", "gpus": [], "version": WORKER_SERVICE_VERSION, "state": "ok",
            "sandbox_error": "why", "gpu_error": "nvidia-smi failed",
        },
        {
            "worker_id": "old", "gpus": [gpu], "version": "v0.9", "state": "outdated",
            "problem": old.problem, "advice": old.advice,
        },
    ]  # fmt: skip


def test_without_a_worker_it_says_so():
    code, out, err = khai_worker_list(Listener())
    assert (code, out) == (0, "") and "no worker is registered with the gateway" in err


def test_a_gateway_without_a_listener_has_no_workers_to_show():
    code, out, err = khai_worker_list(None)
    assert (code, out) == (1, "") and "worker_listener_disabled" in err


@pytest.mark.parametrize("arguments", [("token",), ("add", "gpu-1"), ("remove", "gpu-1")])
def test_the_commands_of_the_former_login_are_gone(arguments):
    with pytest.raises(SystemExit):
        main(["worker", *arguments], environment={}, stdout=io.StringIO(), stderr=io.StringIO())
