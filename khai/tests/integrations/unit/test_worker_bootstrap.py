# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker bootstrap accepts bounded explicit configuration and owns startup cleanup."""

import asyncio
import json
import logging
import ssl
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo
from khai.core.errors import ProviderError, ValidationError
from khai.core.worker_version import WORKER_SERVICE_VERSION
from khai.integrations.compute.target_session import WorkerExchange
from khai.integrations.compute.tls import HostTls
from khai.integrations.compute.workers import bootstrap
from khai.integrations.compute.workers.bootstrap import (
    SCHEMA_VERSION,
    WorkerConfiguration,
    WorkerDocument,
    load_configuration,
    worker_document,
    worker_gpus,
)
from khai.integrations.compute.workers.settings import ignored_settings

GPUS = (GpuInfo(index=0, name="NVIDIA A100 80GB PCIe", memory_mib=81920),)


@pytest.fixture(autouse=True)
def listed_gpus(monkeypatch):
    """A starting worker lists ``GPUS`` (never this machine's: no nvidia-smi runs in a test)."""
    monkeypatch.setattr(bootstrap, "worker_gpus", lambda: (GPUS, None))


@pytest.fixture
def configuration(tmp_path):
    return WorkerConfiguration(
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="target",
        worker_id="worker",
        state_dir=tmp_path / "state",
        docker_endpoint="unix:///var/run/docker.sock",
        host="192.0.2.10",
        host_port=43123,
        allowed_mount_roots=(tmp_path / "target-data",),
        data_dir=tmp_path / "target-data" / "work",
    )


def wire(configuration):
    data = {
        "schema_version": SCHEMA_VERSION,
        "scope": configuration.scope.to_dict(),
        "target_id": configuration.target_id,
        "worker_id": configuration.worker_id,
        "state_dir": str(configuration.state_dir),
        "docker_endpoint": configuration.docker_endpoint,
        "host": configuration.host,
        "host_port": configuration.host_port,
        "allowed_mount_roots": [str(root) for root in configuration.allowed_mount_roots],
    }
    if configuration.data_dir is not None:
        data["data_dir"] = str(configuration.data_dir)
    return data


def test_configuration_load_preserves_explicit_binding_and_defaults(tmp_path, configuration):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(wire(configuration)))
    assert load_configuration(path) == configuration
    assert configuration.finished_plan_retention_seconds == 3 * 24 * 3600
    data = {
        **wire(configuration),
        "max_active_projects": 7,
        "stop_timeout_seconds": 30,
        "finished_plan_retention_seconds": 86400.0,
    }
    path.write_text(json.dumps(data))
    assert load_configuration(path) == replace(
        configuration, max_active_projects=7, stop_timeout_seconds=30, finished_plan_retention_seconds=86400.0
    )
    assert not configuration.state_dir.exists()
    assert all(not root.exists() for root in configuration.allowed_mount_roots)


def test_a_document_written_before_the_data_directory_loads_without_one(tmp_path, configuration):
    """Such a worker keeps running container Jobs; it refuses transfers until data_dir is set."""
    earlier = replace(configuration, data_dir=None)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(wire(earlier)))
    loaded = load_configuration(path)
    assert loaded == earlier
    assert loaded.launch_policy().data_dir is None


def test_configuration_policy_uses_explicit_docker_endpoint_and_unresolved_target_roots(
    configuration, monkeypatch
):
    monkeypatch.setattr(Path, "resolve", lambda *args, **kwargs: pytest.fail("No client lookup"))
    configured = replace(configuration, docker_endpoint="unix:///custom/engine.sock")
    policy = configured.launch_policy()
    assert policy.docker_socket == Path("/custom/engine.sock")
    assert policy.allowed_mount_roots == configuration.allowed_mount_roots
    assert policy.data_dir == configuration.data_dir


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 5),
        ("schema_version", True),
        ("schema_version", "1"),
        ("scope", {}),
        ("target_id", ""),
        ("target_id", 1),
        ("target_id", "target\x00"),
        ("state_dir", "relative"),
        ("state_dir", "/"),
        ("state_dir", "/tmp/../state"),
        ("worker_id", ""),
        ("worker_id", "worker\x00"),
        ("host", "0.0.0.0"),
        ("host", "224.0.0.1"),
        ("host", "hostname.example"),
        ("host", 123),
        ("host_port", True),
        ("host_port", 0),
        ("host_port", 65536),
        ("host_port", "43123"),
        ("server_hostname", ""),
        ("server_hostname", "bad\nhost"),
        ("ca_file", "relative"),
        ("ca_file", "/"),
        ("ca_file", 123),
        ("host_tls", "yes"),
        ("host_tls", {"other": 1}),
        ("host_tls", {"ca_file": "relative.pem"}),
        ("host_tls", {"ca_file": "/private/../host-ca.pem"}),
        ("host_tls", {"name": "two words"}),
        ("socket_path", "/tmp/worker.sock"),
        ("tcp_port", 43123),
        ("heartbeat_interval_seconds", 0),
        ("heartbeat_interval_seconds", True),
        ("connect_timeout_seconds", float("inf")),
        ("reconnect_delay_seconds", -1),
        ("max_reconnect_attempts", 0),
        ("max_reconnect_attempts", 5),
        ("expected_host_timeout_seconds", 0),
        ("expected_host_timeout_seconds", True),
        ("reconnect_margin_seconds", 0),
        ("reconnect_margin_seconds", float("inf")),
        ("max_reconnect_attempts", 101),
        ("max_reconnect_attempts", True),
        ("docker_endpoint", "tcp://localhost:2375"),
        ("docker_endpoint", "https://host:2376"),
        ("docker_endpoint", "unix://host/docker.sock"),
        ("docker_endpoint", "unix:///"),
        ("docker_endpoint", "unix:///docker.sock?extra=yes"),
        ("docker_endpoint", "unix:///docker.sock#frag"),
        ("docker_endpoint", "unix:///docker\nsocket"),
        ("max_active_projects", 0),
        ("max_active_projects", True),
        ("max_active_projects", 1001),
        ("stop_timeout_seconds", 0),
        ("stop_timeout_seconds", 301),
        ("stop_timeout_seconds", 1.5),
        ("finished_plan_retention_seconds", 60.0),
        ("finished_plan_retention_seconds", 1e12),
        ("finished_plan_retention_seconds", True),
        ("unexpected", "unsupported"),
        ("image", "should-be-in-project-request"),
        ("allowed_mount_roots", "/data"),
        ("allowed_mount_roots", ["/"]),
        ("allowed_mount_roots", ["relative"]),
        ("allowed_mount_roots", ["/data/../private"]),
        ("allowed_mount_roots", [None]),
        ("allowed_mount_roots", ["/data", "/data"]),
        ("data_dir", "relative"),
        ("data_dir", "/elsewhere/work"),
        ("data_dir", "/tmp/../work"),
        ("data_dir", 7),
    ],
)
def test_invalid_or_ambiguous_configuration_is_rejected(tmp_path, configuration, field, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**wire(configuration), field: value}))
    with pytest.raises(ValidationError) as error:
        load_configuration(path)
    assert error.value.code == "invalid_worker_configuration"
    assert not configuration.state_dir.exists()


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "scope",
        "target_id",
        "worker_id",
        "state_dir",
        "docker_endpoint",
        "host",
        "host_port",
        "allowed_mount_roots",
    ],
)
def test_required_configuration_fields_cannot_be_omitted(tmp_path, configuration, field):
    data = wire(configuration)
    del data[field]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        load_configuration(path)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"[]",
        b"null",
        b"{bad-json}",
        b"\xff",
        b'{"value":NaN}',
        b"[" * 2000 + b"]" * 2000,
        b" " * 65537,
    ],
)
def test_malformed_nonfinite_deep_or_oversized_json_fails_safely(tmp_path, raw):
    path = tmp_path / "config.json"
    path.write_bytes(raw)
    with pytest.raises(ValidationError) as error:
        load_configuration(path)
    assert error.value.code == "invalid_worker_configuration"


def test_size_limit_is_on_bytes_and_reader_is_bounded(tmp_path, configuration):
    raw = json.dumps(wire(configuration)).encode()
    path = tmp_path / "config.json"
    path.write_bytes(raw + b" " * (65536 - len(raw)))
    assert load_configuration(path) == configuration
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValidationError):
        load_configuration(path)


@pytest.mark.parametrize("nested", [False, True])
def test_duplicate_configuration_keys_are_rejected_at_every_depth(tmp_path, configuration, nested):
    raw = json.dumps(wire(configuration))
    if nested:
        raw = raw.replace('"user_id": "user"', '"user_id": "user", "user_id": "other"')
    else:
        raw = raw[:-1] + ', "target_id": "other"}'
    path = tmp_path / "config.json"
    path.write_text(raw)
    with pytest.raises(ValidationError):
        load_configuration(path)


def test_unreadable_configuration_has_safe_public_error(tmp_path):
    with pytest.raises(ValidationError) as error:
        load_configuration(tmp_path / "private-config-name")
    assert "private-config-name" not in str(error.value)
    assert error.value.__suppress_context__


@pytest.mark.parametrize(
    "change",
    [
        {"scope": {}},
        {"target_id": ""},
        {"state_dir": "relative"},
        {"host": "0.0.0.0"},
        {"host_port": True},
        {"docker_endpoint": "tcp://host:2375"},
        {"max_active_projects": True},
        {"stop_timeout_seconds": 0},
        {"allowed_mount_roots": []},
        {"allowed_mount_roots": ("/data",)},
    ],
)
def test_direct_configuration_construction_has_the_same_validation(configuration, change):
    with pytest.raises(ValidationError):
        replace(configuration, **change)


def test_import_and_configuration_do_not_import_optional_docker_sdk():
    script = """
import builtins
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name == 'docker' or name.startswith('docker.'):
        raise AssertionError('optional Docker SDK imported before service startup')
    return original(name, *args, **kwargs)
builtins.__import__ = checked
import khai.integrations.compute.workers.bootstrap
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_worker_host_must_be_linux_before_runtime_startup(configuration, monkeypatch, platform):
    monkeypatch.setattr(bootstrap.sys, "platform", platform)
    with pytest.raises(ValidationError) as error:
        asyncio.run(bootstrap.run_service(configuration))
    assert error.value.code == "unsupported_worker_os"


def test_service_requires_typed_configuration():
    with pytest.raises(ValidationError):
        asyncio.run(bootstrap.run_service({}))


def test_cancelled_sdk_construction_releases_the_eventual_runtime(configuration, monkeypatch):
    from khai.integrations.compute.workers import docker

    closed = []
    release = threading.Event()

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        class Runtime:
            def __init__(self, endpoint):
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5), "Test did not release the SDK constructor"

            def check_prerequisites(self, devices=()):
                pass

            def close(self):
                closed.append(True)

        monkeypatch.setattr(docker, "DockerRuntime", Runtime)
        task = asyncio.create_task(bootstrap.run_service(configuration))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: None)
    asyncio.run(scenario())
    assert closed == [True]


def test_cancelled_worker_construction_releases_worker_and_runtime(configuration, monkeypatch):
    from khai.integrations.compute.workers import docker, entrypoint

    release = threading.Event()
    calls = []

    class Runtime:
        def __init__(self, endpoint):
            calls.append("runtime")

        def check_prerequisites(self, devices=()):
            pass

        def close(self):
            calls.append("runtime.close")

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        class Worker:
            def __init__(self, **settings):
                self.runtime = settings["runtime"]
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5), "Test did not release the worker constructor"

            async def start(self):
                pytest.fail("Cancelled startup must not start the constructed worker")

            async def shutdown(self):
                calls.append("worker.shutdown")
                self.runtime.close()

        monkeypatch.setattr(entrypoint, "ExecutionWorker", Worker)
        task = asyncio.create_task(bootstrap.run_service(configuration))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: None)
    monkeypatch.setattr(docker, "DockerRuntime", Runtime)
    asyncio.run(scenario())
    assert calls == ["runtime", "worker.shutdown", "runtime.close"]


@pytest.mark.parametrize(
    ("failure_point", "host_tls", "channel", "sandbox_error"),
    [
        (None, None, "plain text", "OpenShell does not answer"),
        (None, HostTls(name="gateway.example.com"), "encrypted", None),
        ("worker_constructor", None, None, None),
        ("worker_start", None, None, None),
        ("connection_constructor", None, None, None),
        ("service_run", None, None, None),
        ("service_close", None, None, None),
    ],
)
def test_service_startup_and_shutdown_release_owned_resources(
    configuration, monkeypatch, caplog, failure_point, host_tls, channel, sandbox_error
):
    configuration = replace(configuration, host_tls=host_tls)
    from khai.integrations.compute import connections
    from khai.integrations.compute.workers import docker, entrypoint, sandboxes, service
    from khai.integrations.compute.workers.transfers import WorkerTransfers
    from khai.integrations.sandbox import openshell

    caplog.set_level(logging.INFO, logger="khai.integrations")
    calls = []

    class Runtime:
        def __init__(self, endpoint):
            assert endpoint == configuration.docker_endpoint
            calls.append("runtime")

        def check_prerequisites(self, devices=()):
            pass

        def info(self):
            return {"ServerVersion": "29.6.2"}

        def close(self):
            calls.append("runtime.close")

    class Worker:
        def __init__(self, **settings):
            calls.append("worker")
            assert settings["scope"] == configuration.scope
            assert settings["target_id"] == configuration.target_id
            assert settings["max_active_projects"] == configuration.max_active_projects
            assert settings["launch_policy"] == configuration.launch_policy()
            assert settings["host_disconnect_timeout_seconds"] == 900
            assert settings["launch_policy"].docker_socket == Path("/var/run/docker.sock")
            assert isinstance(settings["transfers"], WorkerTransfers)
            made = settings["sandboxes"]
            # also when OpenShell does not answer now: an earlier service may have left some
            assert made == ("sandboxes", configuration.state_dir)
            self.transfers = settings["transfers"]
            self.runtime = settings["runtime"]
            if failure_point == "worker_constructor":
                raise ProviderError("startup_failed", "Worker construction failed")

        clock = staticmethod(lambda: 123.0)

        async def record_host_contact(self, observed_at=None):
            calls.append("host.contact")

        async def start(self):
            calls.append("worker.start")
            if failure_point == "worker_start":
                raise ProviderError("startup_failed", "Worker startup failed")

        async def shutdown(self):
            calls.append("worker.shutdown")
            self.runtime.close()

    class Service:
        def __init__(self, worker):
            calls.append("service")
            self.worker = worker

        async def reject(self, request, error):
            raise AssertionError("Startup must not reject a Job")

        async def dispatch(self, request):
            raise AssertionError("Startup must not execute a Project or Job")

        async def run(self, connection, stop):
            calls.append("service.run")
            assert isinstance(connection, Connection)
            assert isinstance(stop, asyncio.Event)
            # Transfer Jobs ask this connection's host for their object URLs, and an operation with
            # credentials for their values.
            assert self.worker.transfers._resolve == connection.resolve_object_url
            assert self.worker.transfers._move_part == connection.move_object_part
            assert self.worker.credentials == connection.resolve_credential
            if failure_point == "service_run":
                raise ProviderError("startup_failed", "Service connection failed")

        async def close(self):
            calls.append("service.close")
            if failure_point == "service_close":
                raise ProviderError("close_failed", "Service close failed")

    class Connection:
        def __init__(self, registration, host, port, **settings):
            calls.append("connection")
            assert registration.worker_id == configuration.worker_id
            assert registration.target_id == configuration.target_id
            assert registration.scope == configuration.scope
            assert registration.instance_id
            assert (registration.gpus, registration.gpu_error) == (GPUS, None)  # what the worker listed
            assert registration.machine_id == "c" * 64  # its machine, for the host to tell its own
            assert registration.sandbox_error == sandbox_error
            assert host == configuration.host
            assert port == configuration.host_port
            assert settings["dispatch"].__self__.__class__ is Service
            assert settings["reject_admission"].__self__.__class__ is Service
            assert settings["on_host_contact"].__self__.__class__ is Worker
            assert settings["contact_clock"]() == 123.0
            assert not ({"ssl_context", "socket_path"} & settings.keys())
            assert "token" not in settings
            assert settings["tls"] is host_tls
            assert (
                settings["expected_host_timeout_seconds"] == configuration.expected_host_timeout_seconds
            )
            assert settings["heartbeat_interval_seconds"] == configuration.heartbeat_interval_seconds
            if failure_point == "connection_constructor":
                raise ProviderError("connection_failed", "Connection construction failed")

        async def resolve_object_url(self, request, *, wait_seconds=120.0):
            raise AssertionError("Startup must not request object URLs")

        async def move_object_part(self, request, *, wait_seconds=600.0):
            raise AssertionError("Startup must not request object URLs")

        async def resolve_credential(self, request, *, wait_seconds=120.0):
            raise AssertionError("Startup must not request credentials")

    async def scenario():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: callback())
        monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: True)
        await bootstrap.run_service(configuration)

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: calls.append("docker.group"))
    monkeypatch.setattr(bootstrap, "machine_identity", lambda: "c" * 64)

    async def unavailable(docker_info, *, stop):
        assert docker_info() == {"ServerVersion": "29.6.2"}
        assert "worker.start" in calls and stop.is_set()  # it can be stopped while it waits
        return sandbox_error

    monkeypatch.setattr(sandboxes, "unavailable", unavailable)
    monkeypatch.setattr(openshell, "missing", lambda: None)
    monkeypatch.setattr(sandboxes, "WorkerSandboxes", lambda state_dir: ("sandboxes", state_dir))
    monkeypatch.setattr(docker, "DockerRuntime", Runtime)
    monkeypatch.setattr(entrypoint, "ExecutionWorker", Worker)
    monkeypatch.setattr(service, "WorkerService", Service)
    monkeypatch.setattr(connections, "WorkerConnection", Connection)
    if failure_point:
        with pytest.raises(ProviderError):
            asyncio.run(scenario())
    else:
        asyncio.run(scenario())
    assert calls.count("runtime.close") == 1
    if failure_point != "worker_constructor":
        assert calls.count("worker.shutdown") == 1
    if failure_point in (None, "connection_constructor", "service_run", "service_close"):
        assert calls.count("service.close") == 1
    assert calls[0] == "docker.group"
    if failure_point is None:
        assert calls.index("worker.start") < calls.index("connection") < calls.index("service.run")
        # The system health check logs its own lines, not part of the service's lifecycle.
        lifecycle = [r.getMessage() for r in caplog.records if not r.getMessage().startswith("System health")]
        assert lifecycle == [
            f"Starting worker worker (version {WORKER_SERVICE_VERSION} of the worker service) for target"
            f" target; host 192.0.2.10:43123 ({channel})",
            "Docker ready; required GPU devices: none",
            "Received SIGINT; stopping the worker service",
            "Received SIGTERM; stopping the worker service",
            *([] if sandbox_error else ["This worker runs the scripts of agents in OpenShell sandboxes"]),
            "Worker service stopped",
        ]
    else:
        assert caplog.messages[-1] == "Worker service stopped"


@contextmanager
def unconfigured_logging():
    """Run without root handlers, as in a fresh service process, then restore pytest's own.

    Pytest attaches its capture handlers for the test body, after fixtures run.
    """
    root, package = logging.getLogger(), logging.getLogger("khai.integrations")
    handlers, root_level, package_level = root.handlers[:], root.level, package.level
    root.handlers = []
    try:
        yield
    finally:
        root.handlers = handlers
        root.setLevel(root_level)
        package.setLevel(package_level)


def test_logging_keeps_package_info_and_only_library_warnings(capsys):
    with unconfigured_logging():
        bootstrap.configure_logging()
        logging.getLogger("khai.integrations.compute.workers").info("worker step")
        logging.getLogger("websockets.client").info("library chatter")
        logging.getLogger("websockets.client").warning("library problem")

    assert capsys.readouterr().err == (
        "INFO khai.integrations.compute.workers: worker step\n"
        "WARNING websockets.client: library problem\n"
    )


@pytest.mark.parametrize("primary", [False, True])
def test_docker_group_requires_active_supplementary_or_primary_membership(monkeypatch, primary):
    grp = pytest.importorskip("grp")
    monkeypatch.setattr(grp, "getgrnam", lambda name: SimpleNamespace(gr_gid=987, gr_mem=[]))
    monkeypatch.setattr(bootstrap.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(bootstrap.os, "getegid", lambda: 987 if primary else 1000)
    monkeypatch.setattr(bootstrap.os, "getgroups", lambda: [] if primary else [1000, 987])
    bootstrap.require_docker_group()


@pytest.mark.parametrize("condition", ["missing_group", "configured_inactive", "root"])
def test_docker_group_failures_do_not_elevate_or_modify_membership(monkeypatch, condition):
    grp = pytest.importorskip("grp")

    def group(name):
        assert name == "docker"
        if condition == "missing_group":
            raise KeyError(name)
        return SimpleNamespace(gr_gid=987, gr_mem=["user"])

    monkeypatch.setattr(grp, "getgrnam", group)
    monkeypatch.setattr(bootstrap.os, "geteuid", lambda: 0 if condition == "root" else 1000)
    monkeypatch.setattr(bootstrap.os, "getegid", lambda: 1000)
    monkeypatch.setattr(bootstrap.os, "getgroups", lambda: [987] if condition == "root" else [1000])
    with pytest.raises(ValidationError) as error:
        bootstrap.require_docker_group()
    assert error.value.code == "docker_group_required"


def test_required_gpu_configuration_is_explicit_and_round_trips(tmp_path, configuration):
    configured = replace(configuration, required_gpu_devices=("0",))
    data = {**wire(configured), "required_gpu_devices": ["0"]}
    path = tmp_path / "worker.json"
    path.write_text(json.dumps(data))
    assert load_configuration(path) == configured
    for bad in ("all", ["all", "0"], [False], ["0", "0"]):
        path.write_text(json.dumps({**data, "required_gpu_devices": bad}))
        with pytest.raises(ValidationError):
            load_configuration(path)


def test_gpu_prerequisite_failure_precedes_registration_and_closes_runtime(configuration, monkeypatch):
    from khai.integrations.compute.workers import docker

    calls = []

    class Runtime:
        def __init__(self, endpoint):
            calls.append("constructed")

        def check_prerequisites(self, devices):
            assert devices == ("0",)
            raise ProviderError("nvidia_driver_unavailable", "Driver needs remediation")

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: None)
    monkeypatch.setattr(docker, "DockerRuntime", Runtime)
    with pytest.raises(ProviderError) as error:
        asyncio.run(bootstrap.run_service(replace(configuration, required_gpu_devices=("0",))))
    assert error.value.code == "nvidia_driver_unavailable"
    assert calls == ["constructed", "closed"]


def test_required_gpu_list_is_frozen(configuration):
    selectors = ["all"]
    configured = replace(configuration, required_gpu_devices=selectors)
    selectors.append("0")
    assert configured.required_gpu_devices == ("all",)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "192.0.2.10"])
def test_inet_configuration_and_persistent_watchdog_round_trip(tmp_path, configuration, host):
    configured = replace(configuration, host=host, host_disconnect_timeout_seconds=900)
    data = {**wire(configured), "host_disconnect_timeout_seconds": 900}
    path = tmp_path / "worker.json"
    path.write_text(json.dumps(data))
    assert load_configuration(path) == configured
    assert not ({"ca_file", "socket_path", "transport"} & data.keys())


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_watchdog_duration_is_rejected(configuration, timeout):
    with pytest.raises(ValidationError):
        replace(configuration, host_disconnect_timeout_seconds=timeout)


def test_group_failure_prevents_sdk_startup(configuration, monkeypatch):
    from khai.integrations.compute.workers import docker

    def group():
        raise ValidationError("docker_group_required", "Group is inactive")

    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "require_docker_group", group)
    monkeypatch.setattr(docker, "DockerRuntime", lambda _: pytest.fail("Must check group first"))
    with pytest.raises(ValidationError, match="inactive"):
        asyncio.run(bootstrap.run_service(configuration))


# ---- schema 4, the adapters of the versions before, and environment defaulting ---------------

V1_IMAGE = "registry.invalid/cv@sha256:" + "a" * 64


def write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def earlier(configuration, version, **extra):
    """worker.json as a setup of an earlier KHAI wrote it."""
    return {**wire(configuration), "schema_version": version, **extra}


def test_schema_is_version_four(configuration):
    assert SCHEMA_VERSION == 4
    assert wire(configuration)["schema_version"] == 4


@pytest.mark.parametrize(
    "version,extra",
    [
        (3, {"token_file": "/opt/khai-worker/worker-token", "allowed_images": ["registry.invalid/cv"]}),
        (3, {"token_file": "/opt/khai-worker/worker-token"}),
        (2, {}),
        (1, {"allowed_images": [V1_IMAGE]}),
    ],
)
def test_an_earlier_document_loads_without_its_login_and_its_list_of_images(
    tmp_path, configuration, version, extra
):
    document = earlier(configuration, version, **extra)
    assert load_configuration(write(tmp_path / "earlier.json", document)) == configuration


def test_a_version_three_document_keeps_its_encrypted_channel(tmp_path, configuration):
    document = earlier(
        configuration, 3, token_file="/opt/khai-worker/worker-token", agent_sandboxes=True,
        host_tls={"ca_file": "/opt/khai-worker/host-ca.pem", "name": None},
    )  # fmt: skip
    loaded = load_configuration(write(tmp_path / "v3.json", document))
    assert loaded.host_tls == HostTls(ca_file=Path("/opt/khai-worker/host-ca.pem"))


@pytest.mark.parametrize(
    "version,extra",
    [
        (4, {"token_file": "/opt/khai-worker/worker-token"}),
        (4, {"allowed_images": ["registry.invalid/cv"]}),
        (3, {}),  # every version 3 named the file of its token
        (3, {"token_file": "/opt/khai-worker/worker-token", "allowed_images": [1]}),
        (2, {"token_file": "/opt/khai-worker/worker-token"}),
        (2, {"allowed_images": [V1_IMAGE]}),
        (1, {}),
        (1, {"allowed_images": [1]}),
    ],
)
def test_a_document_that_its_version_never_had_is_refused(tmp_path, configuration, version, extra):
    with pytest.raises(ValidationError) as error:
        load_configuration(write(tmp_path / "bad.json", earlier(configuration, version, **extra)))
    assert error.value.code == "invalid_worker_configuration"


@pytest.mark.parametrize("version", [5, 99])
def test_an_unsupported_newer_schema_is_refused(tmp_path, configuration, version):
    document = {**wire(configuration), "schema_version": version}
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "future.json", document))


@pytest.mark.parametrize(
    "version,extra",
    [(2.0, {}), (True, {"allowed_images": [V1_IMAGE]}), (1.0, {"allowed_images": [V1_IMAGE]})],
)
def test_a_schema_version_equal_to_but_not_an_integer_is_refused(
    tmp_path, configuration, version, extra
):
    document = earlier(configuration, version, **extra)
    with pytest.raises(ValidationError) as error:
        load_configuration(write(tmp_path / "loose-version.json", document))
    assert error.value.code == "invalid_worker_configuration"
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "v4.json", {**wire(configuration), "schema_version": 4.0}))


def test_the_document_exposes_typed_fields_and_shares_configuration_defaults(configuration):
    document = WorkerDocument.model_validate(wire(configuration))

    assert document.state_dir == configuration.state_dir
    assert document.allowed_mount_roots == configuration.allowed_mount_roots
    assert document.scope == configuration.scope
    assert document.max_active_projects == WorkerConfiguration.max_active_projects
    assert document.configuration() == configuration


def test_whole_seconds_are_accepted_where_durations_are_fractional(tmp_path, configuration):
    document = {**wire(configuration), "connect_timeout_seconds": 20}
    loaded = load_configuration(write(tmp_path / "whole-seconds.json", document))
    assert loaded == replace(configuration, connect_timeout_seconds=20.0)


ENV = {"KHAI_TARGET_ROOT": "/opt/khai-worker", "KHAI_HOST": "192.0.2.10", "KHAI_HOST_PORT": "2333"}


@pytest.fixture
def cpu_environment(tmp_path):
    return {
        **ENV,
        "KHAI_TARGET_ROOT": str(tmp_path),
        "KHAI_WORKER_RUNTIME": "openshell",
        "KHAI_WORKER_IMAGE": "registry.invalid/cpu@sha256:" + "1" * 64,
        "KHAI_WORKER_TLS_CA": str(tmp_path / "ca.pem"),
        "KHAI_WORKER_TLS_CERT": str(tmp_path / "worker.pem"),
        "KHAI_WORKER_TLS_KEY": str(tmp_path / "worker.key"),
    }


@pytest.fixture
def cpu_configuration(tmp_path, cpu_environment):
    document = worker_document(cpu_environment, hostname="cpu-node")
    return load_configuration(write(tmp_path / "cpu.json", document))


_GPU_MAP = {
    "0": "GPU-11111111-1111-1111-1111-111111111111",
    "2": "GPU-22222222-2222-2222-2222-222222222222",
}
_GPU_IMAGE = "registry.invalid/gpu@sha256:" + "2" * 64
_TARGET_IMAGES = ("registry.invalid/edge@sha256:" + "3" * 64, "registry.invalid/model@sha256:" + "4" * 64)


@pytest.fixture
def gpu_environment(cpu_environment):
    return {
        **cpu_environment,
        "KHAI_WORKER_RUNTIME": "openshell-gpu",
        "KHAI_WORKER_GPU_MAP": json.dumps(_GPU_MAP),
        "KHAI_WORKER_GPU_ROOT": "/srv/scripts",
        "KHAI_WORKER_IMAGES": json.dumps([_GPU_IMAGE]),
        "KHAI_WORKER_MOUNT_ROOTS": json.dumps(["/srv/gear/jobs", "/srv/gear/models"]),
    }


@pytest.fixture
def gpu_configuration(tmp_path, gpu_environment):
    document = worker_document(gpu_environment, hostname="gpu-node")
    return load_configuration(write(tmp_path / "gpu.json", document))


@pytest.fixture
def target_environment(cpu_environment):
    cpu_environment = cpu_environment.copy()
    del cpu_environment["KHAI_WORKER_IMAGE"]
    return {
        **cpu_environment,
        "KHAI_WORKER_RUNTIME": "openshell-target",
        "KHAI_WORKER_IMAGES": json.dumps([_GPU_IMAGE]),
    }


def _ws_environment(environment):
    return {
        **{name: value for name, value in environment.items() if not name.startswith("KHAI_WORKER_TLS_")},
        "KHAI_WORKER_TRANSPORT": "ws",
    }


@pytest.mark.parametrize("profile,shared", [
    ("cpu_environment", False), ("gpu_environment", False), ("target_environment", False),
    ("cpu_environment", True), ("gpu_environment", True),
])
def test_explicit_ws_preserves_profiles_and_separates_journals(tmp_path, request, profile, shared):
    environment = request.getfixturevalue(profile)
    if shared:
        environment["KHAI_WORKER_TARGET_IMAGES"] = json.dumps(_TARGET_IMAGES)
    tls_doc = worker_document(environment, hostname="node")
    tls = load_configuration(write(tmp_path / "tls.json", tls_doc))
    doc = worker_document(_ws_environment(environment), hostname="node")
    assert worker_document(
        {**_ws_environment(environment), "KHAI_WORKER_TRANSPORT": " WS "}, hostname="node",
    ) == doc
    assert doc == {
        **{name: value for name, value in tls_doc.items() if not name.startswith("tls_")},
        "transport": "ws",
    }
    config = load_configuration(write(tmp_path / "worker.json", doc))
    assert config == replace(tls, transport="ws", tls_ca=None, tls_cert=None, tls_key=None)
    assert bootstrap.worker_ssl_context(config) is None
    if config.runtime == "openshell-gpu":
        with pytest.raises(ValidationError, match="GPU roots must exclude state"):
            replace(config, script_root=config.state_dir / "scripts")
    bootstrap._bind_runtime(config)
    assert (config.state_dir / ".khai-runtime-v1").read_bytes() == bootstrap.gpu_runtime_marker(doc)
    bootstrap._bind_runtime(config)
    with pytest.raises(ValidationError, match="separate state"):
        bootstrap._bind_runtime(tls)


def test_missing_or_mixed_transport_settings_do_not_downgrade(tmp_path, cpu_environment):
    plain = _ws_environment(cpu_environment)
    legacy = worker_document(cpu_environment, hostname="node")
    explicit = worker_document({**cpu_environment, "KHAI_WORKER_TRANSPORT": "mtls"}, hostname="node")
    assert load_configuration(write(tmp_path / "mtls.json", explicit)).transport == "mtls"
    assert load_configuration(write(tmp_path / "legacy.json", legacy)).transport == "mtls"
    assert worker_document({**ENV, "KHAI_WORKER_TRANSPORT": "ws"}, hostname="h") == worker_document(
        ENV, hostname="h"
    )
    for invalid in (
        {**ENV, "KHAI_WORKER_TRANSPORT": "mtls"},
        {**cpu_environment, "KHAI_WORKER_TRANSPORT": "ws"},
        {**cpu_environment, "KHAI_WORKER_TRANSPORT": ""},
        {**cpu_environment, "KHAI_WORKER_TRANSPORT": "auto"},
        {key: value for key, value in plain.items() if key != "KHAI_WORKER_TRANSPORT"},
        {**plain, "KHAI_WORKER_TRANSPORT": "mtls"},
        {**plain, "KHAI_WORKER_TLS_CERT": "/srv/client.pem"},
    ):
        with pytest.raises(ValidationError):
            worker_document(invalid, hostname="node")
    doc = worker_document(plain, hostname="node")
    for invalid in (
        {**legacy, "transport": "ws"},
        {**doc, "tls_key": "/key"},
        {**doc, "tls_ca": None},
        {key: value for key, value in doc.items() if key != "transport"},
        {**doc, "transport": "mtls"},
        {**doc, "transport": "auto"},
        {**doc, "transport": None},
    ):
        with pytest.raises(ValidationError):
            load_configuration(write(tmp_path / "invalid.json", invalid))


@pytest.mark.parametrize("devices", [{}, _GPU_MAP])
def test_target_worker_binds_identity_devices_images_and_capacity(tmp_path, target_environment, devices):
    if devices:
        target_environment["KHAI_WORKER_GPU_MAP"] = json.dumps(devices)
    doc = worker_document(target_environment, hostname="target-node")
    assert doc["schema_version"] == 5 and doc["runtime"] == "openshell-target"
    assert doc["max_active_projects"] == 1 + len(devices)
    assert doc["gpu_devices"] == devices
    config = load_configuration(write(tmp_path / "target.json", doc))
    assert config.docker_endpoint is None and config.data_dir is None and not config.forward_job_output
    assert config.readiness_devices == tuple(devices)
    assert config.launch_policy().images == (_GPU_IMAGE,)
    with pytest.raises(TypeError):
        config.gpu_devices["9"] = _GPU_MAP["2"]
    bootstrap._bind_runtime(config)
    marker = config.state_dir / ".khai-runtime-v1"
    assert marker.read_bytes() == bootstrap.gpu_runtime_marker(doc)
    bootstrap._bind_runtime(replace(config, max_active_projects=3))
    for changed in (
        replace(config, gpu_devices={} if devices else _GPU_MAP),
        replace(config, images=("example@sha256:" + "d" * 64,)),
        replace(config, scope=replace(config.scope, user_id="other")),
        replace(config, target_id="other"), replace(config, worker_id="other"),
    ):
        with pytest.raises(ValidationError) as error:
            bootstrap._bind_runtime(changed)
        assert error.value.code == "worker_runtime_mismatch"


@pytest.mark.parametrize("change", [
    {"KHAI_WORKER_GPU_MAP": '{"0":"GPU-partial"}'},
    {"KHAI_WORKER_GPU_MAP": json.dumps({"256": _GPU_MAP["0"]})},
    {"KHAI_WORKER_ID": "Invalid.Host"}, {"KHAI_TARGET_ID": "x" * 65},
    {"KHAI_WORKER_IMAGES": "[]"}, {"KHAI_WORKER_IMAGES": '["model:latest"]'},
    {"KHAI_WORKER_IMAGES": json.dumps([_GPU_IMAGE, _GPU_IMAGE])},
    {"KHAI_WORKER_IMAGE": _GPU_IMAGE}, {"KHAI_WORKER_GPU_ROOT": "/srv/scripts"},
    {"KHAI_WORKER_MOUNT_ROOTS": '["/srv"]'}, {"KHAI_FORWARD_JOB_OUTPUT": "on"},
    {"KHAI_DOCKER_ENDPOINT": "unix:///var/run/docker.sock"}, {"KHAI_WORKER_TLS_KEY": ""},
])
def test_target_worker_settings_fail_closed(target_environment, change):
    with pytest.raises(ValidationError):
        worker_document({**target_environment, **change}, hostname="target-node")


@pytest.mark.parametrize("change", [
    {"script_image": _GPU_IMAGE}, {"script_root": None}, {"mount_roots": []}, {"images": []},
    {"gpu_devices": None}, {"tls_ca": None}, {"forward_job_output": True}, {"schema_version": 4},
])
def test_target_worker_rejects_hand_written_configurations(tmp_path, target_environment, change):
    doc = worker_document(target_environment, hostname="target-node")
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "target.json", {**doc, **change}))


@pytest.mark.parametrize("gpu", [False, True])
def test_target_grant_is_distinct_and_bound_to_worker_state(tmp_path, cpu_environment, gpu_environment, gpu):
    environment = gpu_environment if gpu else cpu_environment
    legacy = worker_document(environment, hostname="node")
    assert "target_images" not in legacy
    original = load_configuration(write(tmp_path / "legacy.json", legacy))
    assert original.target_images == ()
    environment["KHAI_WORKER_TARGET_IMAGES"] = json.dumps(_TARGET_IMAGES[::-1])
    doc = worker_document(environment, hostname="node")
    assert doc == {**legacy, "schema_version": 6, "target_images": list(_TARGET_IMAGES)}
    config = load_configuration(write(tmp_path / "worker.json", doc))
    assert config == replace(original, target_images=_TARGET_IMAGES)
    assert config.launch_policy().target_images == _TARGET_IMAGES
    assert config.images == ((_GPU_IMAGE,) if gpu else ())

    bootstrap._bind_runtime(config)
    marker = config.state_dir / ".khai-runtime-v1"
    assert marker.read_bytes() == bootstrap.gpu_runtime_marker(doc)
    bootstrap._bind_runtime(replace(config, max_active_projects=7))
    for changed in (
        original, replace(config, target_images=_TARGET_IMAGES[:1]),
        replace(config, scope=replace(config.scope, workspace_id="other")),
        replace(config, worker_id="other"), replace(config, target_id="other"),
        replace(config, script_image=_GPU_IMAGE) if gpu else replace(config, image=_GPU_IMAGE),
    ):
        with pytest.raises(ValidationError) as error:
            bootstrap._bind_runtime(changed)
        assert error.value.code == "worker_runtime_mismatch"


def test_gpu_worker_can_grant_only_target_images(tmp_path, gpu_environment):
    for name in ("GPU_ROOT", "IMAGE", "IMAGES", "MOUNT_ROOTS"):
        del gpu_environment[f"KHAI_WORKER_{name}"]
    gpu_environment["KHAI_WORKER_TARGET_IMAGES"] = json.dumps(_TARGET_IMAGES)
    doc = worker_document(gpu_environment, hostname="node")
    config = load_configuration(write(tmp_path / "worker.json", doc))
    assert config.runtime == "openshell-gpu" and config.readiness_devices == ("0", "2")
    policy = config.launch_policy()
    assert policy.target_images == _TARGET_IMAGES and policy.gpu_devices == _GPU_MAP
    assert policy.script_root is None and policy.script_image is None
    assert policy.images == policy.mount_roots == ()
    with pytest.raises(ValidationError):
        replace(config, target_images=())


@pytest.mark.parametrize("value", [
    "", "bad", "[]", "{}", "null", "[12]", "[[]]", '["model:latest"]', json.dumps(_TARGET_IMAGES[0]),
    json.dumps([_GPU_IMAGE, _GPU_IMAGE]), json.dumps(["x" * 257 + "@sha256:" + "1" * 64]),
    json.dumps([f"image{i}@sha256:" + "a" * 64 for i in range(65)]),
])
def test_target_grants_require_bounded_distinct_pinned_images(cpu_environment, value):
    with pytest.raises(ValidationError, match="KHAI_WORKER_TARGET_IMAGES"):
        worker_document({**cpu_environment, "KHAI_WORKER_TARGET_IMAGES": value}, hostname="node")


def test_target_grants_require_compatible_workers(cpu_environment, gpu_environment, target_environment):
    for invalid in (
        ENV, target_environment, {**cpu_environment, "KHAI_WORKER_IMAGE": ""},
        {**cpu_environment, "KHAI_WORKER_ID": "Invalid.Host"},
        {**gpu_environment, "KHAI_WORKER_GPU_MAP": ""},
        {**gpu_environment, "KHAI_WORKER_GPU_MAP": json.dumps({"256": _GPU_MAP["2"]})},
        {**gpu_environment, "KHAI_WORKER_GPU_ROOT": ""},
        {**gpu_environment, "KHAI_WORKER_MOUNT_ROOTS": "[]"},
    ):
        with pytest.raises(ValidationError):
            worker_document(
                {**invalid, "KHAI_WORKER_TARGET_IMAGES": json.dumps(_TARGET_IMAGES)}, hostname="node"
            )


@pytest.mark.parametrize("gpu", [False, True])
def test_only_version_six_accepts_canonical_target_grants(tmp_path, cpu_environment, gpu_environment, gpu):
    doc = worker_document(gpu_environment if gpu else cpu_environment, hostname="node")
    for wrong in (
        {"target_images": _TARGET_IMAGES}, {"schema_version": 6},
        *({"schema_version": 6, "target_images": value} for value in (
            (), None, _TARGET_IMAGES[::-1], (_GPU_IMAGE, _GPU_IMAGE), ("model:latest",), (123,),
        )),
    ):
        with pytest.raises(ValidationError):
            load_configuration(write(tmp_path / "invalid.json", {**doc, **wrong}))


@pytest.mark.parametrize("scripts,managed", [(True, False), (False, True), (True, True)])
def test_gpu_worker_profiles_round_trip_without_hardware(tmp_path, gpu_environment, scripts, managed):
    if not scripts:
        del gpu_environment["KHAI_WORKER_GPU_ROOT"], gpu_environment["KHAI_WORKER_IMAGE"]
    if not managed:
        del gpu_environment["KHAI_WORKER_IMAGES"], gpu_environment["KHAI_WORKER_MOUNT_ROOTS"]
    doc = worker_document(gpu_environment, hostname="gpu-node")
    assert doc["runtime"] == "openshell-gpu" and doc["schema_version"] == 4
    assert not {"data_dir", "allowed_mount_roots", "docker_endpoint", "required_gpu_devices"} & doc.keys()
    configuration = load_configuration(write(tmp_path / "gpu.json", doc))
    policy = configuration.launch_policy()
    assert configuration.readiness_devices == ("0", "2")
    assert policy.gpu_devices == _GPU_MAP
    assert policy.script_root == (Path("/srv/scripts") if scripts else None)
    assert policy.script_image == gpu_environment.get("KHAI_WORKER_IMAGE")
    assert policy.images == ((_GPU_IMAGE,) if managed else ())
    assert policy.mount_roots == ((Path("/srv/gear/jobs"), Path("/srv/gear/models")) if managed else ())
    assert not configuration.state_dir.exists() and not configuration.forward_job_output
    assert configuration.max_active_projects > 1
    with pytest.raises(TypeError):
        configuration.gpu_devices["0"] = _GPU_MAP["2"]


@pytest.mark.parametrize("change", [
    {"KHAI_WORKER_RUNTIME": "openshell"}, {"KHAI_WORKER_RUNTIME": "docker"},
    {"KHAI_WORKER_GPU_MAP": ""}, {"KHAI_WORKER_GPU_MAP": "[]"},
    {"KHAI_WORKER_GPU_MAP": '{"0":"x","0":"y"}'},
    {"KHAI_WORKER_GPU_MAP": json.dumps({"01": _GPU_MAP["0"]})},
    {"KHAI_WORKER_GPU_MAP": json.dumps({"0": _GPU_MAP["0"], "1": _GPU_MAP["0"]})},
    {"KHAI_WORKER_GPU_MAP": json.dumps({"all": _GPU_MAP["0"]})},
    {"KHAI_WORKER_GPU_MAP": json.dumps({"0": "GPU-short"})},
    {"KHAI_WORKER_GPU_ROOT": ""}, {"KHAI_WORKER_IMAGE": ""},
    {"KHAI_WORKER_IMAGES": "[]"}, {"KHAI_WORKER_MOUNT_ROOTS": "[]"},
    {"KHAI_WORKER_IMAGES": '["image:latest"]'}, {"KHAI_WORKER_MOUNT_ROOTS": '["../relative"]'},
    {"KHAI_WORKER_TLS_KEY": ""}, {"KHAI_DOCKER_ENDPOINT": "unix:///custom.sock"},
    {"KHAI_REQUIRED_GPU_DEVICES": "all"}, {"KHAI_FORWARD_JOB_OUTPUT": "true"},
])
def test_gpu_worker_settings_fail_closed(gpu_environment, change):
    with pytest.raises(ValidationError):
        worker_document({**gpu_environment, **change}, hostname="gpu-node")


@pytest.mark.parametrize("change", [
    {"schema_version": 3}, {"schema_version": 4.0}, {"runtime": "openshell"},
    {"tls_key": None}, {"image": _GPU_IMAGE}, {"data_dir": "/srv/data"},
    {"allowed_mount_roots": ["/srv/data"]}, {"docker_endpoint": "unix:///var/run/docker.sock"},
    {"required_gpu_devices": ["0"]}, {"forward_job_output": False}, {"script_root": None},
    {"script_root": "/srv/gear"}, {"gpu_devices": {}}, {"gpu_devices": {"0": 123}},
    {"script_root": "/srv/secrets", "tls_key": "/srv/secrets/worker.key"},
    {"mount_roots": ["/srv/data"], "state_dir": "/srv/data/state"},
    {"script_root": "/srv/state/scripts", "state_dir": "/srv/state"},
])
def test_gpu_worker_rejects_unsafe_hand_written_configurations(tmp_path, gpu_environment, change):
    doc = worker_document(gpu_environment, hostname="gpu-node")
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "gpu.json", {**doc, **change}))


def test_gpu_worker_state_bound_to_devices_images_and_roots(gpu_configuration, cpu_configuration):
    bootstrap._bind_runtime(gpu_configuration)
    bootstrap._bind_runtime(replace(gpu_configuration, gpu_devices=dict(reversed(_GPU_MAP.items()))))
    for changed in (
        cpu_configuration,
        replace(gpu_configuration, gpu_devices={"0": _GPU_MAP["2"], "2": _GPU_MAP["0"]}),
        replace(gpu_configuration, script_root=Path("/srv/changed")),
        replace(gpu_configuration, script_image=_GPU_IMAGE),
        replace(gpu_configuration, mount_roots=(Path("/srv/other/jobs"),)),
        replace(gpu_configuration, images=(gpu_configuration.script_image,)),
    ):
        with pytest.raises(ValidationError) as error:
            bootstrap._bind_runtime(changed)
        assert error.value.code == "worker_runtime_mismatch"
    bootstrap._bind_runtime(gpu_configuration)


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("trusted_ws", [False, True])
@pytest.mark.parametrize("profile", ["gpu", "mixed", "dedicated"])
def test_workers_register_only_verified_devices_without_credential_or_transfer_channels(
    tmp_path, gpu_configuration, target_environment, monkeypatch, ready, profile, trusted_ws
):
    from khai.integrations.compute import connections
    from khai.integrations.compute.workers import gpu_policy, openshell, service, target_policy

    target = profile == "dedicated"
    configuration = gpu_configuration
    if profile == "mixed":
        configuration = replace(configuration, target_images=_TARGET_IMAGES)
    elif target:
        target_environment["KHAI_WORKER_GPU_MAP"] = json.dumps(_GPU_MAP)
        doc = worker_document(target_environment, hostname="target-node")
        configuration = load_configuration(write(tmp_path / "target.json", doc))

    if trusted_ws:
        configuration = replace(configuration, transport="ws", tls_ca=None, tls_cert=None, tls_key=None)
    calls = []
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    inventory = tuple(GpuInfo(index=int(k), name="GPU", uuid=v) for k, v in _GPU_MAP.items())

    class Runtime:
        requires_confirmed_removal = True
        target_worker = target

        def __init__(self, *, policy, state_dir):
            self.gpu_devices = policy.gpu_devices
            self.target_images = getattr(policy, "target_images", ())
            assert self.target_images == configuration.target_images
            assert self.gpu_devices == _GPU_MAP and state_dir == configuration.state_dir
            calls.append("runtime")

        def check_prerequisites(self, devices):
            assert devices == ("0", "2")
            calls.append("prerequisites")

        def bind_target(self, exchange):
            assert profile != "gpu" and isinstance(exchange, WorkerExchange)
            calls.append("target")

        def close(self):
            calls.append("close")

    def check_inventory(policy):
        assert policy.gpu_devices == _GPU_MAP
        calls.append("inventory")
        if not ready:
            raise ProviderError("gpu_inventory_mismatch", "GPU identity changed")
        return inventory

    async def registered(self, connection, stop):
        assert connection._ssl_context is (None if trusted_ws else context)
        assert connection.registration.runtime == configuration.runtime
        assert connection.registration.target_images == configuration.target_images
        assert connection.registration.gpus == inventory and connection.registration.gpu_error is None
        assert self.worker.credentials is None and self.worker.transfers is None
        assert not self.worker.forward_output
        calls.append("registered")

    monkeypatch.setattr(bootstrap, "sys", SimpleNamespace(platform="linux", version_info=(3, 11)))
    monkeypatch.setattr(bootstrap.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(bootstrap, "worker_gpus", lambda: pytest.fail("No unverified GPU inventory"))
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: pytest.fail("No Docker access"))
    monkeypatch.setattr(connections, "worker_tls", lambda **_: context)
    policy = target_policy.OpenShellTargetLaunchPolicy if target else gpu_policy.OpenShellGpuLaunchPolicy
    monkeypatch.setattr(policy, "check_inventory", check_inventory)
    monkeypatch.setattr(openshell, "OpenShellTargetRuntime" if target else "OpenShellGpuRuntime", Runtime)
    monkeypatch.setattr(service.WorkerService, "run", registered)
    if ready:
        asyncio.run(bootstrap.run_service(configuration))
        binding = ["target"] if profile != "gpu" else []
        assert calls == ["runtime", "prerequisites", "inventory", *binding, "registered", "close"]
    else:
        with pytest.raises(ProviderError) as error:
            asyncio.run(bootstrap.run_service(configuration))
        assert error.value.code == "gpu_inventory_mismatch"
        assert calls == ["runtime", "prerequisites", "inventory", "close"]


def test_cpu_worker_document_is_exclusive_and_does_not_contact_openshell(
    tmp_path, cpu_environment, cpu_configuration
):
    doc = json.loads((tmp_path / "cpu.json").read_text())
    assert doc["schema_version"] == 3 and doc["runtime"] == "openshell"
    assert doc["image"] == cpu_environment["KHAI_WORKER_IMAGE"]
    assert not {"docker_endpoint", "data_dir", "allowed_mount_roots", "required_gpu_devices"} & doc.keys()
    assert cpu_configuration.max_active_projects == 1
    assert not cpu_configuration.forward_job_output
    assert cpu_configuration.tls_key == tmp_path / "worker.key"
    assert not cpu_configuration.state_dir.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"KHAI_WORKER_RUNTIME": "docker"},
        {"KHAI_WORKER_RUNTIME": ""},
        {"KHAI_WORKER_RUNTIME": "auto"},
        {"KHAI_WORKER_TLS_KEY": ""},
        {"KHAI_WORKER_TLS_CA": "relative"},
        {"KHAI_WORKER_TLS_CERT": "/srv/../key"},
        {"KHAI_WORKER_TLS_CERT": "/cert", "KHAI_WORKER_TLS_KEY": "/cert"},
        {"KHAI_WORKER_IMAGE": "cpu:latest"},
        {"KHAI_WORKER_IMAGE": ""},
        {"KHAI_DOCKER_ENDPOINT": "unix:///custom.sock"},
        {"KHAI_REQUIRED_GPU_DEVICES": "0"},
        {"KHAI_FORWARD_JOB_OUTPUT": "true"},
    ],
)
def test_openshell_settings_fail_closed(cpu_environment, change):
    with pytest.raises(ValidationError) as error:
        worker_document({**cpu_environment, **change}, hostname="cpu-node")
    assert error.value.code == "invalid_worker_configuration"


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 3.0},
        {"schema_version": 2},
        {"runtime": "docker"},
        {"tls_ca": None},
        {"tls_cert": "/etc/../worker.pem"},
        {"tls_key": "relative"},
        {"image": "cpu:latest"},
        {"required_gpu_devices": ["all"]},
        {"docker_endpoint": "unix:///var/run/docker.sock"},
        {"allowed_mount_roots": ["/data"]},
        {"forward_job_output": True},
        {"data_dir": "/data"},
    ],
)
def test_openshell_rejects_unsafe_hand_written_profiles(tmp_path, cpu_environment, change):
    doc = worker_document(cpu_environment, hostname="cpu-node")
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "bad-cpu.json", {**doc, **change}))


def test_openshell_tls_keys_cannot_live_in_group_shared_journals(cpu_configuration):
    with pytest.raises(ValidationError):
        replace(cpu_configuration, tls_key=cpu_configuration.state_dir / "private.key")


@pytest.mark.parametrize("openshell_first", [False, True])
def test_worker_state_is_bound_to_one_runtime(configuration, cpu_configuration, openshell_first):
    a, b = (cpu_configuration, configuration) if openshell_first else (configuration, cpu_configuration)
    assert a.state_dir == b.state_dir
    bootstrap._bind_runtime(a)
    bootstrap._bind_runtime(a)
    with pytest.raises(ValidationError) as error:
        bootstrap._bind_runtime(b)
    assert error.value.code == "worker_runtime_mismatch"
    bootstrap._bind_runtime(a)


@pytest.mark.parametrize("journal", ["projects.sqlite", "jobs.sqlite", "accounting.sqlite"])
def test_unmarked_docker_state_cannot_be_adopted_by_openshell(configuration, cpu_configuration, journal):
    configuration.state_dir.mkdir()
    old = configuration.state_dir / journal
    old.write_bytes(b"old")
    with pytest.raises(ValidationError, match="separate state"):
        bootstrap._bind_runtime(cpu_configuration)
    bootstrap._bind_runtime(configuration)
    assert old.read_bytes() == b"old"


def test_corrupt_or_missing_runtime_marker_cannot_downgrade_to_docker(configuration):
    configuration.state_dir.mkdir()
    marker = configuration.state_dir / ".khai-runtime-v1"
    marker.write_bytes(b"docker\ntrailing")
    with pytest.raises(ValidationError):
        bootstrap._bind_runtime(configuration)
    marker.unlink()
    (configuration.state_dir / "openshell").mkdir()
    with pytest.raises(ValidationError):
        bootstrap._bind_runtime(configuration)


@pytest.mark.parametrize("link", ["state", "marker"])
def test_worker_runtime_evidence_never_follows_symlinks(tmp_path, configuration, link):
    other = tmp_path / "other"
    other.mkdir()
    if link == "state":
        configuration.state_dir.symlink_to(other, target_is_directory=True)
    else:
        configuration.state_dir.mkdir()
        (other / "identity").write_bytes(b"docker\n")
        (configuration.state_dir / ".khai-runtime-v1").symlink_to(other / "identity")
    with pytest.raises(ValidationError):
        bootstrap._bind_runtime(configuration)
    assert not (other / ".khai-runtime-v1").exists()


def test_openshell_unreadable_tls_stops_before_runtime_startup(cpu_configuration, monkeypatch):
    monkeypatch.setattr(bootstrap.sys, "platform", "linux")
    monkeypatch.setattr(bootstrap, "create_runtime", lambda *_: pytest.fail("No unauthenticated runtime"))
    with pytest.raises(ValidationError) as error:
        asyncio.run(bootstrap.run_service(cpu_configuration))
    assert error.value.code == "invalid_worker_tls"
    assert not cpu_configuration.state_dir.exists()


@pytest.mark.parametrize("uid,version", [(0, (3, 11)), (1000, (3, 10))])
def test_openshell_refuses_root_or_unsupported_python(cpu_configuration, monkeypatch, uid, version):
    monkeypatch.setattr(bootstrap.os, "geteuid", lambda: uid)
    monkeypatch.setattr(bootstrap, "sys", SimpleNamespace(version_info=version))
    with pytest.raises(ValidationError) as error:
        bootstrap.create_runtime(cpu_configuration)
    assert error.value.code == "invalid_openshell_worker"


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("trusted_ws", [False, True])
@pytest.mark.parametrize("target_images", [(), _TARGET_IMAGES])
def test_openshell_worker_only_registers_after_readiness_and_never_uses_docker(
    cpu_configuration, monkeypatch, ready, target_images, trusted_ws
):
    from khai.integrations.compute import connections
    from khai.integrations.compute.workers import openshell, service

    cpu_configuration = replace(cpu_configuration, target_images=target_images)
    if trusted_ws:
        cpu_configuration = replace(
            cpu_configuration, transport="ws", tls_ca=None, tls_cert=None, tls_key=None,
        )
    setup = [] if trusted_ws else ["tls"]
    calls = []
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def worker_tls(*, ca, cert, key):
        assert (ca, cert, key) == (
            cpu_configuration.tls_ca,
            cpu_configuration.tls_cert,
            cpu_configuration.tls_key,
        )
        calls.append("tls")
        return context

    class Runtime:
        requires_confirmed_removal = True

        def __init__(self, *, image, state_dir, target_images):
            assert image == cpu_configuration.image and state_dir == cpu_configuration.state_dir
            assert target_images == cpu_configuration.target_images
            self.target_images = target_images
            calls.append("runtime")

        def check_prerequisites(self, devices):
            assert devices == ()
            calls.append("check")
            if not ready:
                raise ProviderError("openshell_unavailable", "OpenShell unavailable")

        def bind_session(self, exchange):
            assert callable(exchange)
            calls.append("session")

        def bind_target(self, exchange):
            assert isinstance(exchange, WorkerExchange)
            calls.append("target")

        def close(self):
            calls.append("close")

    async def registered(self, connection, stop):
        assert connection._ssl_context is (None if trusted_ws else context)
        assert connection.registration.runtime == "openshell"
        assert connection.registration.target_images == target_images
        assert connection.registration.gpus == () and connection.registration.gpu_error is None
        assert isinstance(self.worker.launch_policy, openshell.OpenShellLaunchPolicy)
        assert self.worker.credentials == connection.resolve_credential
        assert self.worker.transfers is None and not self.worker.forward_output
        calls.append("register")

    monkeypatch.setattr(bootstrap, "sys", SimpleNamespace(platform="linux", version_info=(3, 11)))
    monkeypatch.setattr(bootstrap.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(bootstrap, "worker_gpus", lambda: pytest.fail("No GPU inventory"))
    monkeypatch.setattr(bootstrap, "require_docker_group", lambda: pytest.fail("No Docker access"))
    monkeypatch.setattr(connections, "worker_tls", worker_tls)
    monkeypatch.setattr(openshell, "OpenShellRuntime", Runtime)
    monkeypatch.setattr(service.WorkerService, "run", registered)
    if ready:
        asyncio.run(bootstrap.run_service(cpu_configuration))
        binding = ["target"] if target_images else []
        assert calls == [*setup, "runtime", "check", "session", *binding, "register", "close"]
    else:
        with pytest.raises(ProviderError) as error:
            asyncio.run(bootstrap.run_service(cpu_configuration))
        assert error.value.code == "openshell_unavailable"
        assert calls == [*setup, "runtime", "check", "close"]


def test_three_variables_produce_a_complete_document():
    document = worker_document(ENV, hostname="gpu-node-7")
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["worker_id"] == document["target_id"] == "gpu-node-7"
    assert document["state_dir"] == "/opt/khai-worker/state"
    assert document["allowed_mount_roots"] == ["/opt/khai-worker/data"]
    assert document["data_dir"] == "/opt/khai-worker/data"
    assert not {"token_file", "allowed_images", "host_tls"} & set(document)
    assert document["docker_endpoint"] == "unix:///var/run/docker.sock"
    assert document["scope"]["user_id"] == "dummy-user"
    assert document["scope"]["workspace_id"] == "default"


def test_the_document_round_trips_through_load_configuration(tmp_path):
    root = tmp_path / "root"
    document = worker_document({**ENV, "KHAI_TARGET_ROOT": str(root)}, hostname="host-a")
    loaded = load_configuration(write(tmp_path / "worker.json", document))
    assert loaded.state_dir == root / "state"
    assert loaded.allowed_mount_roots == (root / "data",)
    assert loaded.data_dir == root / "data"
    assert loaded.host_port == 2333


@pytest.mark.parametrize(
    ("name", "value"), [("KHAI_WORKER_TOKEN", "t" * 40), ("KHAI_ALLOWED_IMAGES", "nvcr.io/a:latest, *")]
)
def test_a_setting_of_an_earlier_version_changes_nothing_and_is_named_once(name, value):
    given = {**ENV, name: value}
    assert worker_document(given, hostname="h") == worker_document(ENV, hostname="h")
    (note,) = ignored_settings(given)
    assert note.startswith(f"{name} is ignored: ") and value not in note
    assert ignored_settings({**ENV, name: " "}) == []


@pytest.mark.parametrize(
    ("given", "ca_file", "name"),
    [
        ({"KHAI_HOST_TLS": "true"}, None, None),
        ({"KHAI_HOST_CA_FILE": "/home/admin/gateway.pem"}, "host-ca.pem", None),
        ({"KHAI_HOST_CERTIFICATE_NAME": " gateway.example.com "}, None, "gateway.example.com"),
        ({"KHAI_HOST_TLS": "yes", "KHAI_HOST_CA_FILE": "/home/admin/gateway.pem"}, "host-ca.pem", None),
    ],
)
def test_each_setting_of_the_encrypted_channel_chooses_it(tmp_path, given, ca_file, name):
    root = tmp_path / "root"
    document = worker_document({**ENV, "KHAI_TARGET_ROOT": str(root), **given}, hostname="h")
    loaded = load_configuration(write(tmp_path / "worker.json", document))
    assert loaded.host_tls == HostTls(ca_file=root / ca_file if ca_file else None, name=name)


@pytest.mark.parametrize(
    "given",
    [
        {},
        {"KHAI_HOST_TLS": "false"},
        {"KHAI_HOST_TLS": " ", "KHAI_HOST_CA_FILE": " ", "KHAI_HOST_CERTIFICATE_NAME": ""},
    ],
)
def test_without_them_the_channel_is_plain(tmp_path, given):
    document = worker_document({**ENV, **given}, hostname="h")
    assert "host_tls" not in document
    assert load_configuration(write(tmp_path / "worker.json", document)).host_tls is None


@pytest.mark.parametrize("name", ["KHAI_HOST_CA_FILE", "KHAI_HOST_CERTIFICATE_NAME"])
def test_settings_that_ask_for_both_channels_are_refused(name):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_HOST_TLS": "false", name: "gateway.example.com"}, hostname="h")
    assert name in error.value.info.message and "KHAI_HOST_TLS" in error.value.info.message


@pytest.mark.parametrize(
    ("name", "value"), [("KHAI_HOST_CERTIFICATE_NAME", "https://gateway"), ("KHAI_HOST_TLS", "maybe")]
)
def test_a_value_that_cannot_be_used_is_refused_by_name(name, value):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, name: value}, hostname="h")
    assert name in error.value.info.message


@pytest.mark.parametrize(
    "name,value,field,expected",
    [
        ("KHAI_WORKER_ID", "explicit-worker", "worker_id", "explicit-worker"),
        ("KHAI_TARGET_ID", "explicit-target", "target_id", "explicit-target"),
        ("KHAI_DOCKER_ENDPOINT", "unix:///custom.sock", "docker_endpoint", "unix:///custom.sock"),
    ],
)
def test_each_default_can_be_overridden(name, value, field, expected):
    assert worker_document({**ENV, name: value}, hostname="fallback")[field] == expected


def test_the_workspace_override_reaches_the_scope():
    document = worker_document({**ENV, "KHAI_WORKSPACE_ID": "team-cv"}, hostname="h")
    assert document["scope"]["workspace_id"] == "team-cv"


def test_containers_mount_only_inside_the_target_roots_data_folder():
    """The target root is the worker's working directory; its environment and state stay out of reach."""
    document = worker_document(ENV, hostname="h")
    assert document["allowed_mount_roots"] == ["/opt/khai-worker/data"]
    assert document["data_dir"] == "/opt/khai-worker/data"
    assert document["state_dir"] == "/opt/khai-worker/state"


@pytest.mark.parametrize("name", ["KHAI_ALLOWED_MOUNT_ROOTS", "KHAI_DATA_DIR"])
def test_the_retired_folder_settings_are_refused_by_name(name):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, name: "/mnt/datasets"}, hostname="h")
    assert error.value.info.code == "invalid_worker_configuration"
    assert f"{name} is no longer read" in error.value.info.message
    assert worker_document({**ENV, name: " "}, hostname="h")["data_dir"] == "/opt/khai-worker/data"


def test_the_project_capacity_reaches_the_worker_and_keeps_its_default_when_unset(tmp_path):
    """Each step that runs has a Project of its own, so a worker needs more than one."""
    assert "max_active_projects" not in worker_document(ENV, hostname="h")
    document = worker_document({**ENV, "KHAI_MAX_ACTIVE_PROJECTS": " 4 "}, hostname="h")
    assert document["max_active_projects"] == 4
    assert load_configuration(write(tmp_path / "worker.json", document)).max_active_projects == 4


def test_job_output_is_forwarded_to_the_log_unless_the_worker_is_set_not_to(tmp_path):
    assert "forward_job_output" not in worker_document(ENV, hostname="h")
    default = worker_document(ENV, hostname="h")
    assert load_configuration(write(tmp_path / "default.json", default)).forward_job_output is True
    document = worker_document({**ENV, "KHAI_FORWARD_JOB_OUTPUT": " False "}, hostname="h")
    assert document["forward_job_output"] is False
    assert load_configuration(write(tmp_path / "worker.json", document)).forward_job_output is False
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_FORWARD_JOB_OUTPUT": "sometimes"}, hostname="h")
    assert "KHAI_FORWARD_JOB_OUTPUT must be true or false" in error.value.info.message


def test_the_switch_for_agents_scripts_of_an_earlier_setup_changes_nothing(tmp_path):
    given = {**ENV, "KHAI_AGENT_SANDBOXES": "true"}
    plain = worker_document(ENV, hostname="h")
    assert worker_document(given, hostname="h") == plain
    (note,) = ignored_settings(given)
    assert "KHAI_AGENT_SANDBOXES" in note and "sees by itself" in note
    earlier_file = write(tmp_path / "earlier.json", {**plain, "agent_sandboxes": True})
    assert load_configuration(earlier_file) == load_configuration(write(tmp_path / "plain.json", plain))


@pytest.mark.parametrize("capacity", ["0", "1001", "two", "1.5"])
def test_an_unusable_project_capacity_is_refused_by_name(capacity):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_MAX_ACTIVE_PROJECTS": capacity}, hostname="h")
    assert "KHAI_MAX_ACTIVE_PROJECTS" in error.value.info.message


@pytest.mark.parametrize("identity", ["has space", "tab\tid", "x" * 257, " "])
def test_an_identity_the_listener_would_refuse_fails_at_install_time(identity):
    """A space passes WorkerRegistration but the listener refuses it, so catch it here."""
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_WORKER_ID": identity}, hostname="fallback")
    assert "KHAI_WORKER_ID" in error.value.info.message


@pytest.mark.parametrize("missing", ["KHAI_TARGET_ROOT", "KHAI_HOST", "KHAI_HOST_PORT"])
def test_the_three_required_variables_are_named_when_absent(missing):
    environment = {name: value for name, value in ENV.items() if name != missing}
    with pytest.raises(ValidationError) as error:
        worker_document(environment, hostname="h")
    assert missing in error.value.info.message


@pytest.mark.parametrize(
    "change",
    [
        {"KHAI_HOST_PORT": "not-a-number"},
        {"KHAI_HOST_PORT": "0"},
        {"KHAI_HOST": "0.0.0.0"},
        {"KHAI_HOST": "worker.example.com"},
        {"KHAI_TARGET_ROOT": "relative/path"},
        {"KHAI_TARGET_ROOT": "/"},
        {"KHAI_WORKER_ID": "has space"},
    ],
)
def test_invalid_environment_fails_before_anything_is_installed(change):
    with pytest.raises(ValidationError):
        worker_document({**ENV, **change}, hostname="h")


def test_the_worker_registers_with_its_gpus_or_why_it_lists_none(caplog):
    """``worker_gpus``: what the worker advertises when it registers, logged; a GPU listing that fails
    leaves the worker registering without GPUs and with the reason, never failing its start."""
    from khai.core.errors import CapabilityError

    gpus = (
        GpuInfo(index=0, name="NVIDIA A100 80GB PCIe", memory_mib=81920),
        GpuInfo(index=1, name="NVIDIA GB10", memory_mib=122_571, shared_memory=True),
    )
    with caplog.at_level(logging.INFO, logger=bootstrap.__name__):
        assert worker_gpus(lambda: gpus) == (gpus, None)
    assert "Worker GPUs: 0 NVIDIA A100 80GB PCIe (80.0 GiB); 1 NVIDIA GB10 (119.7 GiB shared)" in caplog.text

    def missing():
        raise CapabilityError("nvidia_driver_missing", "Install the required NVIDIA prerequisite explicitly")

    with caplog.at_level(logging.WARNING, logger=bootstrap.__name__):
        assert worker_gpus(missing) == ((), "nvidia_driver_missing")
    assert "Worker lists no GPU (nvidia_driver_missing)" in caplog.text
