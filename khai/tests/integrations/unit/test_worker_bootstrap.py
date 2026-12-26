# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker bootstrap accepts bounded explicit configuration and owns startup cleanup."""

import asyncio
import json
import logging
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
from khai.integrations.compute.workers.settings import KHAI_IMAGES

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
        token_file=tmp_path / "worker-token",
        allowed_images=("registry.invalid/cv",),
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
        "token_file": str(configuration.token_file),
        "allowed_images": list(configuration.allowed_images),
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
    assert policy.allowed_images == ("registry.invalid/cv",)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 4),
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
        ("token_file", "relative"),
        ("token_file", "/"),
        ("token_file", "/private/../worker.token"),
        ("token_file", "/tmp/\x00token"),
        ("token_file", None),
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
        ("allowed_images", None),
        ("allowed_images", "registry.invalid/cv"),
        ("allowed_images", ["registry.invalid/cv:latest"]),
        ("allowed_images", [1]),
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
        "token_file",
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
        {"token_file": "/worker-token"},
        {"token_file": Path("worker-token")},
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
        (None, None, "plain text", "it was set up without them"),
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
    configuration = replace(configuration, host_tls=host_tls, agent_sandboxes=sandbox_error is None)
    from khai.integrations.compute import connections
    from khai.integrations.compute.workers import docker, entrypoint, sandboxes, service
    from khai.integrations.compute.workers.transfers import WorkerTransfers

    caplog.set_level(logging.INFO, logger="khai.integrations")
    calls = []
    configuration.token_file.write_text("t" * 40 + "\n")

    class Runtime:
        def __init__(self, endpoint):
            assert endpoint == configuration.docker_endpoint
            calls.append("runtime")

        def check_prerequisites(self, devices=()):
            pass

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
            assert (made is None) if sandbox_error else (made == ("sandboxes", configuration.state_dir))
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
            assert settings["token"]() == "t" * 40  # read at each login, so a new one needs no restart
            configuration.token_file.write_text("n" * 40)
            assert settings["token"]() == "n" * 40
            assert settings["tls"] is host_tls
            assert (
                settings["expected_host_timeout_seconds"] == configuration.expected_host_timeout_seconds
            )
            assert settings["heartbeat_interval_seconds"] == configuration.heartbeat_interval_seconds
            if failure_point == "connection_constructor":
                raise ProviderError("connection_failed", "Connection construction failed")

        async def resolve_object_url(self, request, *, wait_seconds=120.0):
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

    def unavailable(wanted):
        assert wanted is configuration.agent_sandboxes
        return sandbox_error

    monkeypatch.setattr(sandboxes, "unavailable", unavailable)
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
            f"Starting worker worker for target target; host 192.0.2.10:43123 ({channel})",
            "Docker ready; required GPU devices: none",
            *([] if sandbox_error else ["This worker runs the scripts of agents in OpenShell sandboxes"]),
            "Received SIGINT; stopping the worker service",
            "Received SIGTERM; stopping the worker service",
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


# ---- schema 3, the adapters of the versions before, and environment defaulting ---------------

V1_IMAGE = "registry.invalid/cv@sha256:" + "a" * 64


def write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def before_logins(configuration, version, **extra):
    """worker.json as a setup from before workers logged in wrote it."""
    document = {**wire(configuration), "schema_version": version}
    del document["token_file"], document["allowed_images"]
    return {**document, **extra}


def test_schema_is_version_three(configuration):
    assert SCHEMA_VERSION == 3
    assert wire(configuration)["schema_version"] == 3


@pytest.mark.parametrize("version,extra", [(2, {}), (1, {"allowed_images": [V1_IMAGE]})])
def test_an_earlier_document_still_loads_without_a_login_and_without_images(
    tmp_path, configuration, version, extra
):
    """The host refuses such a worker, but it goes on looking after the containers that it runs."""
    loaded = load_configuration(
        write(tmp_path / "earlier.json", before_logins(configuration, version, **extra))
    )
    assert loaded == replace(configuration, token_file=None, allowed_images=())


def test_a_document_without_a_list_of_images_allows_none(tmp_path, configuration):
    document = wire(configuration)
    del document["allowed_images"]
    assert load_configuration(write(tmp_path / "v3.json", document)).launch_policy().allowed_images == ()


def test_a_version_two_document_may_not_name_a_token(tmp_path, configuration):
    document = before_logins(configuration, 2, token_file=str(configuration.token_file))
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "v2-token.json", document))


def test_a_version_one_document_without_its_required_allowlist_is_rejected(tmp_path, configuration):
    document = before_logins(configuration, 1)
    with pytest.raises(ValidationError) as error:
        load_configuration(write(tmp_path / "bad-v1.json", document))
    assert error.value.code == "invalid_worker_configuration"


def test_a_version_two_document_may_not_carry_a_list_of_images(tmp_path, configuration):
    document = before_logins(configuration, 2, allowed_images=[V1_IMAGE])
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "v2-extra.json", document))


@pytest.mark.parametrize("version", [4, 99])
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
    document = before_logins(configuration, version, **extra)
    with pytest.raises(ValidationError) as error:
        load_configuration(write(tmp_path / "loose-version.json", document))
    assert error.value.code == "invalid_worker_configuration"
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "v3.json", {**wire(configuration), "schema_version": 3.0}))


def test_a_version_one_allowlist_must_hold_strings(tmp_path, configuration):
    document = before_logins(configuration, 1, allowed_images=[1])
    with pytest.raises(ValidationError):
        load_configuration(write(tmp_path / "bad-v1-items.json", document))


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


def test_three_variables_produce_a_complete_document():
    document = worker_document(ENV, hostname="gpu-node-7")
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["worker_id"] == document["target_id"] == "gpu-node-7"
    assert document["state_dir"] == "/opt/khai-worker/state"
    assert document["allowed_mount_roots"] == ["/opt/khai-worker/data"]
    assert document["data_dir"] == "/opt/khai-worker/data"
    assert document["token_file"] == "/opt/khai-worker/worker-token"
    assert document["docker_endpoint"] == "unix:///var/run/docker.sock"
    assert document["scope"]["user_id"] == "dummy-user"
    assert document["scope"]["workspace_id"] == "default"
    assert document["allowed_images"] == list(KHAI_IMAGES)


OTHER_IMAGE = "registry.invalid:5000/team/sam@sha256:" + "a" * 64


@pytest.mark.parametrize(
    "given, added",
    [
        ("", []),
        (" , ", []),
        ("nvcr.io/nvidia/tao/tao-toolkit", ["nvcr.io/nvidia/tao/tao-toolkit"]),
        (f" nvcr.io/a ,{OTHER_IMAGE},nvcr.io/a", ["nvcr.io/a", OTHER_IMAGE]),
        (OTHER_IMAGE.replace("@", ":2.1@"), [OTHER_IMAGE]),
        (KHAI_IMAGES[0], []),
    ],
)
def test_the_administrator_adds_images_to_those_of_khai(tmp_path, given, added):
    document = worker_document({**ENV, "KHAI_ALLOWED_IMAGES": given}, hostname="h")
    assert document["allowed_images"] == sorted([*KHAI_IMAGES, *added])
    loaded = load_configuration(write(tmp_path / "worker.json", document))
    assert loaded.launch_policy().allowed_images == tuple(sorted([*KHAI_IMAGES, *added]))


@pytest.mark.parametrize(
    "image",
    ["nvcr.io/a:latest", "nvcr.io/*", "nvcr.io/a b", "nvcr.io/a@sha256:123", "*", "-a", "a@" + "b" * 64],
)
def test_what_is_no_image_is_refused_by_name(image):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_ALLOWED_IMAGES": f"nvcr.io/good,{image}"}, hostname="h")
    assert f"KHAI_ALLOWED_IMAGES cannot have {image!r}" in error.value.info.message


def test_the_document_round_trips_through_load_configuration(tmp_path):
    root = tmp_path / "root"
    document = worker_document({**ENV, "KHAI_TARGET_ROOT": str(root)}, hostname="host-a")
    loaded = load_configuration(write(tmp_path / "worker.json", document))
    assert loaded.state_dir == root / "state"
    assert loaded.allowed_mount_roots == (root / "data",)
    assert loaded.data_dir == root / "data"
    assert loaded.token_file == root / "worker-token"
    assert loaded.host_port == 2333


def test_the_token_itself_is_never_part_of_the_document():
    document = worker_document({**ENV, "KHAI_WORKER_TOKEN": "t" * 40}, hostname="h")
    assert "t" * 40 not in json.dumps(document)


@pytest.mark.parametrize(
    ("given", "ca_file", "name"),
    [
        ({}, None, None),
        ({"KHAI_HOST_CA_FILE": " ", "KHAI_HOST_CERTIFICATE_NAME": ""}, None, None),
        ({"KHAI_HOST_CA_FILE": "/home/admin/gateway.pem"}, "host-ca.pem", None),
        ({"KHAI_HOST_CERTIFICATE_NAME": " gateway.example.com "}, None, "gateway.example.com"),
    ],
)
def test_a_worker_with_a_key_of_its_own_uses_the_encrypted_channel(tmp_path, given, ca_file, name):
    root = tmp_path / "root"
    environment = {**ENV, "KHAI_TARGET_ROOT": str(root), **given}
    document = worker_document(environment, hostname="h", own_key=True)
    loaded = load_configuration(write(tmp_path / "worker.json", document))
    assert loaded.host_tls == HostTls(ca_file=root / ca_file if ca_file else None, name=name)


def test_a_worker_with_the_token_of_the_site_uses_the_plain_channel(tmp_path):
    document = worker_document(ENV, hostname="h")
    assert "host_tls" not in document
    assert load_configuration(write(tmp_path / "worker.json", document)).host_tls is None


@pytest.mark.parametrize("name", ["KHAI_HOST_CA_FILE", "KHAI_HOST_CERTIFICATE_NAME"])
def test_a_setting_of_the_encrypted_channel_never_goes_with_the_token_of_the_site(name):
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, name: "gateway.example.com"}, hostname="h")
    assert name in error.value.info.message and "khai worker add" in error.value.info.message


def test_what_is_no_name_in_a_certificate_is_refused_by_name():
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_HOST_CERTIFICATE_NAME": "https://gateway"}, hostname="h", own_key=True)
    assert "KHAI_HOST_CERTIFICATE_NAME" in error.value.info.message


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
    """A gear session opens one Project per image, so its worker needs more than one."""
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


def test_a_worker_runs_agents_scripts_only_when_it_was_set_up_for_it(tmp_path):
    for given, wanted in ((None, False), ("", False), ("false", False), (" True ", True)):
        environment = ENV if given is None else {**ENV, "KHAI_AGENT_SANDBOXES": given}
        document = worker_document(environment, hostname="h")
        assert document.get("agent_sandboxes", False) is wanted
        assert load_configuration(write(tmp_path / "worker.json", document)).agent_sandboxes is wanted
    with pytest.raises(ValidationError) as error:
        worker_document({**ENV, "KHAI_AGENT_SANDBOXES": "openshell"}, hostname="h")
    assert "KHAI_AGENT_SANDBOXES must be true or false" in error.value.info.message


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
