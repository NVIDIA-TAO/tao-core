# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One gateway inventory controls enrollment, grants, training and named target placement."""

import asyncio
import io
import json
import ssl
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from test_execution import configured

from khai.apps.bootstrap import factory
from khai.apps.cli.main import main
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ValidationError
from khai.integrations.compute import connections, target_jobs
from khai.harness.cv.gpus import worker_with
from khai.integrations.sandbox.worker_inventory import load_inventory

_IMAGE = "example.test/torch@sha256:" + "f" * 64
_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def _env(work):
    return {
        "KHAI_EXECUTION_MODE": "openshell", "KHAI_WORKER_LISTENER_ENABLED": "true",
        "KHAI_DEPLOY_MODE": "openshell", "KHAI_CV_ENABLED": "false", "KHAI_CV_KNOWLEDGE": "false",
        "KHAI_EXECUTION_ROOT": str(work / "execution"),
        "KHAI_EXECUTION_TLS_CA": str(work / "ca.pem"),
        "KHAI_EXECUTION_TLS_CERT": str(work / "gateway.pem"),
        "KHAI_EXECUTION_TLS_KEY": str(work / "gateway.key"),
        "KHAI_EXECUTION_GPU_ROOT": str(work / "gpu-scripts"), "KHAI_EXECUTION_GPU_IMAGE": _IMAGE,
    }


def _ws_env(work):
    return {
        **{k: v for k, v in _env(work).items() if "_TLS_" not in k},
        "KHAI_WORKER_TRANSPORT": "ws",
    }


def _inventory(work):
    root = work / "execution"
    root.mkdir(mode=0o700, exist_ok=True)
    config = {
        "schema": "khai.workers.v1",
        "workers": {
            "cpu": {
                "runtime": "openshell", "target_id": "cpu-node", "certificate_sha256": "a" * 64,
                "image": "example.test/cpu@sha256:" + "e" * 64,
            },
            "gpu": {
                "runtime": "openshell-gpu", "target_id": "gpu-node", "certificate_sha256": "b" * 64,
                "gpu_devices": {"0": _UUID}, "capabilities": ["pytorch"],
            },
            "edge": {
                "runtime": "openshell-target", "target_id": "edge-node", "certificate_sha256": "c" * 64,
                "architecture": "x86_64", "gpu_devices": {}, "environments": {"tools": _IMAGE},
            },
        },
        "targets": {"compile": {"worker": "edge", "resource": "cpu", "environments": ["tools"]}},
    }
    _write(work, config)
    return config


def _with_training(work):
    """A managed plan uses an OSRB workflow worker on the same trusted listener."""
    data = _inventory(work)
    for member in data["workers"].values():
        member.pop("certificate_sha256")
    data["workers"]["trainer"] = {"runtime": "docker", "capabilities": ["training"], "target_id": "cv"}
    _write(work, data)
    return data, {**_ws_env(work), "KHAI_CV_ENABLED": "true"}


def _write(work, config):
    path = work / "execution" / "workers.json"
    path.write_text(json.dumps(config))
    path.chmod(0o600)


@pytest.fixture
def tls(monkeypatch):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.verify_mode = ssl.CERT_REQUIRED
    stub = Mock(return_value=context)
    monkeypatch.setattr(connections, "listener_tls", stub)
    monkeypatch.setattr(factory, "_build_worker_listener", Mock(side_effect=AssertionError("legacy listener")))
    return stub


@pytest.mark.parametrize("change", [
    {"KHAI_DEPLOY_MODE": "host"}, {"KHAI_EXECUTION_MODE": "scratch"},
    {"KHAI_EXECUTION_ROOT": ""}, {"KHAI_EXECUTION_ROOT": "relative"},
    {"KHAI_EXECUTION_TLS_CA": ""}, {"KHAI_EXECUTION_TLS_KEY": "/a/../b"},
    {"KHAI_EXECUTION_TLS_CERT": "file.pem"}, {"KHAI_WORKER_LISTENER_ENABLED": "false"},
    {"KHAI_EXECUTION_GPU_ROOT": ""}, {"KHAI_EXECUTION_GPU_IMAGE": "test:latest"},
    {"KHAI_CPU_WORKER_ID": "cpu"}, {"KHAI_EXECUTION_CGROUP_PARENT": "/sys/fs/cgroup"},
    {"KHAI_EXECUTION_TARGET_ROOT": "/srv/ssh"}, {"KHAI_GPU_TARGET_ID": "gpu"},
])
def test_unified_rejects_partial_or_conflicting_settings(tmp_path, change):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_env(tmp_path), **change})


@pytest.mark.parametrize("bad", [
    "duplicate_id", "duplicate_pin", "duplicate_gpu", "second_cpu", "unknown_runtime", "training_target",
    "unknown_role", "double_role", "missing_devices", "unknown_field", "wrong_schema", "ssh", "orphan",
    "readable", "symlink", "malformed", "duplicate_key", "missing_image", "mixed_transport", "null_pin",
])
def test_bad_inventory_never_enrolls_workers(tmp_path, bad):
    config = _inventory(tmp_path)
    root = tmp_path / "execution"
    path = root / "workers.json"
    workers = config["workers"]
    gpu, cpu, target = workers["gpu"], workers["cpu"], workers["edge"]
    if bad == "duplicate_id":
        target["target_id"] = cpu["target_id"]
    elif bad == "duplicate_pin":
        target["certificate_sha256"] = gpu["certificate_sha256"]
    elif bad == "mixed_transport":
        del target["certificate_sha256"]
    elif bad == "null_pin":
        for entry in workers.values():
            entry["certificate_sha256"] = None
    elif bad == "duplicate_gpu":
        target["gpu_devices"] = {"1": _UUID.upper()}
    elif bad == "second_cpu":
        workers["other"] = {**cpu, "certificate_sha256": "d" * 64, "target_id": "other"}
    elif bad == "unknown_runtime":
        gpu["runtime"] = "docker"
    elif bad == "training_target":
        config["targets"]["compile"]["worker"] = "gpu"
    elif bad == "unknown_role":
        gpu["capabilities"] = ["all"]
    elif bad == "double_role":
        gpu["capabilities"] = ["training", "training"]
    elif bad == "missing_devices":
        gpu["gpu_devices"] = {}
    elif bad == "unknown_field":
        cpu["gpu_devices"] = {"0": _UUID}
    elif bad == "wrong_schema":
        config["schema"] = "khai.targets.v3"
    elif bad == "ssh":
        target["host"] = "user@host"
    elif bad == "orphan":
        config["targets"] = {}
    elif bad == "missing_image":
        del cpu["image"]
    _write(tmp_path, config)
    if bad == "readable":
        path.chmod(0o644)
    elif bad == "symlink":
        path.rename(root / "other")
        path.symlink_to(root / "other")
    elif bad == "malformed":
        path.write_text("[]")
    elif bad == "duplicate_key":
        path.write_text('{"schema":"khai.workers.v1",' + path.read_text()[1:])
    with pytest.raises(ValidationError):
        load_inventory(root)


@pytest.mark.parametrize("change", ["no_training", "no_scripts", "wrong_pin", "missing_tls"])
def test_factory_refuses_missing_requirements(tmp_path, monkeypatch, tls, change):
    data, env = _with_training(tmp_path)
    if change == "missing_tls":
        env = _env(tmp_path)
        data = _inventory(tmp_path)
        tls.side_effect = ValidationError("invalid_worker_tls", "missing TLS")
    elif change == "no_training":
        del data["workers"]["trainer"]
    elif change == "no_scripts":
        del data["workers"]["gpu"]
    config = configured(tmp_path, **env)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    if change == "wrong_pin":
        execution = factory._gear_execution(config.cv)
        monkeypatch.setattr(factory, "_gear_execution", lambda _: replace(execution, worker_id="edge"))
    _write(tmp_path, data)
    with pytest.raises(ValidationError):
        asyncio.run(factory.ApplicationFactory(config).open())


def test_gateway_scopes_identical_gpu_types_by_capability_before_placement(tmp_path, monkeypatch, tls):
    data, env = _with_training(tmp_path)
    workers = data["workers"]
    workers["edge"]["gpu_devices"] = {"0": _UUID.replace("aaaa", "2222")}
    _write(tmp_path, data)
    config = configured(tmp_path, **env)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    connected = [
        WorkerRegistration(
            worker_id=name, instance_id="instance", target_id=workers[name]["target_id"], scope=config.scope,
            runtime=workers[name]["runtime"], gpus=tuple(
                GpuInfo(index=int(i), name="H100", uuid=None if name == "trainer" else value)
                for i, value in workers[name].get("gpu_devices", {"0": _UUID.replace("aaaa", "1111")}).items()
                if name in ("gpu", "trainer", "edge")
            ),
        ) for name in ("edge", "gpu", "cpu", "trainer")
    ]

    async def run():
        app = await factory.ApplicationFactory(config).open()
        try:
            tls.assert_not_called()
            assert app.worker_listener.binding("trainer").workflow
            listener = app.worker_listener
            assert not listener.open_enrollment and app.gpu_smoke is None
            monkeypatch.setattr(listener, "workers", lambda: tuple(connected))
            monkeypatch.setattr(listener, "is_connected", lambda key: any(w.worker_id == key for w in connected))
            assert app.sandbox.describe("owner")["available"]
            assert app.sandbox._worker().worker_id == "cpu"
            assert app.targets.target_profiles == {"compile": ("tools",)}
            assert [r["worker"] for r in app.gpu.inventory()["workers"]] == ["gpu"]
            assert app.cv_compute.workers() == (connected[-1],)
            selected = worker_with({"gpu_type": "H100", "gpu_devices": [0]}, app.cv_compute.workers())
            assert selected == "trainer"
            assert app.cv_compute.for_worker(selected) is app.cv_compute.for_worker("trainer")
            with pytest.raises(ValidationError):
                app.cv_compute.for_worker("edge")
            with pytest.raises(ValidationError):
                app.cv_compute.for_worker("gpu")
            assert app.config.cv.compute is app.cv_compute
            grants = app.host_inputs(tmp_path)
            assert grants.gpu is app.gpu and grants.sandbox is app.sandbox
            assert tmp_path / "execution" in grants.protected
            connected[:] = connected[:1]
            assert not app.sandbox.describe("owner")["available"]
            assert app.cv_compute.workers() == () and app.gpu.inventory()["workers"] == []
        finally:
            await app.close_resources()

    asyncio.run(run())


@pytest.mark.parametrize("transport", ["ws", "mtls"])
def test_approval_rechecks_exact_shared_inventory_before_dispatch(tmp_path, monkeypatch, tls, transport):
    data = _inventory(tmp_path)
    if transport == "ws":
        pins = {name: entry.pop("certificate_sha256") for name, entry in data["workers"].items()}
        _write(tmp_path, data)
    settings = _ws_env(tmp_path) if transport == "ws" else _env(tmp_path)
    config = configured(tmp_path, **settings)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))

    async def run():
        app = await factory.ApplicationFactory(config).open()
        try:
            executor = app.targets
            command = {"target": "compile", "argv": ["benchmark"]}
            edge = data["workers"]["edge"]
            registration = WorkerRegistration(
                worker_id="edge", instance_id="test", target_id=edge["target_id"], scope=config.scope,
                runtime=edge["runtime"],
            )
            monkeypatch.setattr(app.worker_listener, "workers", lambda: (registration,))
            probe = AsyncMock(return_value={
                "exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({"architecture": "x86_64", "cuda": False}),
            })
            monkeypatch.setattr(target_jobs, "registered_transfer", probe)
            request = await executor.request("owner", "argv", command)
            assert (await executor.describe("owner"))["compile"]["cached"]
            approval = request["approval_id"]
            executor.store.decide(approval, True)
            manifest = executor.store.inspect(approval)["manifest"]
            assert manifest["trust_sha256"] == load_inventory(tmp_path / "execution").digest
            assert manifest["transport"] == "openshell-target"
            if transport == "ws":
                tls.assert_not_called()
                assert manifest["worker_transport"] == "ws" and "certificate_sha256" not in manifest
                # Switching to the pinned inventory must invalidate the previous plaintext approval.
                for name, pin in pins.items():
                    data["workers"][name]["certificate_sha256"] = pin
            else:
                data["workers"]["cpu"]["certificate_sha256"] = "d" * 64
            _write(tmp_path, data)
            monkeypatch.setattr(executor, "_registration", Mock(side_effect=AssertionError("stale dispatch")))
            with pytest.raises(ValidationError):
                await executor.execute(
                    "owner", "argv", {**command, "approval_id": approval}, dict, asyncio.Event(),
                )
            assert executor.store.inspect(approval)["state"] == "approved"
            assert probe.await_count == 1
        finally:
            await app.close_resources()

    asyncio.run(run())


@pytest.mark.parametrize("capability", ["cpu", "gpu", "training", "edge"])
def test_single_capability_never_adds_other_providers(tmp_path, monkeypatch, tls, capability):
    data, env = _inventory(tmp_path), _env(tmp_path)
    if capability == "training":
        data, env = _with_training(tmp_path)
    use = "trainer" if capability == "training" else capability
    data["workers"] = {use: data["workers"][use]}
    if use != "edge":
        data["targets"] = {}
    if capability != "gpu":
        env.pop("KHAI_EXECUTION_GPU_ROOT")
        env.pop("KHAI_EXECUTION_GPU_IMAGE")
    env["KHAI_CV_ENABLED"] = str(capability == "training").lower()
    _write(tmp_path, data)
    config = configured(tmp_path, **env)
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))

    async def run():
        app = await factory.ApplicationFactory(config).open()
        try:
            assert (app.sandbox is not None) == (capability == "cpu")
            assert (app.gpu is not None) == (capability == "gpu")
            assert (app.targets is not None) == (capability == "edge")
            assert (app.cv_compute is not None) == (capability == "training")
            assert app.gpu_smoke is None and not app.worker_listener.open_enrollment
        finally:
            await app.close_resources()

    asyncio.run(run())


@pytest.mark.parametrize("case", ["valid", "public", "outside", "mount", "overlap", "ws"])
def test_gateway_startup_workspace_checks(tmp_path, monkeypatch, tls, case):
    inventory = _inventory(tmp_path)
    settings = _env(tmp_path)
    if case == "ws":
        for member in inventory["workers"].values():
            member.pop("certificate_sha256")
        _write(tmp_path, inventory)
        settings = _ws_env(tmp_path)
    env = {
        **settings, "KHAI_WORK_DIR": str(tmp_path), "KHAI_DATABASE_PATH": str(tmp_path / "db.sqlite"),
        "KHAI_TELEMETRY_ENABLED": "false", "KHAI_ENV_FILE": str(tmp_path / "absent.env"),
    }
    if case == "public":
        tmp_path.chmod(0o770)
    elif case == "outside":
        env["KHAI_EXECUTION_GPU_ROOT"] = str(tmp_path.parent / "external")
    elif case == "mount":
        env["KHAI_EXECUTION_GPU_ROOT"] = str(tmp_path / "models" / "gpu")
    elif case == "overlap":
        env["KHAI_EXECUTION_GPU_ROOT"] = str(tmp_path / "execution" / "gpu")
    check = Mock()
    monkeypatch.setattr("khai.apps.cli.main._check_cpu_gateway", check)
    start = Mock()
    monkeypatch.setattr("uvicorn.run", start)
    stderr = io.StringIO()
    status = main(["gateway", "serve"], environment=env, stdout=io.StringIO(), stderr=stderr)
    if case in ("valid", "ws"):
        assert status == 0, stderr.getvalue()
        start.assert_called_once()
        check.assert_called_once()
        if case == "ws":
            tls.assert_not_called()
            assert "plaintext WebSockets" in stderr.getvalue() and "unauthenticated" in stderr.getvalue()
            assert "requires mutual TLS" not in stderr.getvalue()
        else:
            assert "requires mutual TLS and the workers enrolled in workers.json" in stderr.getvalue()
    else:
        assert status != 0
        start.assert_not_called()


def _shared(work):
    data = _inventory(work)
    data["schema"] = "khai.workers.v2"
    workers = data["workers"]
    workers.pop("edge")
    workers["cpu"].update(
        architecture="aarch64", capabilities=["scratch", "targets"], environments={"tools": _IMAGE},
    )
    workers["gpu"].update(
        architecture="x86_64", capabilities=["pytorch", "targets"],
        environments={"deploy": _IMAGE, "export": workers["cpu"]["image"], "alias": _IMAGE},
    )
    data["targets"]["compile"]["worker"] = "cpu"
    data["targets"]["compare"] = {
        "worker": "gpu", "resource": "gpu", "device": 0, "gpu_type": "H100",
        "environments": ["deploy", "export", "alias"],
    }
    _write(work, data)
    return data


def test_two_enrollments_share_roles_without_sharing_approval(tmp_path, monkeypatch, tls):
    data = _shared(tmp_path)
    config = configured(tmp_path, **_env(tmp_path))
    monkeypatch.setattr(factory, "resolve_llm_settings", AsyncMock(return_value=config.llm))
    inventory = load_inventory(tmp_path / "execution")
    assert inventory.select("targets") == ("cpu", "gpu")
    assert not inventory.select("training")
    assert inventory.select("pytorch") == ("gpu",)
    assert inventory.select("scratch") == ("cpu",)
    assert inventory.members[0].target_images == (_IMAGE,)
    assert inventory.members[1].target_images == (data["workers"]["cpu"]["image"], _IMAGE)

    async def run():
        app = await factory.ApplicationFactory(config).open()
        try:
            tls.assert_called_once()
            listener = app.worker_listener
            registrations = {}
            for member in inventory.members:
                pin = listener.binding(member.worker_id)
                assert not pin.target_worker and pin.runtime == member.runtime
                assert pin.target_images == member.target_images
                registrations[member.worker_id] = WorkerRegistration(
                    worker_id=member.worker_id, instance_id="process", target_id=member.target_id,
                    scope=config.scope, runtime=member.runtime, target_images=pin.target_images,
                    gpus=tuple(GpuInfo(index=int(i), name="H100", uuid=u) for i, u in member.devices),
                )
            monkeypatch.setattr(listener, "workers", lambda: tuple(registrations.values()))
            monkeypatch.setattr(listener, "is_connected", lambda worker: worker in registrations)
            assert app.sandbox._worker() == registrations["cpu"]
            assert app.cv_compute is None
            assert [w["worker"] for w in app.gpu.inventory()["workers"]] == ["gpu"]
            assert app.targets.target_profiles == {"compile": ("tools",), "compare": ("deploy", "export", "alias")}
            for name, worker in inventory.targets.items():
                assert app.targets._registration(worker) == registrations[worker.worker_id]
                with pytest.raises(ValueError):
                    app.targets._registration(replace(worker, image="other@sha256:" + "2" * 64))
            registrations["gpu"] = replace(registrations["gpu"], target_images=(_IMAGE,))
            with pytest.raises(ValueError):
                app.targets._registration(inventory.targets["compare"])
        finally:
            await app.close_resources()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_target_only_placement_never_enables_scratch_or_training(tmp_path, kind):
    data = _shared(tmp_path)
    worker = data["workers"][kind]
    worker.pop("image", None)
    worker["capabilities"] = ["targets"]
    data["workers"] = {kind: worker}
    data["targets"] = {k: v for k, v in data["targets"].items() if v["worker"] == kind}
    _write(tmp_path, data)
    inventory = load_inventory(tmp_path / "execution")
    assert inventory.cpu is None and inventory.select("targets") == (kind,)
    inventory.check_routes(pytorch=False, training=False)


@pytest.mark.parametrize("bad", [
    "downgrade", "dedicated", "wrong_role", "duplicate_role", "unused_profile", "bad_profile",
    "no_architecture", "unreachable", "undeclared", "malformed", "wrong_device", "no_scratch",
])
def test_reject_ambiguous_shared_grants(tmp_path, bad):
    data = _shared(tmp_path)
    cpu, gpu = data["workers"].values()
    if bad == "downgrade":
        data["schema"] = "khai.workers.v1"
    elif bad == "dedicated":
        gpu["runtime"] = "openshell-target"
    elif bad == "wrong_role":
        cpu["capabilities"].append("training")
    elif bad == "duplicate_role":
        gpu["capabilities"].append("targets")
    elif bad == "unused_profile":
        gpu["environments"]["hidden"] = _IMAGE
    elif bad == "bad_profile":
        gpu["environments"]["export"] = ["latest"]
    elif bad == "no_architecture":
        del gpu["architecture"]
    elif bad == "unreachable":
        del data["targets"]["compare"]
    elif bad == "undeclared":
        gpu["capabilities"].remove("targets")
    elif bad == "malformed":
        cpu["capabilities"] = [[]]
    elif bad == "wrong_device":
        data["targets"]["compare"]["device"] = 1
    elif bad == "no_scratch":
        cpu["capabilities"] = ["targets"]
    _write(tmp_path, data)
    with pytest.raises(ValidationError):
        load_inventory(tmp_path / "execution")


@pytest.mark.parametrize("bad", [
    {"KHAI_WORKER_TRANSPORT": ""}, {"KHAI_WORKER_TRANSPORT": "wss"}, {"KHAI_WORKER_TRANSPORT": "mtls"},
    {"KHAI_EXECUTION_TLS_CA": "/worker/ca.pem"}, {"KHAI_CPU_WORKER_SHA256": "a" * 64},
    {"KHAI_TARGET_TLS_CERT": "/worker/worker.pem"}, {"KHAI_WORKER_TLS_KEY": "/worker/key.pem"},
])
def test_ws_never_ignores_tls_settings_or_unknown_transports(tmp_path, bad):
    with pytest.raises(ValidationError):
        configured(tmp_path, **{**_ws_env(tmp_path), **bad})


@pytest.mark.parametrize("transport", ["ws", "mtls"])
def test_unified_transport_must_match_inventory_before_opening_a_listener(tmp_path, tls, transport):
    data = _shared(tmp_path)
    env = _ws_env(tmp_path) if transport == "ws" else {**_env(tmp_path), "KHAI_WORKER_TRANSPORT": "mtls"}
    config = configured(tmp_path, **env)
    for pinned in (True, False):
        if not pinned:
            for member in data["workers"].values():
                member.pop("certificate_sha256")
            _write(tmp_path, data)
        inventory = load_inventory(tmp_path / "execution")
        if pinned != (transport == "mtls"):
            with pytest.raises(ValidationError, match="KHAI_WORKER_TRANSPORT"):
                factory._build_unified_listener(config, inventory, None)
        else:
            listener = factory._build_unified_listener(config, inventory, None)
            assert not listener.open_enrollment
            for member in inventory.members:
                binding = listener.binding(member.worker_id)
                assert binding.trusted_ws == (transport == "ws")
                assert binding.runtime == member.runtime and binding.gpu_devices == member.devices
                assert binding.target_images == member.target_images
    assert tls.call_count == int(transport == "mtls")


def test_gateway_refuses_saved_transport_that_conflicts_with_explicit_choice(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("systemconfig: {KHAI_WORKER_TRANSPORT: ws}\n")
    start = Mock(side_effect=AssertionError("must not replace mTLS with ws"))
    monkeypatch.setattr("uvicorn.run", start)
    stderr = io.StringIO()
    status = main(
        ["gateway", "serve"], stderr=stderr, environment={
            "KHAI_WORK_DIR": str(tmp_path), "KHAI_ENV_FILE": str(tmp_path / "no.env"),
            "KHAI_WORKER_TRANSPORT": "mtls", "KHAI_EXECUTION_MODE": "openshell",
        },
    )
    assert status == 1 and "KHAI_WORKER_TRANSPORT" in stderr.getvalue()
    start.assert_not_called()
