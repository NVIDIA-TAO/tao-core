# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named worker inventory, profile routing and exact hardware approvals."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.contracts.targets import GPU_WIRE_SCHEMA, TARGET_PAGE_SIZE, WIRE_SCHEMA
from khai.core.errors import ValidationError
from khai.integrations.sandbox import targets
from khai.integrations.sandbox.target_worker import _validate


def _image(letter):
    return "test.example/runtime@sha256:" + letter * 64


@pytest.fixture
def inventory(tmp_path):
    root = tmp_path / "targets"
    root.mkdir(mode=0o700)
    for name in ("known_hosts", "identity", "targets.json"):
        path = root / name
        path.write_text("fixture")
        path.chmod(0o600)
    cpu = {"worker": "lab", "resource": "cpu", "environments": ["py"]}
    gpu = {"worker": "lab", "resource": "gpu", "device": 0, "environments": ["deploy", "py"]}
    config = {
        "schema": "khai.targets.v2",
        "workers": {
            "lab": {
                "host": "worker@lab",
                "architecture": "x86_64",
                "environments": {"py": _image("a"), "deploy": _image("b")},
            },
            "jetson": {
                "host": "worker@board",
                "architecture": "aarch64",
                "environments": {"deploy": _image("c")},
            },
        },
        "targets": {
            "cpu-prep": cpu,
            "a100-0": {**gpu, "gpu_type": "A100"},
            "h100-1": {**gpu, "gpu_type": "H100", "device": 1},
            "h100-2": {**gpu, "gpu_type": "H100", "device": 2},
            "thor-0": {**gpu, "worker": "jetson", "environments": ["deploy"], "gpu_type": "Thor"},
        },
    }

    def load():
        (root / "targets.json").write_text(json.dumps(config))
        return targets.TargetExecution(root)

    return SimpleNamespace(root=root, config=config, load=load)


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(calls=[], launches=[], update={})

    async def transfer(worker, message, files, staging, stop):
        _validate(message)
        reply = {"cleanup": "confirmed", "exit_code": 0, "artifacts": []}
        if message["interpreter"] == "probe":
            state.calls.append((worker.worker_id, worker.device, worker.environment))
            info = {"architecture": worker.architecture, "cuda": worker.device is not None}
            if worker.device is not None:
                name = (
                    "NVIDIA Jetson AGX Thor"
                    if worker.worker_id == "jetson"
                    else ("NVIDIA H100 PCIe" if worker.device else "NVIDIA A100 80GB PCIe")
                )
                info.update(gpu=name, compute_capability="9.0", gpu_uuid=f"{worker.device + 1:032x}")
            info.update(state.update)
            return {**reply, "stdout": json.dumps(info)}
        state.launches.append(message)
        return {**reply, "stdout": "done"}

    monkeypatch.setattr(targets, "transfer", transfer)
    return state


async def _approve(controller, target, **kwargs):
    args = {"target": target, "argv": ["run", "a; b"], **kwargs}
    request = await controller.request("owner", "argv", args)
    controller.store.decide(request["approval_id"], True)
    return {**args, "approval_id": request["approval_id"]}


async def _launch(controller, arguments):
    return await controller.execute("owner", "argv", arguments, lambda e: None, asyncio.Event())


def test_documented_optimization_inventory(inventory):
    example = Path(__file__).parents[3] / "examples" / "optimization" / "targets.json"
    (inventory.root / "targets.json").write_bytes(example.read_bytes())
    devices = targets.workers(inventory.root)
    assert set(devices) == {"cpu-prep", "a100-0", "h100-0", "h100-1", "thor-0", "orin-0"}
    assert devices["cpu-prep"].device is None
    assert devices["a100-0"].environment == "khai-deploy"
    assert devices["h100-0"].host == devices["h100-1"].host
    assert [devices[f"h100-{i}"].device for i in range(2)] == [0, 1]
    for target in ("thor-0", "orin-0"):
        assert devices[target].architecture == "aarch64"
        assert devices[target].image != devices["a100-0"].image


def test_discovery_and_pinning_on_different_platforms(inventory, backend):
    controller = inventory.load()
    profiles = controller.target_profiles
    assert profiles["a100-0"] == ("deploy", "py") and profiles["thor-0"] == ("deploy",)
    profiles.clear()
    info = asyncio.run(controller.describe("operator", refresh=True))
    assert len(info) == 5 and all(row["available"] for row in info.values())
    assert "worker@" not in json.dumps(info)
    assert info["thor-0"]["architecture"] == "aarch64"
    assert info["thor-0"]["image"] == _image("c")
    assert info["a100-0"]["image"] == _image("b")
    assert info["h100-2"]["device"] == 2
    assert info["cpu-prep"]["resource"] == "cpu"
    single = asyncio.run(controller.describe("owner", target="h100-1", environment="py", refresh=True))
    assert set(single) == {"h100-1"} and single["h100-1"]["image"] == _image("a")
    for name in info:
        args = asyncio.run(_approve(controller, name))
        result = asyncio.run(_launch(controller, args))
        assert result["target"] == name and result["worker_id"] == info[name]["worker_id"]
        assert result["exit_code"] == 0 and result["environment"] == info[name]["environment"]
        msg = backend.launches[-1]
        assert msg["image"] == info[name]["image"] and msg["device"] == info[name]["device"]
        if msg["device"] is None:
            assert msg["schema"] == WIRE_SCHEMA and "expected_gpu" not in msg
        else:
            assert (
                msg["schema"] == GPU_WIRE_SCHEMA
                and msg["expected_gpu"]["gpu"] == info[name]["runtime"]["gpu"]
            )


def test_discovery_pages_preserve_all_devices(inventory, backend):
    entries = inventory.config["targets"]
    for n in range(10):
        entries[f"device-{n}"] = {**entries["h100-1"], "device": n + 3}
    controller = inventory.load()
    first = asyncio.run(controller.describe("owner", cursor=0))
    assert len(first) == TARGET_PAGE_SIZE
    second = asyncio.run(controller.describe("owner", cursor=TARGET_PAGE_SIZE))
    assert list(first) + list(second) == list(entries)
    assert not backend.calls
    for item in (*first.values(), *second.values()):
        assert not item["available"] and not item["cached"] and item["readiness"] == "unknown"
        assert "runtime" not in item and "connected" not in item
    live = asyncio.run(controller.describe("operator", cursor=0, refresh=True))
    assert len(live) == len(backend.calls) == TARGET_PAGE_SIZE
    assert all(item["available"] for item in live.values())


def test_only_successful_runtime_is_cached_per_device_and_profile(inventory, backend, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(targets, "time", SimpleNamespace(monotonic=lambda: now))
    backend.update = {"packages": {"onnx": "1.20"}, "tensorrt": "10.16", "tools": {"trtexec": "10.16"}}
    controller = inventory.load()

    def discover(target="h100-1", **options):
        return asyncio.run(controller.describe("owner", target=target, **options))[target]

    assert discover()["readiness"] == "unknown"
    fresh = discover(refresh=True)
    assert fresh["available"] and fresh["readiness"] == "ready" and not fresh["cached"]
    assert "cache_age_seconds" not in fresh and "connected" not in fresh
    fresh["runtime"]["packages"].clear()
    now += 59
    cached = discover(environment="deploy")
    assert cached["cached"] and cached["cache_age_seconds"] == 59
    assert cached["runtime"]["tools"]["trtexec"] == cached["runtime"]["tensorrt"] == "10.16"
    assert cached["runtime"]["packages"] == {"onnx": "1.20"}
    cached["runtime"]["packages"].clear()
    assert discover()["runtime"]["packages"] == {"onnx": "1.20"}
    assert discover(environment="py")["readiness"] == discover("h100-2")["readiness"] == "unknown"
    now += 1
    expired = discover()
    assert expired["readiness"] == "unknown" and "runtime" not in expired
    assert backend.calls == [("lab", 1, "deploy")]
    assert discover(refresh=True)["available"]
    backend.update = {"cuda": False}
    failed = discover(refresh=True)
    assert failed["error"] == "capability_mismatch" and failed["readiness"] == "unavailable"
    assert not failed["available"] and not failed["cached"]
    assert discover()["readiness"] == "unknown" and len(backend.calls) == 3


def test_warm_cache_never_authorizes_a_job_or_skips_a_live_check(inventory, backend):
    controller = inventory.load()
    target = "h100-1"

    def discover(**options):
        return asyncio.run(controller.describe("owner", target=target, **options))[target]

    assert discover(refresh=True)["available"]
    backend.update = {"cuda": False}
    with pytest.raises(ValidationError, match="unavailable"):
        asyncio.run(_approve(controller, target))
    assert discover()["readiness"] == "unknown"
    backend.update = {}
    job = asyncio.run(_approve(controller, target))
    assert discover()["cached"]
    backend.update = {"cuda": False}
    assert asyncio.run(_launch(controller, job))["error"] == "capability_mismatch"
    assert discover()["readiness"] == "unknown"
    assert len(backend.calls) == 4 and not backend.launches


def test_aliases_reuse_only_matching_runtime_facts_across_sessions(inventory, backend):
    entries = inventory.config["targets"]
    entries["deploy-only"] = {**entries["h100-1"], "environments": ["deploy"]}
    entries["wrong-gpu"] = {**entries["deploy-only"], "gpu_type": "A100"}
    backend.update = {"packages": {"torch": "2.6"}, "seconds_remaining": 90, "inputs": ["private"]}
    controller = inventory.load()
    asyncio.run(controller.describe("alice", target="h100-1", refresh=True))
    rows = asyncio.run(controller.describe("bob"))
    matching = rows["deploy-only"]
    assert matching["cached"] and matching["runtime"]["packages"] == {"torch": "2.6"}
    assert matching["environments"] == ["deploy"]
    assert "private" not in json.dumps(rows) and "seconds_remaining" not in rows["h100-1"]["runtime"]
    assert not rows["wrong-gpu"]["available"] and rows["wrong-gpu"]["error"] == "capability_mismatch"
    assert len(backend.calls) == 1


def test_ssh_cache_rechecks_local_trust_and_inventory(inventory, backend):
    controller = inventory.load()
    target = "cpu-prep"

    def discover(**options):
        return asyncio.run(controller.describe("owner", target=target, **options))[target]

    assert discover(refresh=True)["available"] and discover()["cached"]
    (inventory.root / "known_hosts").write_text("changed")
    assert discover()["readiness"] == "unknown"
    assert discover(refresh=True)["available"]
    inventory.config["workers"]["lab"]["environments"]["py"] = _image("d")
    replacement = inventory.load()
    assert discover()["error"] == discover(refresh=True)["error"] == "inventory_changed"
    new = asyncio.run(replacement.describe("owner", target=target))[target]
    assert new["image"] == _image("d") and new["readiness"] == "unknown"
    assert len(backend.calls) == 2


@pytest.mark.parametrize(
    "opts",
    [
        {"target": "missing"},
        {"target": "thor-0", "environment": "py"},
        {"environment": "deploy"},
        {"target": "a100-0", "cursor": 1},
        {"cursor": True},
        {"cursor": -1},
        {"cursor": 30},
        {"refresh": 1},
    ],
)
def test_unknown_selection_never_probes(inventory, backend, opts):
    with pytest.raises(ValidationError, match="Invalid target"):
        asyncio.run(inventory.load().describe("owner", **opts))
    assert not backend.calls


@pytest.mark.parametrize(
    "change",
    [
        {"device": None},
        {"worker": "missing"},
        {"resource": "edge"},
        {"gpu_type": " "},
        {"device": False},
        {"device": -1},
        {"device": 256},
        {"device": "0"},
        {"gpu_type": None},
        {"environments": ["deploy", "deploy"]},
        {"environments": ["undefined"]},
        {"environments": []},
        {"host": "new@destination"},
        {"environments": ["py", []]},
    ],
)
def test_bad_gpu_target_fails_on_load(inventory, change):
    inventory.config["targets"]["a100-0"].update(change)
    with pytest.raises(ValidationError):
        inventory.load()


@pytest.mark.parametrize("key", ["host_cpu", "pytorch", "scratch", "-arg", "host@address", "a/b", "x" * 65])
def test_ambiguous_names_rejected(inventory, key):
    entries = inventory.config["targets"]
    entries[key] = entries["a100-0"]
    with pytest.raises(ValidationError):
        inventory.load()


def test_strict_schema_and_cpu_resource(inventory):
    inventory.config["schema"] = "khai.targets.v3"
    with pytest.raises(ValidationError):
        inventory.load()
    inventory.config["schema"] = "khai.targets.v2"
    inventory.config["targets"]["cpu-prep"]["device"] = 0
    with pytest.raises(ValidationError):
        inventory.load()
    del inventory.config["targets"]["cpu-prep"]["device"]
    inventory.load()
    path = inventory.root / "targets.json"
    path.write_text(path.read_text().replace('"device": 0', '"device": 1, "device": 0'))
    with pytest.raises(ValidationError):
        targets.TargetExecution(inventory.root)


def test_profile_and_device_cannot_change_after_operator_review(inventory, backend):
    controller = inventory.load()
    job = asyncio.run(_approve(controller, "a100-0", environment="py"))
    grant = job["approval_id"]
    manifest = controller.store.inspect(grant)["manifest"]
    assert manifest["image"] == _image("a") and manifest["environment"] == "py"
    assert manifest["expected_gpu"]["gpu_uuid"] == "0" * 31 + "1"
    assert manifest["resource_id"] and manifest["device"] == 0
    assert manifest["schema"] == "khai.target-manifest.v2"
    for change in ({"target": "h100-1"}, {"environment": "deploy"}, {"environment": None}):
        with pytest.raises(ValidationError):
            asyncio.run(_launch(controller, {**job, **change}))
    images = inventory.config["workers"]["lab"]["environments"]
    images["py"] = _image("d")
    with pytest.raises(ValidationError):
        asyncio.run(_launch(inventory.load(), job))
    images["py"] = _image("a")
    reopened = inventory.load()
    _, saved = asyncio.run(reopened.resolve("owner", grant))
    assert saved["environment"] == "py"
    assert asyncio.run(_launch(reopened, saved))["exit_code"] == 0
    assert len(backend.launches) == 1


@pytest.mark.parametrize(
    "drift",
    [
        {"gpu_uuid": "a" * 32},
        {"gpu_uuid": None},
        {"gpu": "NVIDIA A100 SXM"},
        {"compute_capability": "8.6"},
        {"architecture": "other"},
        {"gpu": "different"},
    ],
)
def test_failed_device_recheck_launches_no_user_code(inventory, backend, drift):
    controller = inventory.load()
    job = asyncio.run(_approve(controller, "a100-0"))
    backend.update = drift
    result = asyncio.run(_launch(controller, job))
    assert result["error"] in ("gpu_identity_mismatch", "capability_mismatch")
    assert not backend.launches
    with pytest.raises(ValidationError):
        asyncio.run(_launch(controller, job))


def test_misconfigured_board_is_unavailable_without_fallback(inventory, backend):
    inventory.config["targets"]["thor-0"]["gpu_type"] = "Orin"
    controller = inventory.load()
    rows = asyncio.run(controller.describe("operator", refresh=True))
    assert rows["h100-1"]["available"] and not rows["thor-0"]["available"]
    with pytest.raises(ValidationError):
        asyncio.run(_approve(controller, "thor-0"))
    assert not backend.launches


def test_distinct_devices_run_concurrently_alias_remains_blocked(inventory, backend, monkeypatch):
    entries = inventory.config["targets"]
    entries["train"] = {**entries["h100-1"], "environments": ["py"]}
    controller = inventory.load()
    original = targets.transfer
    started = set()
    release = asyncio.Event()

    async def wait(worker, message, *args):
        if message["interpreter"] != "probe":
            started.add(worker.device)
            await release.wait()
        return await original(worker, message, *args)

    async def run():
        jobs = [await _approve(controller, name) for name in ("h100-1", "h100-2", "train")]
        monkeypatch.setattr(targets, "transfer", wait)
        first = [asyncio.create_task(_launch(controller, job)) for job in jobs[:2]]
        try:
            for _ in range(100):
                if len(started) == 2:
                    break
                await asyncio.sleep(0.01)
            assert started == {1, 2}
            with pytest.raises(ValidationError):
                await _launch(controller, jobs[2])
            blocked = await controller.describe("owner", target="train")
            assert blocked["train"]["error"] == "device_reserved"
            current = (await controller.describe("owner", target="h100-1"))["h100-1"]
            assert not current["available"] and current["readiness"] == "unavailable"
            assert "runtime" not in current
        finally:
            release.set()
            results = await asyncio.gather(*first)
        assert all(r["exit_code"] == 0 for r in results)
        assert (await controller.describe("owner", target="h100-1"))["h100-1"]["cached"]
        assert (await _launch(controller, jobs[2]))["exit_code"] == 0

    asyncio.run(run())


def test_invalid_probe_does_not_hide_healthy_devices(inventory, backend, monkeypatch):
    transfer = targets.transfer

    async def incomplete(worker, message, files, staging, stop):
        result = await transfer(worker, message, files, staging, stop)
        if worker.worker_id == "jetson":
            result.pop("stdout")
        return result

    monkeypatch.setattr(targets, "transfer", incomplete)
    devices = asyncio.run(inventory.load().describe("operator", refresh=True))
    assert devices["thor-0"]["error"] == "probe_failed"
    assert devices["a100-0"]["available"]


def test_discovery_cannot_race_consumption_of_gpu_approval(inventory, backend, monkeypatch):
    controller = inventory.load()
    operator = targets.TargetExecution(inventory.root)
    transfer = targets.transfer
    started, release = asyncio.Event(), asyncio.Event()

    async def hold_probe(worker, message, files, staging, stop):
        if worker.device == 1 and message["interpreter"] == "probe":
            started.set()
            await release.wait()
        return await transfer(worker, message, files, staging, stop)

    async def run():
        job = await _approve(controller, "h100-1")
        monkeypatch.setattr(targets, "transfer", hold_probe)
        probing = asyncio.create_task(operator.describe("operator", target="h100-1", refresh=True))
        try:
            await asyncio.wait_for(started.wait(), 2)
            with pytest.raises(ValidationError):
                await _launch(controller, job)
            assert controller.store.inspect(job["approval_id"])["state"] == "approved"
            assert not backend.launches
            busy = await controller.describe("owner", target="h100-1")
            assert busy["h100-1"]["error"] == "device_reserved"
            other = await controller.describe("owner", target="h100-2", refresh=True)
            assert other["h100-2"]["available"]
        finally:
            release.set()
            await probing
        assert (await _launch(controller, job))["exit_code"] == 0
        assert len(backend.launches) == 1

    asyncio.run(run())
