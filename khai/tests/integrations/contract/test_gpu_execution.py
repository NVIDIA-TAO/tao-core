# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in script contract on a local Docker GPU, with a disposable registered WorkerService."""

import asyncio
import hashlib
import json
import os
import re
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding
from khai.integrations.compute.workers.bootstrap import worker_document
from khai.integrations.sandbox.gpu import GpuExecution
from khai.integrations.storage.local_datasets import DirectoryRef, directory


@asynccontextmanager
async def gpu_worker(
    root: Path, listener: HostWorkerListener, scope: AccessScope, worker_id: str = "gpu-test",
) -> AsyncIterator[WorkerRegistration]:
    """Register a fresh worker on the caller's local listener. Only root/data may be mounted."""
    assert listener.bind_host == "127.0.0.1" and listener.bound_port
    config = root / "worker.json"
    (root / "data").mkdir(mode=0o700, parents=True, exist_ok=True)
    doc = worker_document({
        "KHAI_HOST": listener.bind_host, "KHAI_HOST_PORT": str(listener.bound_port),
        "KHAI_TARGET_ROOT": str(root), "KHAI_USER_ID": scope.user_id, "KHAI_WORKSPACE_ID": scope.workspace_id,
    }, hostname=worker_id)
    with config.open("x") as stream:
        json.dump(doc, stream)
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-m", "khai.integrations.compute.workers.bootstrap", "--config", str(config),
        cwd=Path(__file__).resolve().parents[4],
        env={"HOME": str(root), "PATH": os.defpath, "PYTHONNOUSERSITE": "1"},
    )
    try:
        yield await listener.wait_for_worker(worker_id, timeout_seconds=30)
    finally:
        if process.returncode is None:
            process.terminate()
        try:
            assert await asyncio.wait_for(process.wait(), 30) == 0
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise


async def _check_interruption(gpu: GpuExecution) -> None:
    limited = await gpu.run("alice", "bash", "sleep 60", 1, (), None)
    assert limited["stopped"] == "timeout" and limited["cleanup"] == "confirmed"
    started = asyncio.Event()

    def observe(event):
        if "running-command" in event.get("output", ""):
            started.set()

    # A process stop waits for verified worker cleanup but leaves the grant usable.
    stop = asyncio.Event()
    process = asyncio.create_task(gpu.run_process(
        "alice", "bash", "echo running-command; sleep 60", 30, (), observe, stop,
    ))
    try:
        await asyncio.wait_for(started.wait(), 20)
    finally:
        stop.set()
        outcome = await process
    assert outcome["stopped"] == "cancelled" and outcome["cleanup"] == "confirmed"
    assert gpu.describe("alice")["available"]
    started.clear()

    # Wait for an actual script log frame, so cancellation exercises a live worker Job.
    task = asyncio.create_task(gpu.run("alice", "bash", "echo running-command; sleep 60", 30, (), observe))
    try:
        await asyncio.wait_for(started.wait(), 20)
        await gpu.cancel("alice")
        result = await task
        assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
        assert not gpu.describe("alice")["available"]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.gpu
@pytest.mark.integration
def test_registered_gpu_scripts_and_durable_artifacts(tmp_path):
    image = os.environ.get("KHAI_TEST_GPU_IMAGE", "")
    if not re.fullmatch(r".+@sha256:[a-f0-9]{64}", image):
        pytest.skip("Set KHAI_TEST_GPU_IMAGE to a cached, digest-pinned PyTorch image on a CUDA worker")

    async def scenario():
        scope = AccessScope(user_id="test", workspace_id="gpu-contract")
        binding = WorkerBinding(scope=scope, target_id="gpu-test", worker_id="gpu-test")
        listener = HostWorkerListener("127.0.0.1", 0, workers=(binding,))
        await listener.start()
        try:
            async with gpu_worker(tmp_path, listener, scope) as worker:
                assert worker.gpus
                root = tmp_path / "data"
                inputs = root / "read only"
                inputs.mkdir()
                source = inputs / "rows"
                source.write_text("3 7")
                with directory(inputs) as fd:
                    ref = DirectoryRef.of(inputs, fd)
                gpu = await asyncio.to_thread(GpuExecution, listener, scope, root / "gpu", image)
                try:
                    await gpu.prepare("alice", worker.worker_id, worker.gpus[0].index, 180, (ref,))
                    probe = gpu.describe("alice")
                    assert probe["available"] and probe["cuda"] and probe["packages"]["torch"]
                    assert probe["python_version"].startswith("3.") and probe["torch_cuda_version"]
                    assert not gpu.describe("bob")["available"]
                    events = []
                    result = await gpu.run("alice", "python", """
import errno, json, os, torch
from pathlib import Path
[root] = json.loads(os.environ['KHAI_INPUTS_JSON'])
assert os.statvfs(root).f_flag & os.ST_RDONLY
rows = Path(root, 'rows')
try:
    rows.write_text('changed')
except OSError as err:
    assert err.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
else:
    raise AssertionError('granted input was writable')
data = torch.tensor([int(x) for x in rows.read_text().split()], device='cuda')
Path('total').write_text(str(data.sum().item()))
print('computed on', data.device.type)
""", 60, (), events.append)
                    assert result["exit_code"] == 0 and result["cleanup"] == "confirmed", result
                    assert "computed on cuda" in result["stdout"] and source.read_text() == "3 7"
                    assert events and all(event["job_id"] == result["job_id"] for event in events)
                    verify = await gpu.run(
                        "alice", "bash", 'test "$(cat total)" = 10 && cat total', 30, ("total",), None,
                    )
                    assert verify["exit_code"] == 0 and verify["cleanup"] == "confirmed", verify
                    assert verify["stdout"] == "10" and verify["job_id"] != result["job_id"]
                    [published] = verify["artifacts"]
                    assert published["sha256"] == hashlib.sha256(b"10").hexdigest()
                    await _check_interruption(gpu)
                    await gpu.release("alice")
                    assert not gpu.active("alice") and not list((root / "gpu/scratch").iterdir())
                    assert not list((root / "gpu/commands").iterdir()) and not await gpu.artifacts("bob")
                    [saved] = await gpu.artifacts("alice")
                    assert saved["id"] == published["id"] and Path(saved["path"]).read_text() == "10"
                finally:
                    await gpu.close()
        finally:
            await listener.close()

    asyncio.run(scenario())
