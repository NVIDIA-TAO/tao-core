# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulated OpenShell service for the portable qualification subprocess only.

Keep the worker bootstrap, WebSocket, runtime, SDK and journals intact. CPU commands use
the confined workspace fixture. GPU and target commands only get simulated replies.
"""

import argparse
import json
import platform
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

from khai.core.contracts.worker_channels import GpuInfo
from khai.integrations.compute.workers import bootstrap, gpu_policy
from khai.tests.integrations.integration.test_cpu_channel import HOST
from khai.tests.integrations.integration.test_cpu_workspace import WorkspaceService
from khai.tests.integrations.integration.test_openshell_cpu import sdk, wire
from khai.tests.integrations.integration.test_openshell_gpu import GpuService
from khai.tests.integrations.integration.test_openshell_qualification import _CUDA, _DELAY, _TRANSFORM


class SimulatedService(WorkspaceService):
    def __init__(self, config):
        super().__init__(config.state_dir.parent / f"simulated-{uuid4().hex}")
        self.client._endpoint = f"{HOST}:17670"
        self.devices = tuple((config.gpu_devices or {}).values())

    def CreateSandbox(self, request, timeout):
        super().CreateSandbox(request, timeout)
        self.current.metadata.id = uuid4().hex
        self.current.status.main_process_instance_id = uuid4().hex
        self.stopped.clear()
        return wire.SandboxResponse(sandbox=self.current)

    def ExecSandbox(self, request, timeout):
        assert request.sandbox == self.current.metadata.name and request.no_login_shell
        app = self.current.metadata.labels["app"]
        if app == "khai-cpu":
            yield from super().ExecSandbox(request, timeout)
            return
        docker = self.current.spec.template.driver_config["docker"]
        paths = {m["target"]: Path(m["source"]) for m in docker["mounts"] if m["type"] == "bind"}
        if app == "khai-gpu":
            for event in GpuService.ExecSandbox(self, request, timeout):
                if event.HasField("stdout") and request.workdir == "/sandbox/work":
                    if json.loads(request.command[-1]).get("interpreter") == "python":
                        assert (paths["/khai-command"] / "script").read_text() == _CUDA
                        frame = json.loads(event.stdout.data)
                        frame.update(stdout="3.0\n", stdout_bytes=4)
                        event.stdout.data = (json.dumps(frame) + "\n").encode()
                yield event
            return
        assert app == "khai-target"
        if request.command[:4] == ["python3", "-I", "-S", "-B"]:
            assert json.loads(request.command[-1])["uuids"] == list(self.devices)
            cdi = list(docker["cdi_devices"]) if "cdi_devices" in docker else []
            assert cdi == [f"nvidia.com/gpu={u}" for u in self.devices]
            output = b"khai.gpu-ready.v1\n"
        else:
            assert list(request.command) == ["python3", "-I", "-B", "/khai-command/launch.py", "--openshell"]
            assert request.workdir == "/work" and not request.environment
            command = paths["/khai-command"]
            manifest = json.loads((command / "command.json").read_text())
            assert manifest["gpu"] == bool(self.devices)
            identity = None
            if self.devices:
                identity = {
                    "gpu": "NVIDIA H100", "compute_capability": "9.0",
                    "gpu_uuid": UUID(self.devices[0][4:]).hex,
                }
            output = b"khai.target.ready\n"
            if manifest["interpreter"] == "probe":
                facts = {"architecture": platform.machine(), "cuda": bool(self.devices), **(identity or {})}
                output += json.dumps(facts).encode()
            else:
                assert manifest["interpreter"] == "python" and manifest["expected_gpu"] == identity
                script = (command / "script").read_text()
                if script == _DELAY:
                    assert self.stopped.wait(45)
                    return
                assert script == _TRANSFORM and not (paths["/work"] / "session.txt").exists()
                data = (paths["/inputs"] / "input.bin").read_bytes()
                (paths["/work"] / "output.bin").write_bytes(data[::-1])
                output += b"target-ok\n"
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=output))
        yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = bootstrap.load_configuration(parser.parse_args().config)
    if config.host != HOST or not config.target_images:
        parser.error("Simulated qualification needs a local shared worker")
    service = SimulatedService(config)
    devices = tuple(
        GpuInfo(index=int(index), name="NVIDIA H100", uuid=device)
        for index, device in (config.gpu_devices or {}).items()
    )
    with (
        patch.object(sdk.SandboxClient, "from_active_cluster", return_value=service.client),
        patch.object(gpu_policy, "check_gpu_inventory", return_value=devices),
    ):
        return bootstrap.main()


if __name__ == "__main__":
    raise SystemExit(main())
