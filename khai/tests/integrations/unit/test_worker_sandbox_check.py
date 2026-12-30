# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The check for whoever sets up a worker: it does all that an agent step needs of a sandbox, and says what
does not work. An OpenShell gateway of the tests makes the sandbox, and its scripts run on this machine under
the launcher's real limits."""

import pytest
from openshell_support import OpenShellHere, sandboxes_here

from khai.core.errors import ProviderError
from khai.integrations.compute.workers import sandbox_check, sandboxes
from khai.integrations.compute.workers.sandbox_check import main
from khai.integrations.sandbox import openshell

pytest.importorskip("openshell")  # each sandbox's spec is made of the types of the SDK

IMAGE = "cv@sha256:" + "a" * 64
# What the script of the check uses of PyTorch: multiplying two matrices of ones.
TORCH = """
__version__ = "9.9"

class ones:
    def __init__(self, rows, columns, device): self.size = rows
    def __matmul__(self, other): return self
    def sum(self): return self.size**3 + WRONG

class cuda:
    get_device_name = staticmethod(lambda number: f"GPU of the tests {number}")
"""


class Docker:
    def __init__(self, endpoint):
        assert endpoint == "unix:///var/run/docker.sock"

    def info(self):
        return {"ServerVersion": "29.6.2", "DiscoveredDevices": [{"Source": "cdi", "ID": "nvidia.com/gpu=0"}]}

    def close(self):
        pass


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    sandboxes_here(tmp_path / "sandbox", monkeypatch)
    for module in (sandbox_check, sandboxes):
        monkeypatch.setattr(module, "PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(sandboxes, "MAX_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(sandboxes, "COUNT_GPUS", "")  # there is no GPU in a test
    monkeypatch.setattr(sandbox_check, "configure_logging", lambda: None)  # it would change every other test
    gateway = OpenShellHere()
    gateway.close = lambda: None  # one gateway for each client that is made
    monkeypatch.setattr(openshell, "_active_gateway", lambda **options: gateway)
    monkeypatch.setattr(sandbox_check, "DockerRuntime", Docker)
    yield gateway
    gateway.end()


@pytest.fixture
def checked(tmp_path, gateway, capsys):
    """Run the check with its files in a folder of this test: its exit code, and the lines that it printed."""
    folder = tmp_path / "data"
    folder.mkdir()

    def run(*options):
        code = main([IMAGE, "--folder", str(folder), *options])
        assert list(folder.iterdir()) == [] and gateway.sandboxes == {}  # it leaves nothing behind
        return code, capsys.readouterr().out.splitlines()

    return run


def test_a_machine_that_runs_the_scripts_of_agents(gateway, checked):
    code, said = checked()
    assert code == 0
    assert said[1:] == [
        "The sandbox is ready",
        "A file got into the sandbox, and one came back",
        "The sandbox is deleted",
        "Agents can run scripts here",
    ]
    assert [one.workspace for one in gateway.created] == ["default"]


def test_each_gpu_computes_something(tmp_path, gateway, checked):
    (tmp_path / "sandbox" / "torch.py").write_text("WRONG = 0\n" + TORCH)
    code, said = checked("--gpus", "1, 3")
    assert code == 0 and said[1] == "The sandbox is ready, and CUDA sees its GPUs (2)"
    assert said[2:4] == [
        f"PyTorch 9.9 computed on GPU {number}, GPU of the tests {number}" for number in (0, 1)
    ]
    (spec,) = gateway.specs.values()
    assert list(spec.template.driver_config["docker"]["cdi_devices"]) == [
        "nvidia.com/gpu=1",
        "nvidia.com/gpu=3",
    ]


def test_a_gpu_that_computes_something_wrong(tmp_path, checked):
    (tmp_path / "sandbox" / "torch.py").write_text("WRONG = 1\n" + TORCH)
    code, said = checked("--gpus", "0")
    assert code == 1 and said[-1] == (
        "Agents cannot run scripts here: The script failed: GPU 0 computed something wrong"
    )


def test_a_file_that_comes_back_changed_is_told(checked, monkeypatch):
    monkeypatch.setattr(sandbox_check, "SCRIPT", "\nopen('copy', 'w').write('something else')")
    code, said = checked()
    assert code == 1 and said[-1] == (
        "Agents cannot run scripts here: The file that came back is another one"
    )


def test_an_image_without_pytorch_can_do_with_cuda_alone(checked):
    code, said = checked("--gpus", "0")
    assert code == 0 and said[2] == "The image has no PyTorch, so nothing was computed"


def test_it_says_why_openshell_makes_no_sandbox(gateway, checked):
    gateway.not_ready = RuntimeError("no such device: nvidia.com/gpu=7")
    code, said = checked("--gpus", "7")
    assert code == 1 and "Agents cannot run scripts here: No sandbox could be started" in said[-1]
    assert "no such device: nvidia.com/gpu=7" in said[-1]


def test_a_sandbox_that_is_not_deleted_is_told(tmp_path, gateway, monkeypatch, capsys):
    monkeypatch.setattr(sandbox_check, "DELETE_SECONDS", 0.2)
    monkeypatch.setattr(sandboxes.WorkerSandboxes.settle, "__defaults__", (0.1,))
    gateway.slow = True
    assert main([IMAGE, "--folder", str(tmp_path)]) == 1
    assert "OpenShell did not delete it within 0 seconds" in capsys.readouterr().out


@pytest.mark.parametrize(
    "image, options, why",
    [
        ("cv:latest", (), "A container image must include a SHA-256 digest"),
        (IMAGE, ("--gpus", "all"), "The GPUs of a sandbox are named by their numbers"),
        (IMAGE, ("--folder", "/not/there"), "No such file or directory"),
    ],
)
def test_what_it_cannot_check_it_refuses(tmp_path, gateway, capsys, image, options, why):
    assert main([image, "--folder", str(tmp_path), *options]) == 1
    assert why in capsys.readouterr().out and gateway.created == []


def test_a_machine_without_openshell(tmp_path, gateway, monkeypatch, capsys):
    monkeypatch.setattr(openshell, "missing", lambda: "no OpenShell gateway was found: FileNotFoundError")
    assert main([IMAGE, "--folder", str(tmp_path)]) == 1
    assert capsys.readouterr().out == "Agents cannot run scripts here: no OpenShell gateway was found\n"


def test_a_machine_whose_docker_cannot_be_used(tmp_path, gateway, monkeypatch, capsys):
    def no_docker(endpoint):
        raise ProviderError("docker_unavailable", "Cannot connect to Docker")

    monkeypatch.setattr(sandbox_check, "DockerRuntime", no_docker)
    assert main([IMAGE, "--folder", str(tmp_path)]) == 1
    said = capsys.readouterr().out
    assert said.startswith("Agents cannot run scripts here: its Docker cannot be used: ")
    assert "Cannot connect to Docker" in said and gateway.created == []


def test_it_deletes_what_an_earlier_check_has_left_and_nothing_else(tmp_path, gateway, checked):
    checked()
    (before,) = gateway.created
    gateway.add("left-by-a-check", site=before.labels["site"], gateway="1")
    gateway.add("of-the-worker", site="0123456789abcdef", gateway="1")
    assert main([IMAGE, "--folder", str(tmp_path / "data")]) == 0
    assert set(gateway.sandboxes) == {"of-the-worker"}
