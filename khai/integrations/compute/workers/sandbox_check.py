# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A check for whoever sets up a worker: does the OpenShell of this machine run the scripts of agents?

    <KHAI_TARGET_ROOT>/venv/bin/python -m khai.integrations.compute.workers.sandbox_check IMAGE --gpus 0

It does what an agent step needs, with the worker's own code: it makes a sandbox with the image and the GPUs,
lets a script read a file of this machine, compute on each GPU and write a file, gets that file back, and
deletes the sandbox. It needs no gateway and no plan. The sandboxes of the worker that runs here stay as they
are. It does not ask whether a step uses the GPUs: take free ones.
"""

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, project_handle
from khai.core.contracts.jobs import BindMount, ContainerSpec, ResourceRequirements
from khai.core.contracts.sandboxes import MAX_PART_BYTES, CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ProviderError
from khai.integrations.compute.workers.bootstrap import configure_logging
from khai.integrations.compute.workers.docker import DockerRuntime
from khai.integrations.compute.workers.sandboxes import WorkerSandboxes, unavailable
from khai.integrations.compute.workers.settings import DEFAULT_DOCKER_ENDPOINT

# Only a name, so that these sandboxes are not a worker's. The next check deletes what this one leaves.
STATE_DIR = Path("/khai/sandbox-check")
SCRIPT_SECONDS, DELETE_SECONDS, PAUSE_SECONDS = 300, 120.0, 0.5
# Behind a line that sets GIVEN, the file to copy, and GPUS, how many there are.
SCRIPT = """
import shutil, sys
shutil.copyfile(GIVEN, "copy")
try:
    import torch
except ImportError:
    torch = None
    if GPUS:
        print("The image has no PyTorch, so nothing was computed")
for number in range(GPUS if torch else 0):
    ones = torch.ones(512, 512, device=f"cuda:{number}")
    if int((ones @ ones).sum()) != 512**3:
        sys.exit(f"GPU {number} computed something wrong")
    print(f"PyTorch {torch.__version__} computed on GPU {number}, {torch.cuda.get_device_name(number)}")
"""


async def check(image: str, gpus: tuple[str, ...], folder: Path) -> None:
    """Do it, and print each step. ``folder``: an empty one of this machine. ``KhaiError`` says what does not
    work."""
    given = folder / "given"
    given.write_text("a file of this machine\n")
    container = ContainerSpec(
        image=image,
        argv=("true",),  # there is no container: the sandbox only gets what one would have
        mounts=(BindMount(source=str(folder), target=str(folder)),),
        resources=ResourceRequirements(gpu_devices=gpus),
    )
    scope = AccessScope(user_id="check", workspace_id="check")
    key = ProjectKey(scope=scope, target_id="check", plan_id="check", project_id="sandbox")
    handle = project_handle(ProjectSpec(key=key, container=container))
    script = f"GIVEN, GPUS = {str(given)!r}, {len(gpus)}{SCRIPT}"
    code = CodeRun(run_id="check", interpreter="python", script=script, timeout_seconds=SCRIPT_SECONDS)
    sandboxes = WorkerSandboxes(STATE_DIR)
    try:
        _say("Making a sandbox. This takes long when OpenShell has to fetch the image first")
        await _until(lambda: sandboxes.open(handle, container))
        _say(f"The sandbox is ready{f', and CUDA sees its GPUs ({len(gpus)})' if gpus else ''}")
        sandboxes.run(handle, code)
        await _until(lambda: sandboxes.result(handle, code.run_id).ended)
        _say(_printed(sandboxes.result(handle, code.run_id)))
        copy = await sandboxes.read(handle, FilePart(path="copy", offset=0, size=MAX_PART_BYTES))
        if copy != given.read_bytes():
            raise ProviderError("sandbox_check_failed", "The file that came back is another one")
        _say("A file got into the sandbox, and one came back")
        try:
            await asyncio.wait_for(_until(lambda: sandboxes.gone(handle)), DELETE_SECONDS)
        except asyncio.TimeoutError:
            raise ProviderError(
                "sandbox_check_failed", f"OpenShell did not delete it within {DELETE_SECONDS:.0f} seconds"
            ) from None
        _say("The sandbox is deleted")
    finally:
        await sandboxes.close()


def _printed(result: CodeResult) -> str:
    if result.exit_code != 0:
        why = result.stderr.strip() or result.stopped or f"exit code {result.exit_code}"
        raise ProviderError("sandbox_check_failed", f"The script failed: {why}")
    return result.stdout.strip()


async def _until(ask: Callable[[], bool]) -> None:
    while not ask():
        await asyncio.sleep(PAUSE_SECONDS)


def _say(text: str) -> None:
    if text:
        print(text, flush=True)


def _unavailable(docker_endpoint: str) -> str | None:
    """What a worker would find here when it starts, without waiting for OpenShell."""
    try:
        runtime = DockerRuntime(docker_endpoint)
    except KhaiError as error:
        return f"its Docker cannot be used: {error}"
    try:
        return asyncio.run(unavailable(runtime.info, seconds=0))
    finally:
        runtime.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sandbox_check", description="Does the OpenShell of this machine run the scripts of agents?"
    )
    parser.add_argument("image", help="an image with its digest: <repository>@sha256:<digest>")
    parser.add_argument("--gpus", default="", help="the numbers of free GPUs, as nvidia-smi has them")
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path(sys.prefix).parent / "data",
        help="where the files of steps are, for a file of the check (default: the installed worker's)",
    )
    parser.add_argument(
        "--docker", default=DEFAULT_DOCKER_ENDPOINT, help="Docker's socket (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    configure_logging()
    if (why := _unavailable(args.docker)) is not None:
        print(f"Agents cannot run scripts here: {why}")
        return 1
    gpus = tuple(number.strip() for number in args.gpus.split(",") if number.strip())
    try:
        with tempfile.TemporaryDirectory(prefix="khai-sandbox-check-", dir=args.folder) as folder:
            asyncio.run(check(args.image, gpus, Path(folder)))
    except (KhaiError, OSError) as error:
        print(f"Agents cannot run scripts here: {error}")
        return 1
    except KeyboardInterrupt:
        return 130
    print("Agents can run scripts here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
