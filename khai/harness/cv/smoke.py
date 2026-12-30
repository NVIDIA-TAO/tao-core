# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPU smoke test: a small workflow that takes the path of a real plan on one worker.

The engine runs it like the workflow of a plan, but it belongs to no plan (``PLAN_ID``), and nobody has to
approve it. Its steps, each in a container of its own on the worker that was asked for:

- ``look-<image>``, one for each of KHAI's images: the worker pulls the image if it lacks it, its program
  reads the model files that the gateway has downloaded, and ``khai-op`` says what it is.
- ``render``: draws a picture on the GPU, in the image that trains.
- ``check``: reads that picture in another image. So a file that one step made has reached the next one.

Nothing is tried twice, because the user wants to hear of every problem.
"""

import json
import logging
import shutil
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.container import ENTRYPOINT, Describe
from khai.core.cv.validation import file_sha256
from khai.core.errors import CapabilityError, ProviderError
from khai.core.workflow.files import REUSE_NEVER
from khai.core.workflow.names import LOCK_VERSION, WORKFLOW_KIND, Reason, RunState, StepState, StepType
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.prepare import ModelFiles
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.objects import bare
from khai.harness.workflow.site_containers import SiteContainers
from khai.harness.workflow.store import NewRun, RunLimits, TryRecord

_LOGGER = logging.getLogger(__name__)
PLAN_ID = "gpu-smoke"  # under which the engine keeps these runs. No plan has this id
RENDER_IMAGE = "pytorch"  # the image that trains
LOOK, RENDER, CHECK = "look", "render", "check"
PICTURE = "fractal.png"
_SECONDS = 3600.0  # the first pull of the images can take most of it
_STEP_SECONDS = 600
_GEAR = "smoke"
_SUMS, _TOLD = "sums", "told"  # the outputs of a look
_LOOK_SCRIPT = f'sums=$1 told=$2; shift 2; sha256sum "$@" > "$sums" && {ENTRYPOINT} describe > "$told"'
_CHECK_SCRIPT = 'sha256sum "$2" > "$1"'

# Runs as `python -c FRACTAL_SCRIPT <output path>`.
FRACTAL_SCRIPT = """\
import os
import sys
import time

import torch
from torchvision.utils import save_image

output = sys.argv[1]
if not torch.cuda.is_available():
    sys.exit("CUDA is not available in this container")
device = torch.device("cuda")
width, height, iterations = 1536, 1024, 256
started = time.perf_counter()
real = torch.linspace(-2.2, 1.0, width, device=device).expand(height, width)
imaginary = torch.linspace(-1.2, 1.2, height, device=device).unsqueeze(1).expand(height, width)
c = torch.complex(real, imaginary)
z = torch.zeros_like(c)
escape = torch.full(c.shape, iterations, device=device, dtype=torch.int32)
for step in range(iterations):
    inside = escape == iterations
    z = torch.where(inside, z * z + c, z)
    escape[inside & (z.abs() > 2)] = step
shade = escape.float() / iterations
image = torch.stack((shade**0.3, shade**0.8, 1 - shade), dim=0)
torch.cuda.synchronize()
elapsed = time.perf_counter() - started
save_image(image, output)
print(f"rendered {width}x{height} Mandelbrot ({iterations} iterations) in {elapsed:.3f}s"
      f" on {torch.cuda.get_device_name(0)}")
print(f"saved {output} ({os.path.getsize(output)} bytes)")
"""


@dataclass(frozen=True)
class SmokeFound:
    """What a test that passed has found. ``way``: how files got to the worker and back (``KIND`` of
    ``khai.harness.workflow.files``). ``model_files``: the SHA-256 of each downloaded file, which every image
    has read. ``picture``: what the GPU has drawn, here."""

    worker_id: str
    way: str
    model_files: Mapping[str, str]
    images: tuple[str, ...]
    picture: Path
    picture_bytes: int
    picture_sha256: str


@dataclass
class SmokeRun:
    """One test that runs. ``files``: the model files here with their SHA-256."""

    run_id: str
    worker_id: str
    files: Mapping[Path, str]
    _told: dict[str, str] = field(default_factory=dict)  # what was said of each step last


class SmokeTests:
    """The GPU smoke tests of a site, one at a time. ``images``: those that are tested, by name.
    ``model_files``: the site's folder of model files; None: it has none. ``folder``: where the runs go."""

    def __init__(
        self,
        engine: WorkflowEngine,
        containers: SiteContainers,
        objects: ObjectStore,
        images: Mapping[str, str],
        model_files: ModelFiles | None,
        folder: Path,
    ) -> None:
        self.engine, self.containers, self.objects = engine, containers, objects
        self.images, self.model_files, self.folder = dict(images), model_files, folder
        self._thread: threading.Thread | None = None

    # ---- with the gateway ----------------------------------------------------------------------------------
    def start(self) -> None:
        """Stop, in the background, what an earlier gateway has left: nobody waits for it any more, and it may
        hold a GPU."""
        self._thread = threading.Thread(target=self.clean_up, name=PLAN_ID, daemon=True)
        self._thread.start()

    def stop(self, timeout: float) -> None:
        """Wait for that thread. The engine is closed already."""
        if self._thread is not None:
            self._thread.join(timeout)

    def clean_up(self) -> None:
        """Stop every test that has not ended and that nobody drives."""
        for run in self.engine.store.runs(PLAN_ID):
            if run.state in (RunState.ENDED, RunState.CANCELLED) or run.run_id in self.engine.driven():
                continue
            try:
                self.engine.stop(run.run_id)
            except Exception:  # its worker may be gone. A mistake here must not end the gateway
                _LOGGER.warning("The smoke test %s could not be stopped", run.run_id, exc_info=True)

    # ---- one test ------------------------------------------------------------------------------------------
    def download(self, uri: str) -> dict[Path, str]:
        """The files of the model ``uri`` in the site's folder, with their SHA-256."""
        if self.model_files is None:
            raise CapabilityError(
                "gpu_smoke_no_model_store", "The gateway has no folder for model files to download into"
            )
        release = self.model_files.ensure(uri, lambda *_: None)
        return {release.folder / entry["path"]: entry["sha256"] for entry in release.files}

    def create(self, worker_id: str, files: Mapping[Path, str], storage_url: str | None = None) -> SmokeRun:
        """A test on this worker. ``storage_url``: its files go through this object storage, whatever way the
        worker has otherwise."""
        run_id = f"{PLAN_ID}-{uuid.uuid4().hex[:12]}"
        folder = self.folder / run_id
        if storage_url is not None:
            self.containers.through_storage(run_id, storage_url, folder)
        number = len(self.engine.store.runs(PLAN_ID)) + 1
        lock = _lock(self.images, [str(path) for path in files], worker_id)
        limits = RunLimits(deadline=time.time() + _SECONDS)
        self.engine.create(NewRun(run_id, PLAN_ID, _GEAR, number, folder, "", lock, limits))
        return SmokeRun(run_id, worker_id, dict(files))

    def carry_out(self, test: SmokeRun) -> SmokeFound:
        """Run the test in this thread. ``ProviderError`` says what is wrong."""
        try:
            run = self.engine.advance(test.run_id)
            if run.state is RunState.ATTENTION:
                error = self._why(test)
                self.engine.finish(test.run_id)
                raise error
            if run.reason != Reason.COMPLETED.value:
                raise ProviderError(
                    "gpu_smoke_stopped", f"The test ended before it was over ({run.reason or run.state})"
                )
            return self._judged(test, run.delivered)
        finally:
            self.containers.forget_way(test.run_id)

    def cancel(self, test: SmokeRun) -> None:
        """Stop the test. ``carry_out`` ends when its containers have stopped."""
        self.engine.stop(test.run_id)

    def news(self, test: SmokeRun) -> list[str]:
        """What has happened since the last time, in words."""
        found = []
        for step in self.engine.status(test.run_id)["steps"]:
            name, state = step["step"], step["state"]
            waits = f"waits for {step['waiting_for']}" if step.get("waiting_for") else None
            text = waits or {"running": "runs", "succeeded": "has ended well"}.get(state)
            if text and test._told.get(name) != text:
                test._told[name] = text
                found.append(f"{name} {text}")
                if name == RENDER and state == StepState.SUCCEEDED.value:
                    found += [f"{name} printed {line!r}" for line in self._log(test, name)]
        return found

    # ---- its answers ---------------------------------------------------------------------------------------
    def _judged(self, test: SmokeRun, delivered: Mapping[str, Any]) -> SmokeFound:
        """What the steps have found, when it is right."""
        for name in self.images:
            sums = _sums(self._file(delivered[f"{_SUMS}_{name}"]).read_text())
            if sums != sorted(test.files.values()):
                raise ProviderError(
                    "gpu_smoke_checksum_mismatch",
                    f"A program in the image {name} does not read the model files as the gateway has them",
                    {"image": name},
                )
            try:
                Describe.check(delivered[f"{_TOLD}_{name}"], ENTRYPOINT)
            except ValueError as error:
                raise ProviderError(
                    "gpu_smoke_wrong_image",
                    f"The image {name} does not answer as an image of KHAI does: {error}",
                    {"image": name},
                ) from None
        made = self._file(delivered["picture"])
        sha256 = file_sha256(made)
        if _sums(self._file(delivered[_SUMS]).read_text()) != [sha256]:
            raise ProviderError(
                "gpu_smoke_checksum_mismatch", "The picture of one step did not reach the next one as it was"
            )
        picture = self.folder / test.run_id / PICTURE
        shutil.copyfile(made, picture)
        return SmokeFound(
            worker_id=test.worker_id,
            way=self._way(test),
            model_files={str(path): sha256 for path, sha256 in test.files.items()},
            images=tuple(self.images),
            picture=picture,
            picture_bytes=picture.stat().st_size,
            picture_sha256=sha256,
        )

    def _file(self, output: Mapping[str, Any]) -> Path:
        """The file here that a step has brought back as ``output``."""
        return self.objects.path(bare(output))

    def _why(self, test: SmokeRun) -> ProviderError:
        """The first problem of a test that stands still."""
        [failed, *_] = [one for one in self.engine.store.tries(test.run_id) if one.state is StepState.FAILED]
        return ProviderError(
            "gpu_smoke_failed",
            f"{failed.key.step}: {failed.error['message']}",
            {"step": failed.key.step, "cause": failed.error["cause"]},
        )

    def _last(self, test: SmokeRun, step: str) -> TryRecord:
        return self.engine.store.last_try(test.run_id, step, 0)

    def _folder(self, test: SmokeRun, step: str) -> Path:
        return self._last(test, step).key.folder(self.folder / test.run_id)

    def _way(self, test: SmokeRun) -> str:
        return json.loads((self._folder(test, RENDER) / "container.json").read_text())["way"]

    def _log(self, test: SmokeRun, step: str) -> list[str]:
        log = self._folder(test, step) / "log.txt"
        return log.read_text().splitlines()[-20:] if log.is_file() else []


def _lock(images: Mapping[str, str], files: list[str], worker_id: str) -> dict[str, Any]:
    """The compiled workflow of a test. ``files``: the model files here, which every image reads."""
    models = {f"model_{number}": path for number, path in enumerate(files)}

    def step(name: str, image: str, command: list[str], outputs: Mapping[str, Any], **more: Any) -> dict:
        return {
            "id": name,
            "uses": f"{PLAN_ID}/{name}",
            "skill": {"version": "1", "fingerprint": ""},
            "needs": [],
            "task": {"type": StepType.DOCKER.value, "image": images[image], "command": command},
            "requirements": {"gpu": 0, "worker": worker_id},
            "outputs": outputs,
            "timeout": _STEP_SECONDS,
            "retry": {"max_attempts": 1, "on": []},
            "reuse": REUSE_NEVER,
            **more,
        }

    def looks(image: str) -> str:
        return f"{LOOK}-{image}"

    sums = {"path": "sums.txt", "format": "text"}
    steps = [
        step(
            looks(image),
            image,
            [
                *("sh", "-c", _LOOK_SCRIPT, LOOK, "${step.outputs}/sums.txt", "${step.outputs}/told.json"),
                *(f"${{inputs.{name}}}" for name in models),
            ],
            {_SUMS: sums, _TOLD: {"type": "json", "path": "told.json"}},
            inputs=models,
            folders=list(models),
        )
        for image in images
    ]
    drawing = ["python", "-c", FRACTAL_SCRIPT, f"${{step.outputs}}/{PICTURE}"]
    picture = {"picture": {"path": PICTURE, "format": "png"}}
    steps.append(step(RENDER, RENDER_IMAGE, drawing, picture, requirements={"gpu": 1, "worker": worker_id}))
    other = next((image for image in images if image != RENDER_IMAGE), RENDER_IMAGE)
    reading = ["sh", "-c", _CHECK_SCRIPT, CHECK, "${step.outputs}/sums.txt", "${inputs.picture}"]
    made = f"${{steps.{RENDER}.outputs.picture}}"
    steps.append(step(CHECK, other, reading, {_SUMS: sums}, needs=[RENDER], inputs={"picture": made}))
    deliver = {"picture": made, _SUMS: f"${{steps.{CHECK}.outputs.{_SUMS}}}"}
    for image in images:
        for output in (_SUMS, _TOLD):
            deliver[f"{output}_{image}"] = f"${{steps.{looks(image)}.outputs.{output}}}"
    return {
        "apiVersion": LOCK_VERSION,
        "kind": WORKFLOW_KIND,
        "metadata": {"name": "GPU smoke test", "plan": PLAN_ID, "gear": _GEAR},
        "steps": steps,
        "final": [],
        "deliver": deliver,
    }


def _sums(text: str) -> list[str]:
    """The checksums that ``sha256sum`` printed, sorted."""
    return sorted(line.split()[0].lstrip("\\") for line in text.splitlines() if line.strip())


__all__ = ["FRACTAL_SCRIPT", "PLAN_ID", "SmokeFound", "SmokeRun", "SmokeTests"]
