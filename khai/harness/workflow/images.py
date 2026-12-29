# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pulls the images of a workflow file before its first step starts.

The file names an image by its address, which can have a tag, such as ``…/tao-pytorch:v1.0``. At the start of
a run KHAI asks every connected worker that can take a step in this image to pull it. So the plan hears of a
wrong address, or of a registry that refuses the worker, before it has used any GPU time.

A tag can name another image tomorrow. So a worker answers with the digest that it has pulled, and the first
answer counts for the whole run: every step runs in this very image, also on another worker, and also when
the gateway starts again. The database keeps it (``RunRecord.images``).
"""

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from khai.core.contracts.images import ImageState, PullState, is_pinned
from khai.core.errors import KhaiError
from khai.harness.workflow.containers import NO_ANSWER, busy
from khai.harness.workflow.words import listed
from khai.harness.workflow.workers import Fleet, no_worker

_LOGGER = logging.getLogger(__name__)
_STOP_SECONDS = 5.0  # for the thread that asks the workers


class ImagePort(Protocol):
    """What lets a worker pull an image."""

    def pull(self, worker_id: str, image: str) -> ImageState:
        """Let the worker pull the image, and say how far that is. It does not wait for the end. A
        ``KhaiError`` when the worker cannot be asked."""
        ...


@dataclass(frozen=True)
class Wanted:
    """A step whose image has to be there: its name, the address of the ``image``, and what it needs of a
    worker."""

    step: str
    image: str
    requirements: Mapping[str, Any]


class ImagePulls:
    """The pulls for one pass over a run, in a thread of its own. ``wanted``: the steps whose image is not
    known by its digest yet. ``news`` is called when a worker has said something new. ``seconds``: how often
    the workers are asked."""

    def __init__(
        self,
        port: ImagePort,
        fleet: Fleet,
        wanted: Sequence[Wanted],
        news: Callable[[], None],
        seconds: float,
    ) -> None:
        self._port, self._fleet, self._wanted = port, fleet, tuple(wanted)
        self._news, self._seconds = news, seconds
        self._states: dict[tuple[str, str], ImageState] = {}  # (worker, image) -> what it said last
        self._pinned: dict[str, str] = {}  # the first digest of each image
        self._asked = not self._wanted
        self._lock, self._stopping = threading.Lock(), threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Ask the workers, until each image is there or the pass ends."""
        if self._wanted:
            self._thread = threading.Thread(target=self._run, name="khai-images", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Ask no more. What a worker pulls it goes on pulling."""
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(_STOP_SECONDS)

    # ---- what the driver asks ------------------------------------------------------------------------------
    def pinned(self) -> dict[str, str]:
        """The images that a worker has, each by its address with the same image by its digest."""
        with self._lock:
            return dict(self._pinned)

    def states(self) -> dict[tuple[str, str], ImageState]:
        """What each worker has said of each image last."""
        with self._lock:
            return dict(self._states)

    def is_over(self) -> bool:
        """Whether the first step may start: for each step, a worker that can take it has the image, or every
        such worker has failed, or none is connected."""
        with self._lock:
            return self._asked and not any(self._is_open(one) for one in self._wanted)

    def failure(self, image: str | None = None) -> str | None:
        """Why the run, or the steps in one ``image``, cannot start: no worker that could take the step was
        able to pull its image."""
        with self._lock:
            for one in self._wanted:
                if image not in (None, one.image):
                    continue
                states = self._answers(one)
                if states and all(state.state is PullState.FAILED for state in states.values()):
                    steps = [other.step for other in self._wanted if other.image == one.image]
                    why = ". ".join(f"The worker {name}: {state.error}" for name, state in states.items())
                    return (
                        f"KHAI could not pull the image {one.image}, in which {listed(steps)}"
                        f" {'runs' if len(steps) == 1 else 'run'}. {why}"
                    )
        return None

    def waiting_for(self, image: str | None = None) -> str:
        """What a step waits for, in words. ``image``: the one of the step; None: any."""
        with self._lock:
            for one in self._wanted:
                if image in (None, one.image) and self._is_open(one):
                    states = self._answers(one)
                    names = [name for name, state in states.items() if state.state is PullState.PULLING]
                    where = f"the worker{'' if len(names) == 1 else 's'} {listed(names)}"
                    return f"the image {one.image}, which KHAI pulls on {where}" if names else _FIRST
                if image == one.image and not self._able(one):
                    connected, outdated = self._fleet.workers(), self._fleet.outdated_workers()
                    return no_worker(one.requirements, connected, outdated) or _FIRST
        return _FIRST

    # ---- helpers -------------------------------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                changed = self._ask()
            except Exception:  # a mistake here must not leave the run waiting without a word
                _LOGGER.exception("The images of a run could not be asked for")
                changed = False
            if changed:
                self._news()
            with self._lock:
                if all(self._has_one(one) for one in self._wanted):
                    return
            self._stopping.wait(self._seconds)

    def _ask(self) -> bool:
        """Ask each worker for each of its images that is not decided yet. Whether there is news."""
        changed = False
        for worker_id, image in dict.fromkeys(
            (name, one.image) for one in self._wanted for name in self._able(one)
        ):
            before = self._states.get((worker_id, image))
            if before is not None and before.state is not PullState.PULLING:
                continue
            if self._stopping.is_set():
                return changed
            state = self._state(worker_id, image)
            if state != before:
                changed = True
                with self._lock:
                    self._states[(worker_id, image)] = state
                    if state.pinned is not None:
                        # an address with a digest is its own name, however the worker writes it
                        self._pinned.setdefault(image, image if is_pinned(image) else state.pinned)
        with self._lock:
            changed, self._asked = changed or not self._asked, True
        return changed

    def _state(self, worker_id: str, image: str) -> ImageState:
        try:
            return self._port.pull(worker_id, image)
        except KhaiError as error:
            if (
                error.code in NO_ANSWER or busy(error.code, worker_id) is not None
            ):  # it can be asked again in a moment
                return ImageState(image=image, state=PullState.PULLING)
            return ImageState(image=image, state=PullState.FAILED, error=f"{error.code}: {error.message}")

    def _able(self, one: Wanted) -> list[str]:
        """The connected workers that could take the step."""
        return [
            worker.worker_id
            for worker in self._fleet.workers()
            if no_worker(one.requirements, [worker]) is None
        ]

    def _answers(self, one: Wanted) -> dict[str, ImageState]:
        waiting = ImageState(image=one.image, state=PullState.PULLING)
        return {name: self._states.get((name, one.image), waiting) for name in self._able(one)}

    def _has_one(self, one: Wanted) -> bool:
        return any(state.state is PullState.READY for state in self._answers(one).values())

    def _is_open(self, one: Wanted) -> bool:
        states = self._answers(one).values()
        return any(state.state is PullState.PULLING for state in states) and not self._has_one(one)


_FIRST = "KHAI to ask the workers for its image"

__all__ = ["ImagePort", "ImagePulls", "Wanted"]
