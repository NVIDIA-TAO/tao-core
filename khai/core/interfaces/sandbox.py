# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandboxes in which agents run the scripts they write (the ``exec_bash`` and ``exec_python``
tools): the gateway's own, and one on a worker."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any, Protocol

# Reserved compute scope for short-lived projects that have no workflow to resume on restart.
INTAKE_SCRIPTS = "intake-scripts"

MAX_READ_BYTES = 8 * 1024 * 1024  # what one ``CodeSandbox.read`` gives at most


class CodeSandbox(Protocol):
    """Runs an agent's script away from the gateway: no network, only the files the
    implementation mounts. Each owner has one sandbox, kept between scripts, so the files a script
    writes in its working folder are there for the next one."""

    writable: tuple[str, ...]  # absolute folders a script may also change, besides its working folder

    async def run(self, owner: str, interpreter: str, script: str, timeout_seconds: int) -> Mapping[str, Any]:
        """Run ``script`` in ``owner``'s sandbox with ``interpreter``, one of
        ``khai.core.contracts.sandboxes.INTERPRETERS``.
        Returns ``exit_code`` (None if the script was stopped before its end could be seen),
        ``stopped`` (None, or why the sandbox stopped the script: ``"timeout"`` after
        ``timeout_seconds``, ``"output_limit"`` when it printed too much), ``stdout`` and
        ``stderr`` (each the start and end of a long stream, with the count of bytes left out
        between them) and ``truncated``. Raises a ``KhaiError`` when the script could not run."""
        ...

    async def read(self, owner: str, path: str, offset: int, size: int) -> bytes:
        """The next ``size`` bytes (at most ``MAX_READ_BYTES``) of the file ``path`` from ``offset`` on; fewer
        only at its end. The file is opened in ``owner``'s sandbox, as a script would open it: a path that is
        not absolute starts in the working folder, and what no script may read cannot be read here, whatever
        links there are. ``ValidationError`` (``file_unreadable``) says why there is nothing to read."""
        ...

    async def close(self) -> None:
        """Delete the sandboxes it created."""
        ...


class GatewaySandbox(CodeSandbox, Protocol):
    """The sandbox on the gateway's own machine. It also makes sandboxes for single pieces of work."""

    def private(self, read_only: Sequence[str]) -> CodeSandbox:
        """A sandbox for one piece of work. Its scripts read the absolute folders ``read_only`` and nothing
        else of the gateway's files, except what is closed to every script; they change only their working
        folder. Whoever asks for it closes it. It can be used in another event loop than this one."""
        ...


def closed_in(mounts: Iterable[tuple[Path, PurePath]], closed: Iterable[str]) -> list[str]:
    """What of the folders and files ``closed`` here is in a sandbox, by its paths there. ``mounts``: what the
    sandbox has, each with its path here and its path there. The links of this machine that lead to them are
    not in the sandbox, so both are compared by what they really are."""
    real = [(source.resolve(), target) for source, target in mounts]
    found = set()
    for path in {Path(one).resolve() for one in closed}:
        for source, target in real:
            if source.is_relative_to(path):
                found.add(str(target))
            elif path.is_relative_to(source):
                found.add(str(target / path.relative_to(source)))
    return sorted(found)
