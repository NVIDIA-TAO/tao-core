# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandbox in which agents run the scripts they write (the ``exec_bash`` and ``exec_python``
tools)."""

from collections.abc import Mapping
from typing import Any, Protocol

INTERPRETERS = ("bash", "python")


class CodeSandbox(Protocol):
    """Runs an agent's script away from the gateway: no network, only the files the
    implementation mounts. Each owner has one sandbox, kept between scripts, so the files a script
    writes in its working folder are there for the next one."""

    writable: tuple[str, ...]  # absolute folders a script may also change, besides its working folder

    async def run(self, owner: str, interpreter: str, script: str, timeout_seconds: int) -> Mapping[str, Any]:
        """Run ``script`` with ``interpreter`` (one of ``INTERPRETERS``) in ``owner``'s sandbox.
        Returns ``exit_code`` (None if the script was stopped before its end could be seen),
        ``stopped`` (None, or why the sandbox stopped the script: ``"timeout"`` after
        ``timeout_seconds``, ``"output_limit"`` when it printed too much), ``stdout`` and
        ``stderr`` (each the start and end of a long stream, with the count of bytes left out
        between them) and ``truncated``. Raises a ``KhaiError`` when the script could not run."""
        ...

    async def close(self) -> None:
        """Delete the sandboxes it created."""
        ...
