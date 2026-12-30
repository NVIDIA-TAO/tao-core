# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripts that an agent writes, for a sandbox on a worker, and what comes back.

Such a sandbox belongs to a Project: it has the image, the files and the GPUs of the Project's container, and
it is gone when the Project has ended. A script gets an id from whoever sends it, so sending it twice runs it
once. It is started with one message and asked about with others, since it can run for much longer than a
message may take. Files come back in parts, since a message has a size limit too.

These records travel in the messages of ``khai.core.contracts.workers`` and have their version.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError

INTERPRETERS = ("bash", "python")
MAX_CODE_CHARS = 512 * 1024  # of a script, as the JSON text in which it travels
MAX_CODE_SECONDS = 3600
MAX_PART_BYTES = 512 * 1024  # of a file, in one message
MAX_STREAM_CHARS = 64 * 1024  # of a script's output, or of its errors
MAX_CLOSED = 256
MAX_PATH_CHARS = 4096
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def require_run_id(value: str) -> None:
    """Require the id of a script: 1 to 64 letters, digits, ``-`` and ``_``."""
    if _RUN_ID.fullmatch(value) is None:
        raise ValidationError(
            "invalid_code_run", "The id of a script has 1 to 64 letters, digits, '-' and '_'"
        )


def _require_path(path: str) -> None:
    if not path or len(path) > MAX_PATH_CHARS or "\x00" in path:
        raise ValidationError(
            "invalid_sandbox_path", f"A path has 1 to {MAX_PATH_CHARS} characters and no NUL"
        )


def _require_closed(paths: Sequence[str]) -> None:
    """What a script may only list: absolute paths in the sandbox."""
    if len(paths) > MAX_CLOSED:
        raise ValidationError("invalid_sandbox_path", f"At most {MAX_CLOSED} paths can be closed to a script")
    for path in paths:
        _require_path(path)
        if not path.startswith("/"):
            raise ValidationError("invalid_sandbox_path", "What is closed to a script has an absolute path")


@dataclass(frozen=True, kw_only=True)
class CodeRun(WireRecord):
    """One script: its id, its interpreter (one of ``INTERPRETERS``), its text, how long it may run, and what
    it may only list (``closed``: absolute paths in the sandbox, whatever the sandbox itself has open)."""

    run_id: str
    interpreter: str
    script: str
    timeout_seconds: int
    closed: tuple[str, ...] = ()

    def _validate(self) -> None:
        require_run_id(self.run_id)
        if self.interpreter not in INTERPRETERS:
            raise ValidationError("invalid_interpreter", f"No interpreter is named {self.interpreter!r}")
        try:
            self.script.encode()
        except UnicodeEncodeError:
            raise ValidationError("invalid_script", "The script holds characters that are no text") from None
        if len(json.dumps(self.script)) > MAX_CODE_CHARS:
            raise ValidationError(
                "script_too_large", "The script is too large to send to a worker; write a long one in parts"
            )
        if not 1 <= self.timeout_seconds <= MAX_CODE_SECONDS:
            raise ValidationError("invalid_code_run", f"A script runs for 1 to {MAX_CODE_SECONDS} seconds")
        _require_closed(self.closed)


@dataclass(frozen=True, kw_only=True)
class CodeResult(WireRecord):
    """What is known of a script. Until it has ended, only for how many ``seconds`` it has been running. Then
    also ``exit_code``, ``stopped``, ``stdout``, ``stderr`` and ``truncated``, as ``CodeSandbox.run`` returns
    them."""

    run_id: str
    ended: bool
    seconds: float
    exit_code: int | None = None
    stopped: str | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False

    def _validate(self) -> None:
        require_run_id(self.run_id)
        if self.seconds < 0:
            raise ValidationError("invalid_code_result", "A script cannot run for less than no time")
        if max(len(self.stdout), len(self.stderr)) > MAX_STREAM_CHARS:
            raise ValidationError(
                "invalid_code_result", f"A script's output is cut to {MAX_STREAM_CHARS} characters"
            )
        says_how = self.exit_code is not None or self.stopped is not None
        if self.ended != says_how or (not self.ended and (self.stdout or self.stderr or self.truncated)):
            raise ValidationError(
                "invalid_code_result", "A script that has ended says how, and one that runs has no output yet"
            )


@dataclass(frozen=True, kw_only=True)
class FilePart(WireRecord):
    """``size`` bytes (at most ``MAX_PART_BYTES``) of the file ``path`` in a sandbox, from ``offset`` on. It
    is read as a script would read it, so nothing that is ``closed`` can be read (see ``CodeRun``)."""

    path: str
    offset: int
    size: int
    closed: tuple[str, ...] = ()

    def _validate(self) -> None:
        _require_path(self.path)
        if self.offset < 0 or not 1 <= self.size <= MAX_PART_BYTES:
            raise ValidationError(
                "invalid_read", f"A part of a file starts at 0 or later and has 1 to {MAX_PART_BYTES} bytes"
            )
        _require_closed(self.closed)
