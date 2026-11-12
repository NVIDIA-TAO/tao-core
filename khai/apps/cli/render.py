# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the chat looks in a terminal: who speaks, plan updates, light Markdown, wrapping, a wait timer.

``Renderer`` writes to one stream. On a terminal (without ``NO_COLOR``, and with ``TERM`` other than
``dumb``) it colours the speakers and renders the Markdown the agents write (headings, ``**bold**``,
``code``, bullets, code blocks); elsewhere (a pipe, a file, a test) it writes the same layout as
plain text, so output stays easy to parse. A message the plan scheduler sent on its own
(``[automatic] ...``) is shown as a plan update, not as something the user typed.
"""

import re
import shutil
import textwrap
import threading
import time
from collections.abc import Mapping
from typing import Any, TextIO

# The mark of a turn the plan scheduler started (khai.harness ``planning/manager.py``
# ``AUTOMATIC_PREFIX``); the two must stay equal.
AUTOMATIC_PREFIX = "[automatic]"
MAX_WIDTH = 100
SPINNER_FRAMES = "|/-\\"
SPINNER_SECONDS = 0.1
WAITING_TEXT = "khai is working"

_RESET = "\033[0m"
_CLEAR_LINE = "\r\033[2K"
_STYLES = {
    "bold": "\033[1m",
    "dim": "\033[2m",
    "underline": "\033[4m",
    "you": "\033[1;36m",
    "khai": "\033[1;32m",
    "update": "\033[1;33m",
    "error": "\033[1;31m",
    "code": "\033[36m",
}
_SPEAKERS = {"user": "you", "assistant": "khai"}
_LABELS = {"update": "plan update"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^(\s*)([-*]|\d+[.)])\s+(.*)$")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")


def use_color(stream: TextIO, environment: Mapping[str, str]) -> bool:
    """Colour only a terminal, and never when ``NO_COLOR`` is set (https://no-color.org) or ``TERM``
    is ``dumb``."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty()) and "NO_COLOR" not in environment and environment.get("TERM") != "dumb"


class Renderer:
    """Write chat messages to ``out`` (and errors to ``err``) in the chat's layout.

    ``lock`` serialises everything written to the terminal; ``prompt_open`` is true while the
    user is at the prompt (``read_line``), the only time another thread may print above it.
    """

    def __init__(self, out: TextIO, err: TextIO, *, color: bool, width: int | None = None) -> None:
        self.out, self.err, self.color = out, err, color
        self.width = width or min(shutil.get_terminal_size((80, 24)).columns, MAX_WIDTH)
        self.lock = threading.RLock()
        self.prompt_open = False

    @classmethod
    def for_streams(cls, out: TextIO, err: TextIO, environment: Mapping[str, str]) -> "Renderer":
        """A renderer that colours ``out`` only when it is a terminal (``use_color``)."""
        return cls(out, err, color=use_color(out, environment))

    # -- terminal ----------------------------------------------------------------------------

    def style(self, text: str, *names: str) -> str:
        """``text`` in the named styles, or unchanged without colour."""
        if not self.color or not names:
            return text
        return "".join(_STYLES[name] for name in names) + text + _RESET

    def prompt(self, for_readline: bool = True) -> str:
        """The input prompt; for readline, colour codes are marked so line editing stays aligned."""
        if not self.color:
            return "you> "
        start, end = ("\001", "\002") if for_readline else ("", "")
        return f"{start}{_STYLES['you']}{end}you>{start}{_RESET}{end} "

    def flush(self) -> None:
        """Flush ``out`` (a stream without ``flush`` is left alone)."""
        flush = getattr(self.out, "flush", None)
        if flush:
            flush()

    def clear_line(self) -> None:
        """Clear the terminal's current line (nothing without colour)."""
        if self.color:
            self.out.write(_CLEAR_LINE)

    def read_line(self) -> str:
        """Read one line at the prompt (readline editing and history when available)."""
        try:
            # Imported for its effect: input() gets line editing and history.
            import readline  # noqa: F401  # pylint: disable=unused-import
        except ImportError:  # pragma: no cover - platform without readline
            pass
        with self.lock:
            self.prompt_open = True
        try:
            return input(self.prompt())
        finally:
            with self.lock:
                self.prompt_open = False

    def redraw_prompt(self) -> None:
        """After printing above the open prompt, show it again with what the user typed so far."""
        if not self.color:
            return
        try:
            import readline

            typed = readline.get_line_buffer()
        except ImportError:  # pragma: no cover
            typed = ""
        if typed.endswith("\n"):
            typed = ""  # readline keeps the line already sent, with its newline, until a key is typed
        self.out.write(self.prompt(for_readline=False) + typed)
        self.flush()

    # -- whole lines -------------------------------------------------------------------------

    def banner(self, session_id: str, gateway: str | None = None) -> None:
        """The chat's first lines: the session, the gateway and how to get help or leave."""
        where = f"  gateway {gateway}" if gateway else ""
        with self.lock:
            print(self.style(f"khai chat  session {session_id}{where}", "bold"), file=self.out)
            print(
                self.style("Type a message. /help for commands, /exit or Ctrl-D to leave.", "dim"),
                file=self.out,
            )
            self.flush()

    def info(self, text: str) -> None:
        """A dimmed note from the CLI itself."""
        with self.lock:
            print(self.style(text, "dim"), file=self.out)
            self.flush()

    def error(self, code: str, message: str) -> None:
        """An error, on the error stream."""
        with self.lock:
            print(f"{self.style('error', 'error')} [{code}]: {message}", file=self.err)
            self.flush()

    def message(self, role: str, content: str) -> None:
        """One stored or streamed message.

        ``user`` is the user, or a plan update the scheduler sent; ``assistant`` is khai; any
        other role is shown under its own name.
        """
        if role == "user" and content.startswith(AUTOMATIC_PREFIX):
            speaker, content = "update", content.removeprefix(AUTOMATIC_PREFIX).strip()
        else:
            speaker = _SPEAKERS.get(role, role)
        label = self.style(_LABELS.get(speaker, speaker) + ">", speaker if speaker in _STYLES else "bold")
        lines = self._render(content)
        with self.lock:
            if speaker == "update":
                print(file=self.out)
            print(f"{label} {lines[0].lstrip() if lines else ''}", file=self.out)
            for line in lines[1:]:
                print(line, file=self.out)
            self.flush()

    def history(self, messages: list[Mapping[str, Any]]) -> None:
        """Several stored messages, oldest first."""
        for message in messages:
            self.message(message["role"], message["content"])

    # -- Markdown-lite -----------------------------------------------------------------------

    def _render(self, content: str, indent: int = 2) -> list[str]:
        """Wrap each paragraph to the width, keep bullets hanging, style headings and inline marks.

        The first line is returned with its indent too; the caller puts it after the label.
        """
        pad = " " * indent
        width = max(self.width - indent, 20)
        lines: list[str] = []
        in_code = False
        for raw in content.splitlines() or [""]:
            if raw.strip().startswith("```"):
                in_code = not in_code
            elif in_code:
                lines.append(pad + self.style(raw, "code"))
            elif not raw.strip():
                lines.append("")
            elif heading := _HEADING.match(raw):
                lines.append(pad + self.style(_strip_marks(heading.group(2)), "bold", "underline"))
            elif bullet := _BULLET.match(raw):
                lead, mark, text = bullet.groups()
                first = f"{lead}{'-' if mark in '-*' else mark} "
                lines.extend(pad + line for line in self._wrap(text, width, first, " " * len(first)))
            else:
                lines.extend(pad + line for line in self._wrap(raw.strip(), width, "", ""))
        while lines and not lines[-1]:
            lines.pop()
        return lines

    def _wrap(self, text: str, width: int, first: str, rest: str) -> list[str]:
        """Wrap, then turn each line's marks into styles (or drop them without colour).

        Without colour the marks are dropped before wrapping, so the width is exact; with colour
        a mark pair split by the wrap loses its style, and the marks still count towards the width.
        """
        wrapped = textwrap.wrap(
            text if self.color else _strip_marks(text),
            width,
            initial_indent=first,
            subsequent_indent=rest,
            break_on_hyphens=False,
            break_long_words=False,  # a path or URL stays whole, so it can be copied
        ) or [first.rstrip()]
        return [self._styled(line) for line in wrapped] if self.color else wrapped

    def _styled(self, line: str) -> str:
        line = _BOLD.sub(lambda match: self.style(match.group(1), "bold"), line)
        line = _CODE.sub(lambda match: self.style(match.group(1), "code"), line)
        return line.replace("**", "").replace("`", "")


def _strip_marks(text: str) -> str:
    return _CODE.sub(r"\1", _BOLD.sub(r"\1", text))


class Waiting:
    """``khai is working... 12s`` on the prompt's line while a turn runs (terminals only).

    Use as a context manager; ``stop`` clears the line before the reply is printed.
    """

    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "Waiting":
        """Start the timer (on a terminal)."""
        if self._renderer.color:
            self._thread = threading.Thread(target=self._spin, name="khai-cli-waiting", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the timer."""
        self.stop()

    def stop(self) -> None:
        """Stop the timer and clear its line; safe to call more than once."""
        self._done.set()
        if self._thread is None:
            return
        self._thread.join()
        self._thread = None
        with self._renderer.lock:
            self._renderer.clear_line()
            self._renderer.flush()

    def _spin(self) -> None:
        start = time.monotonic()
        frame = 0
        while not self._done.wait(SPINNER_SECONDS):
            text = f"{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]} {WAITING_TEXT}... {int(time.monotonic() - start)}s"
            with self._renderer.lock:
                self._renderer.clear_line()
                self._renderer.out.write(self._renderer.style(text, "dim"))
                self._renderer.flush()
            frame += 1
