# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the chat looks in a terminal: who speaks, plan updates, light Markdown, wrapping, a wait timer
and the live status of the session's plans.

``Renderer`` writes to one stream. On a terminal (without ``NO_COLOR``, and with ``TERM`` other than
``dumb``) it colours the speakers and renders the Markdown the agents write (headings, ``**bold**``,
``code``, bullets, code blocks); elsewhere (a pipe, a file, a test) it writes the same layout as
plain text, so output stays easy to parse. A message the plan scheduler sent on its own
(``[automatic] ...``) is shown as a plan update, not as something the user typed.

On a terminal, while the user is at the prompt, the session's running plans are shown just above it
(``set_live``, ``live_lines``): a spinner, each plan's status, run time and attempt, then its gear
stage and the step it runs. The block is redrawn in place as it changes and as its spinner turns
(``tick``), and taken away when the user sends a line, so it never stays in the conversation.
"""

import re
import select
import shutil
import sys
import textwrap
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, TextIO

# The mark of a turn the plan scheduler started (khai.harness ``planning/manager.py``
# ``AUTOMATIC_PREFIX``); the two must stay equal.
AUTOMATIC_PREFIX = "[automatic]"
MAX_WIDTH = 100
SPINNER_FRAMES = "|/-\\"
SPINNER_SECONDS = 0.1
WAITING_TEXT = "KHAI is working"
# Only describe the action the gateway announced. Tool arguments can contain private data.
_ACTIVITIES = {
    "skill_load": "Preparing tools",
    "execution_environments": "Checking the execution environment",
    # A target call may only request operator review.
    "exec_python": "Processing a Python request",
    "exec_bash": "Processing a command",
    "exec_command": "Running a command",  # Older gateways emit this event for literal argv.
    "ask_approval": "Requesting execution approval",  # Older gateways send a separate review event.
    "run_skill_workflow": "Checking a skill workflow",
    # Older gateways announce background commands and control events separately.
    "start_process": "Starting a background task",
    "read_process": "Monitoring a background task",
    "list_processes": "Checking background tasks",
    "stop_process": "Stopping a background task",
    "list_files": "Checking files",
    "read_file": "Reading a file",
    "search_files": "Searching files",
    # Older gateways emit separate events for project changes.
    "copy_project": "Copying the project",
    "apply_patch": "Editing the project copy",
    "workspace_diff": "Reviewing changes",
    # Older gateways emit dedicated inspection and comparison events.
    "inspect_reference": "Inspecting the reference",
    "compare_results": "Comparing results",
    "catalog": "Checking the model catalog",
    "cv_agent": "Working with the vision agent",
    "feedback_agent": "Reviewing the run",
    "status": "Checking plan status",
    "plan": "Reviewing the plan",
    "attempt": "Checking the run attempt",
    "runs": "Reviewing previous runs",
    "plan_command": "Sending a plan command",
    "plan_propose": "Preparing a plan",
    "plan_proposal": "Checking the proposed plan",
    "plan_approve": "Approving the plan",
    "plan_resume": "Resuming the plan",
}
LIVE_FRAMES = (
    "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"  # braille dots, on a UTF-8 terminal
)
LIVE_TICK_SECONDS = 0.25  # how often the live status's spinner turns
LIVE_METRICS = 2  # how many of a running step's numbers the live status shows
# How long after a line more input may arrive and still be the same paste (a terminal sends a paste at
# once, in chunks over SSH): the lines that arrive within it are one message (``Renderer.read_line``).
PASTE_SECONDS = 0.1
_GEARS = {"data": "Data Gear", "hpo": "HPO", "model": "Model Gear", "benchmark": "Final benchmark"}
_LIVE_STATUS = {"awaiting_decision": "waiting for a decision", "awaiting_answer": "waiting for your answer"}
_SAVE_CURSOR, _RESTORE_CURSOR = "\0337", "\0338"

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


def _literal(text: str) -> str:
    """Render untrusted program text without terminal control sequences or direction overrides."""
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in text)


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
        self.unicode = "utf" in str(getattr(out, "encoding", None) or "").lower()
        self._live: list[Mapping[str, Any]] = []  # the session's plans, as last polled
        self._live_at = 0.0  # when they were polled (monotonic)
        self._frame = 0
        self._drawn = 0  # live status lines on the screen, just above the open prompt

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
        """Clear the terminal's current line, and the live status just above it (nothing without
        colour)."""
        if self.color:
            self.out.write(f"\r\033[{self._drawn}A\033[J" if self._drawn else _CLEAR_LINE)
            self._drawn = 0

    def read_line(self) -> str:
        """Read one message at the prompt (readline editing and history when available), the live
        status above it while it is open. A pasted paragraph is one message: the lines already waiting
        when a line was read (``_pending_input``) are read too and joined with newlines, so each of its
        lines is not sent as a turn of its own."""
        try:
            # Imported for its effect: input() gets line editing and history.
            import readline  # noqa: F401  # pylint: disable=unused-import
        except ImportError:  # pragma: no cover - platform without readline
            pass
        with self.lock:
            self.prompt_open = True
            self._draw_live()
        text = None
        try:
            lines = [input(self.prompt())]
            while _pending_input():
                try:
                    lines.append(input(""))
                except EOFError:
                    break
            text = "\n".join(lines)
            return text
        finally:
            with self.lock:
                self.prompt_open = False
                if text is not None:
                    self._take_live_away(text)
                self._drawn = 0

    def redraw_prompt(self) -> None:
        """After printing above the open prompt, show it again (after the live status) with what the
        user typed so far."""
        if not self.color:
            return
        self._draw_live()
        self.out.write(self.prompt(for_readline=False) + _typed())
        self.flush()

    # -- live status of the session's plans --------------------------------------------------

    def set_live(self, plans: Sequence[Mapping[str, Any]]) -> None:
        """Show ``plans`` (``/v1/sessions/{id}/progress``'s) above the open prompt until the next
        call; an empty list takes the status away. Nothing without colour."""
        with self.lock:
            self._live, self._live_at = list(plans), time.monotonic()
            self._refresh_live()

    def tick(self) -> None:
        """Turn the live status's spinner one step (its run times move on too)."""
        with self.lock:
            if self._live:
                self._frame += 1
                self._refresh_live()

    def animate(self, stop: threading.Event) -> None:
        """``tick`` every ``LIVE_TICK_SECONDS`` until ``stop`` is set (a thread of the open chat)."""
        while not stop.wait(LIVE_TICK_SECONDS):
            self.tick()

    def _live_lines(self) -> list[str]:
        """Fit live lines to the terminal; wrap required disclosures so their evidence stays visible."""
        if not self.color or not self._live:
            return []
        frames, dot = (LIVE_FRAMES, "\u00b7") if self.unicode else (SPINNER_FRAMES, "-")
        frame = frames[self._frame % len(frames)]
        since = time.monotonic() - self._live_at
        columns = max(shutil.get_terminal_size((80, 24)).columns - 1, 20)
        lines = []
        disclosures = {line for plan in self._live for line in _disclosure_lines(plan)}
        for line in live_lines(self._live, frame=frame, dot=dot, since=since):
            if line in disclosures:
                wrapped = textwrap.wrap(line, width=columns, subsequent_indent="  ", break_on_hyphens=False)
                lines.extend(self.style(part, "dim") for part in wrapped)
            elif line.startswith(frame):
                lines.append(self.style(frame, "update") + self.style(line[len(frame) : columns], "bold"))
            else:
                lines.append(self.style(line[:columns], "dim"))
        return lines

    def _draw_live(self) -> None:
        """Write the live status on fresh lines, where the prompt is about to be shown."""
        lines = self._live_lines()
        if lines:
            self.out.write("".join(line + "\n" for line in lines))
            self.flush()
        self._drawn = len(lines)

    def _refresh_live(self) -> None:
        """Rewrite the live status above the open prompt: in place (the cursor saved and restored,
        so typing goes on undisturbed) while it keeps its height; otherwise cleared with the prompt
        and both shown again. Left alone while the typed line wraps, as its height is not known."""
        if not self.prompt_open or not self.color or not self._fits(_typed()):
            return
        lines = self._live_lines()
        if lines and len(lines) == self._drawn:
            moves = "\033[1B".join(f"\r\033[2K{line}" for line in lines)
            self.out.write(f"{_SAVE_CURSOR}\033[{self._drawn}A{moves}{_RESTORE_CURSOR}")
            self.flush()
        elif lines or self._drawn:
            self.clear_line()
            self.redraw_prompt()

    def _take_live_away(self, text: str) -> None:
        """Once the user sent ``text``, take the live status away from above it: the sent line is
        written again where the status began (when it took one line; a longer one is left as is)."""
        if self._drawn and self.color and self._fits(text):
            sent = self.prompt(for_readline=False) + text
            self.out.write(f"\033[{self._drawn + 1}A\r\033[J{sent}\n")
            self.flush()

    def _fits(self, typed: str) -> bool:
        """Whether the prompt with ``typed`` takes one line of the terminal."""
        return "\n" not in typed and (
            len(_strip_codes(self.prompt(for_readline=False))) + len(typed)
            < shutil.get_terminal_size((80, 24)).columns
        )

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

    def tool(self, name: str, summary: str) -> None:
        """A dimmed line for a tool call the agent is making, above the waiting timer."""
        with self.lock:
            self.clear_line()
            arrow = "▸" if self.unicode else ">"
            print(self.style(f"  {arrow} {_literal(name)}  {_literal(summary)}", "dim"), file=self.out)
            self.flush()

    def _program_lines(self, text: str) -> None:
        for line in text.removesuffix("\n").split("\n"):
            print(self.style("    | " + _literal(line), "code"), file=self.out)

    def command(self, script: str) -> None:
        """Show the program submitted to the sandbox under its tool line."""
        with self.lock:
            self.clear_line()
            self._program_lines(script)
            self.flush()

    def command_progress(self, data: Mapping[str, Any]) -> None:
        """Show the active worker job and a bounded output preview."""
        with self.lock:
            self.clear_line()
            label = f"    GPU  {data.get('job_id', '')}  {data.get('state', '')}"
            print(self.style(_literal(label), "dim"), file=self.out)
            if data.get("output"):
                self._program_lines(data["output"])
            self.flush()

    def command_result(self, data: Mapping[str, Any]) -> None:
        """Display the sandbox's result separately from the model's answer."""
        if data.get("failure"):
            status = f"tool failed ({data['failure']})"
        elif data.get("state") in ("running", "unknown", "rejected"):
            status = data["state"]
        elif data.get("stopped"):
            status = f"stopped ({data['stopped']})"
        elif data.get("exit_code") is not None:
            status = f"exit {data['exit_code']}"
        else:
            status = "exit unconfirmed"
        parts = [status]
        if data.get("handle"):
            parts.append(f"process {data['handle'][-8:]}")
        if data.get("next_cursor") is not None:
            parts.append(f"cursor {data['next_cursor']}")
        if data.get("duration_ms") is not None:
            parts.append(f"{data['duration_ms']} ms")
        if data.get("cleanup"):
            parts.append(f"cleanup {data['cleanup']}")
        if data.get("unknown"):
            parts.append("outcome unknown")
        if data.get("workspace_reset"):
            parts.append("workspace reset")
        if data.get("truncated"):
            parts.append("output truncated")
        if data.get("provenance_error"):
            parts.append("history update failed")
        elif isinstance(data.get("provenance_id"), str):
            parts.append(f"record {data['provenance_id'][-8:]}")
        with self.lock:
            self.clear_line()
            for stream in ("stdout", "stderr"):
                if data.get(stream):
                    print(self.style(f"    {stream}", "dim"), file=self.out)
                    self._program_lines(data[stream])
            style = "dim" if status == "exit 0" else "error"
            separator = "  ·  " if self.unicode else "  -  "
            print(self.style("    " + _literal(separator.join(parts)), style), file=self.out)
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


_CODES = re.compile(r"\033\[[0-9;]*m")


def _strip_codes(text: str) -> str:
    return _CODES.sub("", text)


def _pending_input(seconds: float = PASTE_SECONDS) -> bool:
    """Whether more input is already waiting on stdin, or arrives within ``seconds``: the rest of a
    paste, which the terminal sends at once, not a line the user is still typing. False when stdin
    cannot be waited on (not a file descriptor)."""
    try:
        ready, _, _ = select.select([sys.stdin.fileno()], [], [], seconds)
    except (AttributeError, ValueError, OSError):
        return False
    return bool(ready)


def _typed() -> str:
    """What the user has typed at the open prompt so far (readline's buffer)."""
    try:
        import readline

        typed = readline.get_line_buffer()
    except ImportError:  # pragma: no cover
        typed = ""
    return "" if typed.endswith("\n") else typed  # readline keeps a sent line until a key is typed


def live_lines(plans: Sequence[Mapping[str, Any]], *, frame: str, dot: str, since: float = 0.0) -> list[str]:
    """The live status of a session's plans (``/v1/sessions/{id}/progress``'s ``plans``), ``since``
    seconds after the gateway gave it: for an executing plan, ``frame`` (the spinner), its status, run
    time and attempt, then its gear, the step it runs of how many and how far that step is, the DEFT
    round, the next step and what a step waits for (or what it prepares); one line for a queued plan and for
    one waiting to resume."""
    lines = []
    for plan in plans:
        plan_id, status = plan.get("plan_id"), plan.get("status")
        if status == "queued":
            lines.append(f" {dot} ".join([f"{dot} Plan {plan_id} is queued", *_queue_parts(plan, since)]))
            lines.extend(_disclosure_lines(plan))
            continue
        if status == "failed":
            lines.append(
                f"{dot} Plan {plan_id} is paused: its VLM endpoint rate-limited it"
                f" {dot} resumes by itself at {_clock(plan.get('resume_at'))}"
            )
            continue
        head = f"{_LIVE_STATUS.get(status, status)}"
        if plan.get("elapsed_seconds") is not None:
            head += f" {_duration(plan['elapsed_seconds'] + since)}"
        parts = [f"{frame} Plan {plan_id}", head]
        if plan.get("attempt"):
            total = f" of {plan['max_attempts']}" if plan.get("max_attempts") else ""
            parts.append(f"attempt {plan['attempt']}{total}")
        lines.append(f" {dot} ".join(parts))
        detail = [_gear(plan["stage"])] if plan.get("stage") else []
        if status == "awaiting_decision":
            detail.append("the plan supervisor decides what runs next")
        elif plan.get("steps_total"):
            steps = plan.get("steps") or ()
            said = {one["step"]: _how_far(one["progress"]) for one in steps if one.get("progress")}
            running = [
                f"{name} ({said[name]})" if said.get(name) else name for name in plan.get("running") or ()
            ]
            done, total = plan.get("steps_done") or 0, plan["steps_total"]
            step = f"step {min(done + 1, total) if running else done}/{total}"
            detail.append(f"{step} {', '.join(running)}" if running else step)
            if plan.get("round"):
                detail.append(f"round {plan['round']}")
            if plan.get("next_step"):
                detail.append(f"next: {plan['next_step']}")
            for one in steps:
                if one.get("waiting_for"):
                    detail.append(f"{one['step']} waits for {one['waiting_for']}")
        elif plan.get("phase"):
            detail.append(str(plan["phase"]))
        if detail:
            lines.append(f"  {f' {dot} '.join(detail)}")
        lines.extend(_disclosure_lines(plan))
    return lines


def _how_far(progress: Mapping[str, Any]) -> str:
    """What a running step said last about how far it is, in a few words: ``train, epoch 2, 120 of 800, loss
    0.31``."""
    parts = [str(progress["phase"])] if progress.get("phase") else []
    if progress.get("epoch") is not None:
        parts.append(f"epoch {progress['epoch']}")
    if progress.get("step") is not None:
        parts.append(
            f"{progress['step']} of {progress['of']}" if progress.get("of") else str(progress["step"])
        )
    elif progress.get("message"):
        parts.append(str(progress["message"]))
    metrics = progress.get("metrics") or {}
    numbers = [f"{name} {value:.3g}" for name, value in metrics.items() if isinstance(value, (int, float))]
    return ", ".join(parts + numbers[:LIVE_METRICS])


def _gear(stage: str) -> str:
    """The name of a gear for the user; ``data-2`` is the second run of the Data Gear. A pipeline that
    the site has added keeps its own name."""
    gear, _, number = stage.rpartition("-")
    if gear in _GEARS and number.isdigit():
        return f"{_GEARS[gear]} {number}"
    return _GEARS.get(stage, stage)


def _queue_parts(plan: Mapping[str, Any], since: float = 0.0) -> list[str]:
    """A queued plan's place (``2 of 3 in the queue``) and when it starts: in about the estimated wait,
    ``since`` seconds after the gateway estimated it, else when a plan slot is free."""
    parts = []
    if plan.get("position") and plan.get("queue_length"):
        parts.append(f"{plan['position']} of {plan['queue_length']} in the queue")
    wait = plan.get("estimated_wait_seconds")
    if wait is not None and wait - since > 0:
        parts.append(f"starts in about {_duration(wait - since)}")
    else:
        parts.append("it starts when a plan slot is free")
    return parts


def _disclosure_lines(plan: Mapping[str, Any]) -> list[str]:
    """The service's mandatory facts, kept separate from the live activity line."""
    return [f"  {plan['execution_disclosure']}"] if plan.get("execution_disclosure") else []


def _duration(seconds: float) -> str:
    """``42s``, ``14m 02s`` or ``1h 03m``."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def _clock(stamp: Any) -> str:
    """An ISO time as this machine's local ``HH:MM`` (the text itself when it is not one)."""
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone().strftime("%H:%M")
    except ValueError:
        return str(stamp)


class Waiting:
    """One live activity line per turn, cleared before the reply. Plain output gets stage changes."""

    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._activity: str | None = None
        self._start = time.monotonic()
        self._frame = 0

    def __enter__(self) -> "Waiting":
        """Start the timer (on a terminal)."""
        if self._renderer.color:
            self._thread = threading.Thread(target=self._spin, name="khai-cli-waiting", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the timer."""
        self.stop()

    def activity(self, tool: str) -> None:
        """Show a change immediately, coalescing repeated calls such as process polls."""
        label = _ACTIVITIES.get(tool, WAITING_TEXT)
        with self._renderer.lock:
            if label == self._activity or self._done.is_set():
                return
            self._activity = label
            if self._renderer.color:
                self._draw()
            else:
                self._renderer.info(f"  - {label}")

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
        while not self._done.wait(SPINNER_SECONDS):
            with self._renderer.lock:
                self._draw()

    def _draw(self) -> None:
        renderer = self._renderer
        frames = LIVE_FRAMES if renderer.unicode else SPINNER_FRAMES
        elapsed = _duration(time.monotonic() - self._start)
        text = f"{frames[self._frame % len(frames)]} {self._activity or WAITING_TEXT} ({elapsed} elapsed)"
        self._frame += 1
        # Leave the last column free so the next redraw clears the entire status.
        columns = min(renderer.width, shutil.get_terminal_size((80, 24)).columns)
        renderer.clear_line()
        renderer.out.write(renderer.style(text[:max(0, columns - 1)], "dim"))
        renderer.flush()
