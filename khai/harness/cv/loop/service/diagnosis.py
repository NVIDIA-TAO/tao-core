# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The diagnosis reads of the KHAI CV service: read-only evidence for explaining a failure.

``Diagnosis`` reads only what was saved — the plan store, the gear sessions' records, the models
store's listings and the gateway's log folder — never a worker, a Job or a model source; every
returned string's secrets are masked (``mask_secrets``). Intake and the plan supervisor use these
to explain a failure; they are the ``diagnose``, ``plan-history``, ``read-file`` and
``search-logs`` actions.
"""

import json
import re
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from khai.core.errors import NotFoundError, ValidationError
from khai.harness.cv.loop.records import DEFAULT_OWNER
from khai.harness.cv.loop.service.state import ServiceState, timestamp
from khai.harness.cv.runner.operations import loggable, mask_secrets, masked_json

# The diagnosis reads' bounds (``diagnose``, ``read_file``, ``search_logs``).
READ_LINES, READ_BYTES = 400, 64 * 1024  # most lines and bytes one read_file call returns
READ_LINE_BYTES = 4096  # a longer line comes back in pieces
READ_SCAN_BYTES = 64 * 1024 * 1024  # most bytes read_file passes over to reach its start line
TEXT_PROBE_BYTES = 8192  # a file with a NUL byte in its first bytes is binary
LOG_FILES = 10  # how many of the newest gateway logs a search reads
LOG_SCAN_BYTES = 64 * 1024 * 1024  # most log bytes a search reads, the newest
LOG_LINE_CHARS = 600
DEFAULT_LOG_LINES, MAX_LOG_LINES = 50, 200
GEAR_LOG_LINES = 40  # a diagnosed gear session's last log lines
TRACEBACK_LINES = 30  # unstamped lines kept after a kept log line (its traceback)
LOG_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}(?::\d{2})?)?")  # a search's since / until
LOG_STAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")  # how a gateway log line starts
# The CV service's evidence lines, which ``diagnose`` reads back from the gateway log: each drafted task
# (``draft_task``) and each refused call, with why (``_logged_refusal``, ``validate_revision``).
DRAFTED_EVENT = "task.drafted"
REFUSAL_EVENTS = frozenset(
    {
        "task.draft_failed",
        "plan.propose_failed",
        "plan.approve_failed",
        "plan.create_failed",
        "plan.replan_failed",
        "revision.propose_failed",
        "revision.invalid",
    }
)
# What a diagnosis shows of each refusal line, besides when and what was refused.
REFUSAL_FIELDS = ("error_code", "reason", "issues", "details", "plan_id", "idempotency_key", "digest")
REFUSALS_SHOWN = 5  # a diagnosis' latest refusals
# A plan's execution facts in the gateway log that a diagnosis shows: its stages' ends, rate limits and
# resumes (``plan.*``), and each warning about its gear sessions, steps and Jobs (a failed preflight,
# session, step or Job: ``gear.*``, ``step.failed``, ``job.finished``).
EXECUTION_EVENTS = frozenset(
    {
        "plan.stage_ended",
        "plan.rate_limited",
        "plan.resumed",
        "gear.preflight",
        "gear.session",
        "gear.session_resumed",
        "step.failed",
        "job.finished",
    }
)
EVENTS_SHOWN = 20  # a plan diagnosis' latest execution facts
DRAFTS_KEPT = 20  # the latest drafts a refused task is matched with (``from_draft``)
CHANGES_SHOWN = 20  # most of a draft's changes shown with a refusal


class Diagnosis:
    """The read-only diagnosis views of one owner's plans; ``views`` gives a stage's step detail."""

    def __init__(self, state: ServiceState, views: Any) -> None:
        self._state = state
        self._views = views

    def diagnose(self, plan_id: str | None = None, attempt: int | None = None) -> dict[str, Any]:
        """The evidence of a failure, to explain it. Reads only what was saved (no worker, Job or source
        is asked); secrets are masked.

        Without ``plan_id``, this conversation's (``_conversation_evidence``): its latest refused calls
        from the gateway log, each with why and the draft its task came from, its waiting proposal and
        its plans.

        With ``plan_id``, one attempt of the plan (default: its latest): the plan's status and reason,
        its latest execution facts in the gateway log (``events``: ``_execution_events``), its refused
        calls (``refusals``: a replan, a revision), the attempt's reason and, per stage, its outcome and
        steps (each failed step's ``error``, ``error_code`` and ``error_details``, whose ``remediation``
        says what fixes it), what its gear sessions saved (``sessions``: state, error, the model files
        they downloaded, their run's failed steps with their latest Jobs: each Job's result, the end of
        its log, its last progress and the compute journal's record) and each session's last gateway
        log lines (``log``)."""
        state = self._state
        if plan_id is None:
            if attempt is not None:
                message = "attempt is one attempt of a plan: give its plan_id"
                raise ValidationError("invalid_arguments", message, {"attempt": attempt})
            return self._conversation_evidence()
        plan = state.owned_plan(plan_id)
        found: dict[str, Any] = {
            "plan_id": plan_id,
            "status": plan.status.value,
            "reason": plan.reason,
            "events": self._execution_events(plan_id),
            "refusals": self._refusals(frozenset({plan_id}), conversation=False),
        }
        number = attempt if attempt is not None else len(state.store.attempts(plan_id))
        if number == 0:
            return masked_json({**found, "attempt": None, "stages": []})
        chosen = state.attempt(plan_id, number)
        stages = []
        for stage in state.store.stages(plan_id):
            if stage.attempt != number:
                continue
            sessions = state.runner.evidence(stage)
            for session in sessions:
                session["log"] = self._log_lines(
                    [f"[khai-gear-{session['job_id']}]"], last=GEAR_LOG_LINES
                )
            stages.append({**self._views.stage_detail(stage), "sessions": sessions})
        attempt_facts = {
            "attempt": number,
            "revision": chosen.revision,
            "attempt_reason": chosen.reason,
        }
        return masked_json({**found, **attempt_facts, "stages": stages})

    def _conversation_evidence(self) -> dict[str, Any]:
        """``diagnose`` without a plan: this conversation's latest refused calls (``refusals``, from the
        gateway log: a draft, a proposal, an approval, a plan, a replan or a revision, each with why
        and, when its task is one a draft completed, what that draft changed: ``_refusal``), the
        proposal waiting for the user's approval (``proposal``) and its plans (``plans``: each one's
        status, reason and when it was created)."""
        state = self._state
        plans = state.store.plans(state.owner)
        proposal = state.store.proposal(state.owner)
        log_dir = state.ports.log_dir
        return masked_json(
            {
                "log_dir": None if log_dir is None else str(log_dir),
                "refusals": self._refusals(
                    frozenset(plan.plan_id for plan in plans), conversation=True
                ),
                "proposal": None
                if proposal is None
                else {"digest": proposal.digest, "proposed_at": timestamp(proposal.created_at)},
                "plans": [
                    {
                        **self._views.brief(plan),
                        "reason": plan.reason,
                        "created_at": timestamp(plan.created_at),
                    }
                    for plan in plans
                ],
            }
        )

    def plan_history(self, plan_id: str) -> dict[str, Any]:
        """The plan store's record of the plan: every attempt with its stages and steps (errors, codes,
        details) and every plan command with its handling. A typed read of the plan store: no other
        plan or owner can be reached through it. Secrets are masked."""
        state = self._state
        plan = state.owned_plan(plan_id)
        stages = state.store.stages(plan_id)
        return masked_json(
            {
                "plan_id": plan_id,
                "status": plan.status.value,
                "reason": plan.reason,
                "attempts": [
                    {
                        "attempt": attempt.number,
                        "revision": attempt.revision,
                        "reason": attempt.reason,
                        "stages": [
                            self._views.stage_detail(stage)
                            for stage in stages
                            if stage.attempt == attempt.number
                        ],
                    }
                    for attempt in state.store.attempts(plan_id)
                ],
                "commands": [
                    {
                        "command_id": command.command_id,
                        "kind": command.kind.value,
                        "text": command.text,
                        "created_at": timestamp(command.created_at),
                        "handled_at": (
                            None if command.handled_at is None else timestamp(command.handled_at)
                        ),
                        "report": command.report,
                    }
                    for command in state.store.plan_commands(plan_id)
                ],
            }
        )

    def read_file(self, path: str, start: int = 1) -> dict[str, Any]:
        """Lines of one text file a diagnosis may read, from line ``start`` (1-based): a file in one of
        this owner's plan folders, a gear session record of one of its plans, or a text file of the
        models store (a release's listing, a model's training spec). ``path`` is absolute, as a tool
        result names it; links are followed only within those places. At most ``READ_LINES`` lines and
        ``READ_BYTES`` bytes a call (``next_start``: where the next call continues, None at the end);
        secrets are masked. ``unknown_file`` for any other path, ``binary_file`` for a binary file."""
        target = self._readable(path)
        lines: list[str] = []
        size, scanned, number, next_start = 0, 0, 0, None
        with target.open("rb") as stream:
            if b"\0" in stream.read(TEXT_PROBE_BYTES):
                raise ValidationError("binary_file", f"{path} is not a text file", {"path": path})
            stream.seek(0)
            while raw := stream.readline(READ_LINE_BYTES):
                number += 1
                scanned += len(raw)
                if number < start:
                    if scanned > READ_SCAN_BYTES:
                        break
                    continue
                if len(lines) >= READ_LINES or size >= READ_BYTES:
                    next_start = number
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                lines.append(mask_secrets(line))
                size += len(raw)
        return {"path": str(target), "start": start, "lines": lines, "next_start": next_start}

    def search_logs(
        self,
        text: str | None = None,
        plan_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int | None = None,
    ) -> dict[str, Any]:
        """The gateway log's latest lines about this conversation: lines naming one of its plans
        (``plan_id``: only that one) or the conversation itself, with ``text`` in them (any case) when
        given, logged from ``since`` to ``until`` when given (``YYYY-MM-DD[ HH:MM[:SS]]``, the log's
        own clock); the ``last`` ones (default ``DEFAULT_LOG_LINES``, at most ``MAX_LOG_LINES``), oldest
        first, with the traceback lines that follow them, each cut to ``LOG_LINE_CHARS`` and its secrets
        masked. Only the newest ``LOG_FILES`` logs are read. ``log_dir`` is None when this gateway keeps
        no log folder."""
        state = self._state
        if plan_id is not None:
            state.owned_plan(plan_id)
            scope = [plan_id]
        else:
            scope = [plan.plan_id for plan in state.store.plans(state.owner)]
            if state.owner != DEFAULT_OWNER:
                scope.append(state.owner)
        for limit in (since, until):
            if limit is not None and LOG_TIME.fullmatch(limit) is None:
                raise ValidationError(
                    "invalid_arguments",
                    f"{limit!r} is not a log time: use YYYY-MM-DD, YYYY-MM-DD HH:MM or"
                    " YYYY-MM-DD HH:MM:SS",
                    {"value": limit},
                )
        count = DEFAULT_LOG_LINES if last is None else max(1, min(last, MAX_LOG_LINES))
        log_dir = state.ports.log_dir
        lines = (
            self._log_lines(scope, text=text, since=since, until=until, last=count) if scope else []
        )
        return {"log_dir": None if log_dir is None else str(log_dir), "lines": lines}

    def _readable(self, path: str) -> Path:
        """``path`` resolved, when ``read_file`` may read it (see there); ``unknown_file`` otherwise."""
        state = self._state
        unknown = NotFoundError(
            "unknown_file",
            f"No readable file {path}: only files of this conversation's plan folders, its gear session"
            " records, its Jobs' folders and the models store's text files can be read, by their"
            " absolute path",
            {"path": path},
        )
        candidate = Path(path)
        if not candidate.is_absolute():
            raise unknown
        try:
            target = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            raise unknown from None
        if not target.is_file():
            raise unknown
        owned = [plan.plan_id for plan in state.store.plans(state.owner)]
        if any(target.is_relative_to((state.workspace / plan_id).resolve()) for plan_id in owned):
            return target
        records = state.ports.session_records
        if (
            records is not None
            and target.parent.parent == records.resolve()
            and target.suffix == ".json"
            and any(target.name.startswith(f"{plan_id}.") for plan_id in owned)
        ):
            return target
        jobs = state.ports.job_folders
        if jobs is not None and target.is_relative_to(jobs.resolve()):
            folder = target.relative_to(jobs.resolve()).parts[0]  # a Job's folder: <plan id>.<project>.<key>
            if any(folder.startswith(f"{plan_id}.") for plan_id in owned):
                return target
        stores = state.context.stores
        if stores is not None and target.is_relative_to(stores.models.resolve()):
            return target
        raise unknown

    def _log_lines(
        self,
        tokens: list[str],
        *,
        text: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int,
    ) -> list[str]:
        """The ``last`` gateway log lines naming one of ``tokens`` (see ``search_logs``)."""
        wanted = text.lower() if text else None
        # A token is not part of a longer id: plan-2 does not match plan-21.
        naming = re.compile("|".join(f"{re.escape(token)}(?![\\w-])" for token in tokens))
        kept: deque[str] = deque(maxlen=last)
        for log, offset in self._chosen_logs():
            follow = 0  # traceback lines still kept after a kept line
            for line in _log_file_lines(log, offset):
                if LOG_STAMP.match(line) is None:
                    if follow and line.strip():
                        kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                        follow -= 1
                    continue
                follow = 0
                stamp = line[:19]
                if (since and stamp[: len(since)] < since) or (
                    until and stamp[: len(until)] > until
                ):
                    continue
                if naming.search(line) is None:
                    continue
                if wanted is not None and wanted not in line.lower():
                    continue
                kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                follow = TRACEBACK_LINES
        return list(kept)

    def _chosen_logs(self) -> list[tuple[Path, int]]:
        """The gateway logs a search reads, oldest first, each with the byte its reading starts at: the
        newest ``LOG_FILES`` logs, together their newest ``LOG_SCAN_BYTES``. None without a log folder."""
        log_dir = self._state.ports.log_dir
        if log_dir is None or not log_dir.is_dir():
            return []
        logs = sorted(path for path in log_dir.glob("*.log") if path.is_file())[-LOG_FILES:]
        chosen, budget = [], LOG_SCAN_BYTES
        for log in reversed(logs):  # the newest bytes first, within the budget
            if budget <= 0:
                break
            size = log.stat().st_size
            chosen.append((log, max(0, size - budget)))
            budget -= size
        return chosen[::-1]

    def _log_records(self, events: frozenset[str]) -> Iterator[dict[str, Any]]:
        """The gateway log's records of ``events``, oldest first, each parsed (``_log_record``): its
        ``time``, ``level``, ``logger``, ``event`` and ``fields``. Whole lines, not cut."""
        for log, offset in self._chosen_logs():
            for line in _log_file_lines(log, offset):
                if not any(event in line for event in events):
                    continue
                record = _log_record(line)
                if record is not None and record["event"] in events:
                    yield record

    def _execution_events(self, plan_id: str) -> list[dict[str, Any]]:
        """The plan's latest execution facts in the gateway log (``EXECUTION_EVENTS``, at most
        ``EVENTS_SHOWN``, oldest first): every ``plan.*`` line and each warning or error about its gear
        sessions, steps and Jobs, each with its ``time``, ``event`` and fields (long values cut, secrets
        masked: ``loggable``)."""
        kept: deque[dict[str, Any]] = deque(maxlen=EVENTS_SHOWN)
        for record in self._log_records(EXECUTION_EVENTS):
            if record["fields"].get("plan_id") != plan_id:
                continue
            if record["event"].startswith("plan.") or record["level"] in (
                "WARNING",
                "ERROR",
                "CRITICAL",
            ):
                kept.append(
                    {"time": record["time"], "event": record["event"], **loggable(record["fields"])}
                )
        return list(kept)

    def _refusals(self, plan_ids: frozenset[str], *, conversation: bool) -> list[dict[str, Any]]:
        """The latest refused calls (``REFUSALS_SHOWN``, oldest first) of ``plan_ids`` and, with
        ``conversation``, of this conversation, from the gateway log: each one's evidence (``_refusal``),
        with the draft of the conversation its task came from."""
        drafts: deque[dict[str, Any]] = deque(maxlen=DRAFTS_KEPT)
        refusals: deque[dict[str, Any]] = deque(maxlen=REFUSALS_SHOWN)
        for record in self._log_records(REFUSAL_EVENTS | {DRAFTED_EVENT}):
            fields = record["fields"]
            if fields.get("plan_id") not in plan_ids and not (
                conversation and fields.get("session_id") == self._state.owner
            ):
                continue
            if record["event"] == DRAFTED_EVENT:
                drafts.append(record)
            else:
                refusals.append(_refusal(record, drafts))
        return list(refusals)



def _log_file_lines(log: Path, offset: int) -> Iterator[str]:
    """The lines of the gateway log ``log`` from byte ``offset`` on (a partial first line skipped)."""
    with log.open("rb") as stream:
        if offset:
            stream.seek(offset)
            stream.readline()  # a partial line
        for raw in stream:
            yield raw.decode("utf-8", "replace").rstrip("\r\n")


# A gateway log line as ``harness/logs.py`` writes it: ``TextFormatter``'s ``time level logger [thread]
# event key=value…`` (each value bare, or JSON when it has a space or a quote, or is not a string), or
# ``JsonFormatter``'s one object (``message``: the event, its fields beside it).
_TEXT_RECORD = re.compile(
    r"(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\S* "
    r"(?P<level>[A-Z]+) (?P<logger>\S+) \[[^\]]*\] (?P<event>\S+)"
)
_TEXT_FIELD = re.compile(r"\s+([A-Za-z_]\w*)=")
_BARE_VALUE = re.compile(r"\S*")
_JSON_RECORD_KEYS = frozenset({"time", "level", "logger", "thread", "message", "exception"})
_JSON = json.JSONDecoder()


def _log_record(line: str) -> dict[str, Any] | None:
    """One gateway log line as ``{time, level, logger, event, fields}``, from either format the gateway
    writes (``_TEXT_RECORD``); None for a line of neither (a traceback's)."""
    if line.startswith("{"):
        try:
            entry = json.loads(line)
        except ValueError:
            return None
        if not isinstance(entry, dict) or not isinstance(entry.get("message"), str):
            return None
        head = {key: entry.get(key) for key in ("time", "level", "logger")}
        fields = {key: value for key, value in entry.items() if key not in _JSON_RECORD_KEYS}
        return {**head, "event": entry["message"], "fields": fields}
    head = _TEXT_RECORD.match(line)
    if head is None:
        return None
    return {**head.groupdict(), "fields": _text_fields(line, head.end())}


def _text_fields(line: str, position: int) -> dict[str, Any]:
    """The ``key=value`` fields of a text log line from ``position``: a value JSON when it parses as a
    whole word or more, else the bare word."""
    fields: dict[str, Any] = {}
    while (field := _TEXT_FIELD.match(line, position)) is not None:
        start = field.end()
        try:
            value, position = _JSON.raw_decode(line, start)
        except ValueError:
            position = start
        if position == start or (position < len(line) and not line[position].isspace()):
            bare = _BARE_VALUE.match(line, start)
            value, position = bare.group(), bare.end()
        fields[field.group(1)] = value
    return fields


_MISSING = object()
ABSENT = "(absent)"  # a value a draft's task lacks, as given or as completed


def _refusal(record: Mapping[str, Any], drafts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """A refusal line's evidence: when (``time``) and what (``event``) was refused, why
    (``REFUSAL_FIELDS``) and the blocks of the task or change it was given that its issues name (all of
    it when they name none). When that task is one of ``drafts`` (the conversation's earlier
    ``task.drafted`` lines), as given or as completed: ``from_draft``, the draft's time and digest, which
    of its tasks was refused (``refused``: ``given`` or ``completed``) and what the draft changed from
    the task it was given in those blocks (``changed``: each ``path``, ``given`` and ``completed``
    value, ``(absent)`` where one lacks it; at most ``CHANGES_SHOWN``, ``more_changes`` counts the
    rest)."""
    fields = record["fields"]
    found = {"time": record["time"], "event": record["event"]}
    found.update((key, fields[key]) for key in REFUSAL_FIELDS if key in fields)
    kind = next((key for key in ("task", "change") if key in fields), None)
    if kind is None:
        return found
    task = fields[kind]
    named = _named_blocks(fields.get("issues"), task)
    found[kind] = {key: task[key] for key in named} if named else task
    made = (draft for draft in reversed(list(drafts)) if task in _draft_tasks(draft))
    draft = next(made, None)
    if kind == "task" and draft is not None:
        given, completed = draft["fields"].get("task"), draft["fields"].get("completed")
        changed = [
            change
            for change in _changes(given, completed)
            if not named or _block(change["path"]) in named
        ]
        found["from_draft"] = {
            "time": draft["time"],
            "digest": draft["fields"].get("digest"),
            "refused": "completed" if task == completed else "given",
            "changed": changed[:CHANGES_SHOWN],
        }
        if len(changed) > CHANGES_SHOWN:
            found["from_draft"]["more_changes"] = len(changed) - CHANGES_SHOWN
    return found


def _named_blocks(issues: Any, task: Any) -> list[str]:
    """The top-level blocks of ``task`` that a refusal's ``issues`` name (``model`` in ``model: Value
    error, …``, ``kpi`` in ``kpi/objectives/0: …``; not ``model`` in ``methods/…/params/model``)."""
    if not isinstance(task, Mapping) or not isinstance(issues, list):
        return []
    text = "\n".join(str(issue) for issue in issues)
    return [
        key
        for key in task
        if re.search(rf"(?<![\w./-]){re.escape(str(key))}(?=[/:.\[\s,]|$)", text)
    ]


def _draft_tasks(draft: Mapping[str, Any]) -> tuple[Any, Any]:
    """A ``task.drafted`` line's task as completed and as given."""
    return draft["fields"].get("completed"), draft["fields"].get("task")


def _block(path: str) -> str:
    """A ``_changes`` path's top-level block (``model`` of ``model.id``, ``kpi`` of ``kpi.objectives[0]``)."""
    return re.split(r"[.\[]", path, maxsplit=1)[0]


def _changes(given: Any, completed: Any, path: str = "") -> list[dict[str, Any]]:
    """Where ``completed`` differs from ``given`` (a draft's task as given and as completed), value by
    value: ``{path, given, completed}``, ``(absent)`` for a value one of them lacks."""
    if isinstance(given, Mapping) and isinstance(completed, Mapping):
        keys = [*given, *(key for key in completed if key not in given)]
        return [
            change
            for key in keys
            for change in _changes(
                given.get(key, _MISSING),
                completed.get(key, _MISSING),
                f"{path}.{key}" if path else str(key),
            )
        ]
    if isinstance(given, list) and isinstance(completed, list) and len(given) == len(completed):
        return [
            change
            for index, (mine, theirs) in enumerate(zip(given, completed))
            for change in _changes(mine, theirs, f"{path}[{index}]")
        ]
    if given == completed:
        return []
    shown = {"given": given, "completed": completed}
    return [
        {"path": path, **{key: ABSENT if value is _MISSING else value for key, value in shown.items()}}
    ]
