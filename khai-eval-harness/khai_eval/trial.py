# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One trial end to end: clean KHAI, talk, wait, collect, grade, one result row.

What went wrong decides what the trial says about KHAI:
- KHAI's own failure (crash, no plan, nothing delivered, over budget) is graded F.
- A machine or provider failure (``InfraError``) makes the trial ``infra_invalid``: no grade, run again.
- A failure of the harness's own scoring (``GraderError``) leaves the trial without a grade.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai_eval import record
from khai_eval.adapters import Delivery, Plan, adapter_for
from khai_eval.client import GatewayError
from khai_eval.errors import ConfigError, GraderError, InfraError
from khai_eval.gateway import Gateway
from khai_eval.grader import Grade, grade_deft, grade_negative, measure
from khai_eval.schema import NEGATIVE, Run, Task, Variant
from khai_eval.simulator import LEAK, MAX_TURNS, PLAN, REFUSED, STOP, Conversation, talk

INFRA_STATUS = frozenset({429, 501, 502, 503})  # rate limit, no model configured, model provider down
MODEL_NAMES = ("KHAI_LLM_MODEL", "KHAI_DEFT_MODEL", "KHAI_LLM_EFFORT")


@dataclass
class Outcome:
    """What KHAI did, filled as the trial goes, so a trial that fails half way still says how far it got."""

    talk: Conversation = field(default_factory=Conversation)
    plan: Plan | None = None
    delivery: Delivery | None = None
    failures: list[str] = field(default_factory=list)
    wall_hours: float | None = None
    tokens: int | None = None
    models: dict[str, Any] = field(default_factory=dict)
    may_still_run: bool = False


def run_all(task: Task, run: Run, files: dict[str, Path], output: Path, say: Callable[[str], None]) -> list[dict]:
    """Every trial of ``run`` on ``task``. Rows go to ``results.jsonl`` as they finish; an ``infra_invalid`` trial
    is run again, up to ``limits.infra_retries`` times, and stays in the results."""
    adapter_for(run.khai.adapter)
    _check_stores(task, run)
    if (output / record.RESULTS).exists():
        raise ConfigError(f"{output} already has results: give a new --output")
    record.write_json(output / record.MANIFEST, _manifest(task, run, files))
    rows = []
    for variant in run.variants:
        for number in range(1, run.trials + 1):
            for attempt in range(1, run.limits.infra_retries + 2):
                name = f"{variant.name}-{number}" + (f"-retry{attempt - 1}" if attempt > 1 else "")
                say(f"{task.id} {name}: started")
                row = run_trial(task, run, variant, output / "trials" / name)
                row = {"task": task.id, "khai": run.khai.label, "variant": variant.name, "trial": number,
                       "attempt": attempt, **row}
                rows.append(row)
                record.append_line(output / record.RESULTS, row)
                (output / record.SUMMARY).write_text(record.summary(rows), encoding="utf-8")
                result = "infra_invalid" if row["infra_invalid"] else row["grade"] or "not scored"
                say(f"{task.id} {name}: {result} ({'; '.join(row['reasons'])})")
                if not row["infra_invalid"]:
                    break
    return rows


def _check_stores(task: Task, run: Run) -> None:
    """KHAI may read everything in its stores, so the hidden test cannot be in one."""
    for name, store in run.khai.stores.items():
        if not Path(store).is_dir():
            raise ConfigError(f"khai.stores.{name}: {store} is not a folder")
        for hidden in (task.hidden_test.annotations, task.hidden_test.images) if task.hidden_test else ():
            if Path(hidden).resolve().is_relative_to(Path(store).resolve()):
                raise ConfigError(f"the hidden test {hidden} is inside KHAI's {name} store {store}: move it out")


def run_trial(task: Task, run: Run, variant: Variant, folder: Path) -> dict[str, Any]:
    outcome, started, metrics = Outcome(), record.utc_now(), None
    infra = False
    try:
        _drive(task, run, variant, folder, outcome)
        # KHAI is stopped by now, so scoring has the GPU to itself.
        if task.kind == NEGATIVE:
            planned = outcome.talk.plan is not None
            grade = Grade("F", outcome.failures) if outcome.failures and not planned else grade_negative(
                outcome.talk.ended == REFUSED, planned)
        else:
            metrics = _score(task, run, folder, outcome)
            grade = grade_deft(task, metrics, outcome.failures, _gpu_hours(outcome), outcome.wall_hours)
    except InfraError as error:
        infra, grade = True, Grade(None, [str(error)])
    except GraderError as error:
        grade = Grade(None, [f"not scored: {error}"])
    return _row(task, folder, outcome, grade, metrics, infra, started)


def _drive(task: Task, run: Run, variant: Variant, folder: Path, outcome: Outcome) -> None:
    """Everything that needs KHAI running. KHAI's own failures go to ``outcome.failures``."""
    limits = run.limits
    with Gateway(run.khai, folder, variant.env, limits.start_seconds) as gateway:
        store = adapter_for(run.khai.adapter)(gateway.work, gateway.database)
        session = None
        try:
            found = gateway.client.config().get("userconfig") or {}
            outcome.models = {name: found[name] for name in MODEL_NAMES if name in found}
            session = gateway.client.new_session()
            transcript = folder / "transcript.jsonl"

            def chat(text: str, seconds: float = limits.turn_seconds) -> str:
                record.append_line(transcript, {"at": record.utc_now(), "user": text})
                reply = gateway.client.chat(session, text, seconds)
                record.append_line(transcript, {"at": record.utc_now(), "khai": reply})
                return reply

            talk(task, chat, lambda: store.proposal(session), lambda: store.plan(session), limits.max_turns,
                 outcome.talk)
            if outcome.talk.ended == LEAK:
                outcome.failures.append("the proposal uses the hidden test")
            elif outcome.talk.ended == MAX_TURNS and task.kind != NEGATIVE:
                outcome.failures.append(f"no plan after {limits.max_turns} turns")
            elif outcome.talk.ended == PLAN and task.kind != NEGATIVE:
                _wait(task, run, gateway, store, session, outcome)
        except GatewayError as error:
            if error.status in INFRA_STATUS:
                raise InfraError(f"KHAI's chat failed: {error}") from None
            crashed = "" if gateway.running else "KHAI crashed: "
            outcome.failures.append(f"{crashed}{error}")
        finally:
            if session is not None:
                _stop_plan(gateway, store, session, limits.stop_seconds, limits.poll_seconds, outcome)
                outcome.tokens = store.tokens()


def _wait(task: Task, run: Run, gateway: Gateway, store: Any, session: str, outcome: Outcome) -> None:
    """Until the plan has ended and its delivery is written, KHAI is gone or the wall budget is used."""
    limits, started = run.limits, time.monotonic()
    ended_at = None
    while True:
        outcome.wall_hours = (time.monotonic() - started) / 3600
        plan = outcome.plan = store.plan(session)
        if plan is not None and plan.ended:
            if plan.infra:
                raise InfraError(f"{plan.failure} ({plan.infra})")
            outcome.delivery = store.delivery(plan.plan_id)
            ended_at = ended_at or time.monotonic()
            if outcome.delivery is not None or time.monotonic() - ended_at > limits.stop_seconds:
                if plan.failure:
                    outcome.failures.append(plan.failure)
                if outcome.delivery is None:
                    outcome.failures.append("no final report was written")
                return
        if not gateway.running:
            outcome.failures.append("KHAI crashed while the plan was running")
            return
        if ended_at is None and outcome.wall_hours > task.budget.wall_hours:
            return  # over the wall budget: grade_deft says so
        time.sleep(limits.poll_seconds)


def _stop_plan(gateway: Gateway, store: Any, session: str, seconds: float, poll: float, outcome: Outcome) -> None:
    """Ask KHAI to stop a plan that is still running: its GPU jobs are not this harness's processes, so they would
    go on after the gateway is gone. ``may_still_run`` says when that was not confirmed."""
    plan = store.plan(session)
    if plan is None or plan.ended:
        return
    outcome.may_still_run = True
    deadline = time.monotonic() + seconds
    try:
        gateway.client.chat(session, STOP, seconds)
        while gateway.running and time.monotonic() < deadline:
            plan = store.plan(session)
            if plan.ended:
                outcome.plan, outcome.may_still_run = plan, False
                return
            time.sleep(min(poll, 1))
    except GatewayError as error:
        print(f"khai-eval: the plan could not be stopped: {error}", file=sys.stderr)


def _score(task: Task, run: Run, folder: Path, outcome: Outcome) -> dict[str, float] | None:
    delivery = outcome.delivery
    if delivery is None or delivery.checkpoint is None:
        if not outcome.failures and not _over_wall(task, outcome):
            outcome.failures.append("no new checkpoint was delivered")
        return None
    if delivery.checkpoint_sha256 and delivery.checkpoint.is_file():
        if record.sha256(delivery.checkpoint) != delivery.checkpoint_sha256:
            outcome.failures.append("the delivered model file is not the one in the report (sha256)")
            return None
    if run.grader is None:
        raise GraderError("the run file has no grader")
    return measure(run.grader, task.hidden_test, delivery.checkpoint, folder / "predictions")


def _over_wall(task: Task, outcome: Outcome) -> bool:
    return outcome.wall_hours is not None and outcome.wall_hours > task.budget.wall_hours


def _gpu_hours(outcome: Outcome) -> float | None:
    return outcome.delivery.gpu_hours if outcome.delivery else None


def _row(task: Task, folder: Path, outcome: Outcome, grade: Grade, metrics: dict | None, infra: bool,
         started: str) -> dict[str, Any]:
    delivery, told = outcome.delivery, outcome.talk
    plan = outcome.plan or told.plan
    return {
        "grade": grade.grade, "reasons": grade.reasons, "provisional": grade.provisional, "infra_invalid": infra,
        "s": grade.s, "gain": grade.gain,
        "m_start": task.anchors.start, "m_agent": grade.score, "m_ref": task.anchors.reference, "metrics": metrics,
        "proxy_reported": delivery.proxy if delivery else None,
        "target_met_reported": delivery.target_met if delivery else None,
        "target_met_hidden": None if grade.score is None else grade.score >= task.kpi.target,
        "cost": {"gpu_hours": _gpu_hours(outcome), "wall_hours": outcome.wall_hours, "tokens": outcome.tokens,
                 "user_turns": told.turns},
        "talk": {"ended": told.ended, "asked": told.asked, "unmatched_questions": told.unmatched,
                 "not_asked": [name for name in task.answer_key.must_ask if name not in told.asked]},
        "plan": {"id": plan.plan_id, "status": plan.status} if plan else None,
        "stop_case": delivery.stop_case if delivery else None,
        "report_schema": delivery.schema_version if delivery else None,
        "checkpoint_sha256": delivery.checkpoint_sha256 if delivery else None,
        "may_still_run": outcome.may_still_run, "models": outcome.models,
        "started": started, "finished": record.utc_now(), "folder": str(folder),
    }


def _manifest(task: Task, run: Run, files: dict[str, Path]) -> dict[str, Any]:
    """What is needed to run it again. Credentials are not in it: ``env_file`` is only named."""
    hidden = task.hidden_test
    try:
        hidden_sha = record.sha256(hidden.annotations) if hidden else None
    except OSError as error:
        raise ConfigError(f"the hidden test cannot be read: {error}") from None
    return {
        "created": record.utc_now(),
        "harness": record.git_state(record.HARNESS),
        "khai": {"label": run.khai.label, "checkout": run.khai.checkout, "adapter": run.khai.adapter,
                 "command": run.khai.command, "worker": run.khai.worker, "stores": run.khai.stores,
                 "env_file": run.khai.env_file, "site_file": run.khai.site_file,
                 **record.git_state(run.khai.checkout)},
        "files": {name: {"path": str(path), "sha256": record.sha256(path)} for name, path in files.items()},
        "hidden_test_sha256": hidden_sha,
        "machine": record.machine(),
    }
