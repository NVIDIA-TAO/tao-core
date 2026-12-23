# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CvService``: every action of the KHAI CV service, as the agents and the plan threads call it.

An action that changes a plan delegates the work to one part of the package: the plan writes
(``plans``), the stage lifecycle (``stages``), the choice of the next stage (``next_stage``), the
delivery (``delivery``) or the plan commands and what the user is told (``reporting``); one that
takes an idempotency key runs once per key (``_once``). An action that only reads answers from
what the parts share (``state``), the status views (``views``) and the reports due
(``reporting``). The loop rules are described in ``khai/harness/cv/README.md`` (The CV service).
"""

import copy
import json
import logging
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.cv.validation import digest as json_digest
from khai.core.cv.validation import inline_refs
from khai.core.errors import KhaiError, NotFoundError, ValidationError
from khai.harness.cv.documents import plain
from khai.harness.cv.gears import offered_gears
from khai.harness.cv.loop import plan_index, run_record
from khai.harness.cv.loop.layout import PLAN_FILE
from khai.harness.cv.loop.policies import policy_of, require
from khai.harness.cv.loop.records import DEFAULT_OWNER, LoopStatus, Plan
from khai.harness.cv.loop.service.code import CODE_DIR, CodeBundles
from khai.harness.cv.loop.service.delivery import Delivery
from khai.harness.cv.loop.service.diagnosis import Diagnosis
from khai.harness.cv.loop.service.evaluation import (
    EvaluationSet,
    ReplaySet,
    StudyEvaluator,
    owned_study,
    successful_trial,
)
from khai.harness.cv.loop.service.experiments import EXPERIMENT_STEP, Experiments
from khai.harness.cv.loop.service.follow_up import FollowUps
from khai.harness.cv.loop.service.next_stage import NextStage
from khai.harness.cv.loop.service.plans import (
    DEFT_PROFILE_CHANGED,
    PlanWrites,
    _default_runtime,
    deft_change_text,
    deft_profile_change,
)
from khai.harness.cv.loop.service.reporting import Reporting
from khai.harness.cv.loop.service.run_records import RunRecords
from khai.harness.cv.loop.service.schemas import (
    ARGUMENTS_MESSAGE,
    DELIVERY_DIR,
    MAX_AGENT_RUNS,
    PLAN_IDS_SCHEMA,
)
from khai.harness.cv.loop.service.stages import StageLifecycle
from khai.harness.cv.loop.service.state import ServicePorts, ServiceState, WriteCall, timestamp
from khai.harness.cv.loop.service.views import Views, gears_view
from khai.harness.cv.loop.store import StoredResponse, draft_id
from khai.harness.cv.recipes import RECIPE_VERSION
from khai.harness.cv.runner.operations import masked_json
from khai.harness.cv.schema import require_schema
from khai.harness.cv.site.replay import RegisteredReplay
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)

# How many of the plans that most recently ran to their end give the typical run time a queued plan is
# expected to take (their median), for the queue's wait estimates.
TYPICAL_PLAN_SAMPLE = 20
_RAN_TO_END = (LoopStatus.CANDIDATE_FOUND, LoopStatus.EXHAUSTED, LoopStatus.COMPLETED)
# ``catalog``'s output, once per key (``_catalog_key``): the site it was computed for never
# changes while it stays cached; there is no TTL. Bounded: the oldest entry makes room.
_CATALOG_CACHE_LIMIT = 8
_CATALOG_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _catalog_key(state: ServiceState, task_profile: str | None) -> tuple[Any, ...] | None:
    """The key ``catalog``'s output is cached under: the ``task_profile`` asked, the digest of
    every describe document the offers join (a fetched one digests differently), and the digest
    of the site's configuration as the service holds it (its loaded defaults, task defaults,
    execution facts and endpoints). None when a part digests to no JSON — the catalog is then
    computed on every call."""
    offers = state.context.planning_offers()
    try:
        describes = tuple(
            sorted(
                (key, json_digest(document))
                for key, document in (
                    offers.documents.items() if offers is not None else ()
                )
            )
        )
        site = json_digest(
            {
                "defaults": state.context.defaults,
                "site_defaults": state.ports.defaults.values,
                "execution": state.ports.execution,
                "endpoints": (state.context.llm_endpoint, state.context.vlm_endpoint),
            }
        )
    except (TypeError, ValueError):
        return None
    return (task_profile, describes, site)


class CvService:
    """Not thread-safe: callers serialize access (``run_action`` holds a file lock)."""

    def __init__(self, ports: ServicePorts, workspace: Path, owner: str = DEFAULT_OWNER) -> None:
        self._ports = ports
        self._state = ServiceState(ports, workspace, owner)
        self._recorded_profiles: dict[str, Any] = {}  # by plan: its record's DEFT profile (it never changes)
        self._run_records = RunRecords(self._state)
        self._lifecycle = StageLifecycle(self._state, self._run_records)
        self._plans = PlanWrites(self._state, self._lifecycle)
        self._next_stage = NextStage(self._state, self._lifecycle, self._plans)
        self._follow_ups = FollowUps(self._state, self._lifecycle, self._plans, self._next_stage)
        self._code = CodeBundles(self._state, self._follow_ups)
        self._experiments = Experiments(self._state, self._code)
        self._lifecycle.experiments = self._experiments
        self._views = Views(self._state, self._next_stage)
        self._delivery = Delivery(
            self._state, self._lifecycle, self._plans, self._next_stage, self._views, self._run_records
        )
        self._reporting = Reporting(self._state)
        self._diagnosis = Diagnosis(self._state, self._views)
        self._run_seconds: dict[str, float] = {}  # by plan that ran to its end: how long it ran

    def catalog(self, task_profile: str | None = None) -> dict[str, Any]:
        """What a plan on this site can name: its model bindings (``models``), the workflows a
        request may run (``workflows``: the catalog's workflow rows, each with the gears it
        needs and its settings), the offered step types a custom workflow composes (``steps``:
        id, gear, summary, options and which are required, dataset roles, needs, gives), the
        gears a next stage may choose (``gears``: what each addresses, the workflow a stage of
        it runs by default and its guide, as ``status`` shows them) and the recipe of a stage
        by its place in an attempt (``first``, ``following``).
        ``task_profile`` keeps the bindings of that profile, the workflows one of them can
        run and the steps an operation of one runs. The workflows, steps and gears are the
        installed describe documents': none without a gear.

        The whole output is cached under ``_catalog_key``: the same site answers the same.
        """
        key = _catalog_key(self._state, task_profile)
        cached = _CATALOG_CACHE.get(key)
        if cached is not None:
            return copy.deepcopy(cached)
        places = {"first": self._state.stage_ports.first, "following": self._state.stage_ports.following}
        recipes = {
            place: [{"step": step.name, "operation": step.operation} for step in port.steps]
            for place, port in places.items()
        }
        output = {
            "models": self._state.catalog.summaries(task_profile),
            "workflows": self._state.catalog.workflows(task_profile),
            "steps": self._state.catalog.steps(task_profile),
            "gears": gears_view(offered_gears(self._state.context)),
            "recipe_version": RECIPE_VERSION,
            "recipes": recipes,
            "planning": self._state.compiler.input_requirements(task_profile),
        }
        if key is not None:
            while len(_CATALOG_CACHE) >= _CATALOG_CACHE_LIMIT:
                _CATALOG_CACHE.pop(next(iter(_CATALOG_CACHE)))
            _CATALOG_CACHE[key] = copy.deepcopy(output)
        return output

    def model(self, model_id: str) -> dict[str, Any]:
        """A site binding's catalog row, its configuration, its named ``presets`` (each a description and
        the settings it sets) and the configuration schema, with its ``$defs`` references inlined (model
        providers reject ``$ref`` inside tool results)."""
        host = self._state.catalog.get(model_id)
        row = next(row for row in self._state.catalog.summaries() if row["id"] == host.id)
        return {
            **row,
            "config": host.binding.config,
            "presets": host.binding.spec.manifest.get("presets") or {},
            "config_schema": inline_refs(
                plain((host.binding.spec.configuration or {}).get("schema") or {})
            ),
            "supports_epochs": bool(host.binding.spec.manifest.get("supports_epochs")),
        }

    def draft_task(self, task: Any, provided: Any = None, texts: Any = None) -> dict[str, Any]:
        """Complete and check ``task`` (``PlanCompiler.draft``); ``provided`` lists the field paths
        the user stated and ``texts`` their messages (the service detects the stated fields in
        them), for the draft's provided / inferred / defaulted report. The gateway log
        gets the task as given and as completed, with its digest (``task.drafted``, INFO), or why
        it was refused (``task.draft_failed``, ``_logged_refusal``)."""
        with self._logged_refusal("task.draft_failed", task=task):
            self._checked(task)
            draft = self._state.compiler.draft(task, provided, texts)
        draft = {
            **draft,
            "draft": {"id": draft_id(draft["digest"]), "sha256": draft["digest"]},
        }
        with self._state.store.transaction():
            # The proposal of this task carries the draft's field classification forward, so a
            # value the service resolved or defaulted stays ``defaulted`` on an echoed task.
            self._state.store.put_draft(
                self._state.owner, draft["digest"], draft, self._state.clock()
            )
        log_event(
            _LOGGER,
            "task.drafted",
            session_id=self._state.owner,
            digest=draft["digest"],
            task=masked_json(task),
            completed=masked_json(draft["task"]),
        )
        return draft

    def validate_revision(self, plan_id: str, gears: Any) -> dict[str, Any]:
        """Check a gears draft for the plan's next revision; when valid, return the full gears. An
        invalid draft's issues are logged (``revision.invalid``, WARNING)."""
        context = self._state.gears_context(self._state.owned_plan(plan_id))
        issues = self._state.teachers.revision_issues(gears, context)
        if issues:
            log_event(
                _LOGGER,
                "revision.invalid",
                level=logging.WARNING,
                session_id=self._state.owner,
                plan_id=plan_id,
                issues=masked_json(issues),
            )
            return {"valid": False, "issues": issues}
        return {"valid": True, "issues": [], "gears": self._state.teachers.compile(gears, context)}

    def status(self, plan_id: str | None = None, lease: str | None = None) -> dict[str, Any]:
        """The owner's plans, or one plan's view. With ``lease`` (an executor id), also take or
        renew that executor's lease on the started plan."""
        if plan_id is None:
            return {"plans": [self._views.brief(plan) for plan in self._state.store.plans(self._state.owner)]}
        plan = self._state.owned_plan(plan_id)
        if lease is not None and plan.started_at is not None and not plan.status.terminal:
            with self._state.store.transaction():
                plan = self._plans.leased(plan, lease)
        view = self._views.view(plan)
        # an idle plan an approved study decides on still waits: on the study's decision
        study_view = self._experiments.decision_view(plan)
        if study_view is not None:
            view.update(study_view)
        return view

    def plan_revisions(self, plan_id: str, revision: int | None = None) -> dict[str, Any]:
        """The plan's revisions (number, decision, time) and the full PlanSpec of ``revision``
        (the current one when omitted)."""
        plan = self._state.owned_plan(plan_id)
        wanted = plan.revision if revision is None else revision
        spec = self._state.store.revision(plan_id, wanted)
        if spec is None:
            raise NotFoundError(
                "unknown_revision",
                f"Plan {plan_id} has no revision {wanted}",
                {"plan_id": plan_id, "revision": wanted},
            )
        summaries = self._state.store.revision_summaries(plan_id)
        record = self._plans.plan_record(plan_id)
        return {
            "plan_id": plan_id,
            "current_revision": plan.revision,
            "revisions": [{**item, "created_at": timestamp(item["created_at"])} for item in summaries],
            "spec": spec,
            "origin": None if record is None else record.get("origin"),
        }

    def queue(self) -> dict[str, Any]:
        """Every owner's plans, for the plan scheduler, oldest first: ``queued`` (waiting to be
        started, with no pending plan command), ``executing`` (started and not ended, with their
        lease — an idle task plan waits for a follow-up without an execution, so it is left out
        and its next stage re-enters here when it starts), ``commands`` (queued, idle or ended
        plans with a pending plan command, which no execution handles), ``resuming`` (failed plans
        the scheduler resumes by itself, with their ``resume_at`` and whether it has come: ``due``)
        and ``to_report`` (a start, a stage's end, an overdue decision, an end or a handled plan
        command the user has not been told about; a failed plan's end with its ``raw_error``).

        For the queue's wait estimates, each executing plan has ``remaining_seconds`` and each queued
        plan ``expected_seconds``: how much longer it is expected to run, or how long it is expected to
        run once started (``_expected_seconds``); None when that is not known."""
        plans = self._state.store.plans()
        now = self._state.clock()
        typical = self._typical_run_seconds(plans)
        with_commands = {command.plan_id for command in self._state.store.pending_commands()}
        # an idle plan a pending study decides on is executing: the plan supervisor's next
        # execution answers its decision — and it is never also listed under commands
        with_studies = {
            plan.plan_id
            for plan in plans
            if plan.status is LoopStatus.IDLE and self._experiments.pending(plan) is not None
        }
        executing = [
            {
                **self._reporting.entry(plan),
                "status": plan.status.value,
                "executor_id": plan.executor_id,
                "leased": plan.lease_until is not None and plan.lease_until > now,
                "remaining_seconds": self._expected_seconds(plan, typical, now),
            }
            for plan in plans
            if plan.started_at is not None
            and not plan.status.terminal
            and (plan.status is not LoopStatus.IDLE or plan.plan_id in with_studies)
        ]
        return {
            "queued": [
                {
                    **self._reporting.entry(plan),
                    "expected_seconds": self._expected_seconds(plan, typical, now),
                }
                for plan in plans
                if plan.status is LoopStatus.QUEUED and plan.plan_id not in with_commands
            ],
            "executing": executing,
            "commands": [
                {**self._reporting.entry(plan), "status": plan.status.value}
                for plan in plans
                if plan.plan_id in with_commands
                and plan.plan_id not in with_studies
                and (
                    plan.status is LoopStatus.QUEUED
                    or plan.status is LoopStatus.IDLE
                    or plan.status.terminal
                )
            ],
            "resuming": [
                {
                    **self._reporting.entry(plan),
                    "resume_at": timestamp(plan.auto_resume_at),
                    "due": plan.auto_resume_at <= now,
                    "auto_resumes": plan.auto_resumes,
                }
                for plan in plans
                if plan.status is LoopStatus.FAILED
                and plan.auto_resume_at is not None
                and self._state.store.replaced_by(plan.plan_id) is None
            ],
            "to_report": [
                *(item for plan in plans for item in self._reporting.unreported(plan)),
                *(self._reporting.handled(command) for command in self._state.store.unreported_commands()),
            ],
        }

    def _typical_run_seconds(self, plans: Sequence) -> float | None:
        """The median run time of the ``TYPICAL_PLAN_SAMPLE`` plans created last that ran to their end
        (a candidate found, exhausted or completed: not failed or stopped), from their start to the
        end of their last stage; None before any did."""
        durations = []
        for plan in sorted(plans, key=lambda plan: plan.created_at, reverse=True):
            if plan.status not in _RAN_TO_END or plan.started_at is None:
                continue
            if plan.plan_id not in self._run_seconds:
                ends = [
                    stage.ended_at
                    for stage in self._state.store.stages(plan.plan_id)
                    if stage.ended_at
                ]
                if not ends:
                    continue
                self._run_seconds[plan.plan_id] = max(0.0, max(ends) - plan.started_at)
            durations.append(self._run_seconds[plan.plan_id])
            if len(durations) == TYPICAL_PLAN_SAMPLE:
                break
        return statistics.median(durations) if durations else None

    @staticmethod
    def _expected_seconds(plan, typical: float | None, now: float) -> float | None:
        """How long ``plan`` is expected to run from ``now``: a queued plan the typical run time
        (``typical``) and an executing one what is left of it, either way never past the maximum
        runtime the user gave it (``budget.wall_clock_s``; a default one, ``_default_runtime``,
        bounds the plan but says nothing of how long it runs). None when neither is known, or when
        an executing plan without such a limit has already run longer than the typical time."""
        bounds = []
        limited = not _default_runtime(plan)
        if plan.started_at is None:
            limit = plan.spec["budget"].get("wall_clock_s") if limited else None
            bounds += [value for value in (limit, typical) if value is not None]
        else:
            if plan.deadline is not None and limited:
                bounds.append(max(0.0, plan.deadline - now))
            if typical is not None and now - plan.started_at < typical:
                bounds.append(typical - (now - plan.started_at))
        return min(bounds) if bounds else None

    def post_command(
        self, idempotency_key: str, plan_id: str, command: Any, origin: Any = None
    ) -> dict[str, Any]:
        """Post the user's command about a plan (``change`` or ``stop``) for the plan supervisor.
        ``origin``: the user's request of the turn that posted it (``request_trace.ORIGIN_SCHEMA``),
        which the request trace of a plan that replaces this one keeps."""
        call = WriteCall(idempotency_key, "post_command", {"plan_id": plan_id, "command": command})
        return self._once(
            call,
            lambda: self._reporting.post_command(
                self._state.owned_plan(plan_id), command, origin
            ),
        )

    def reported(self, plan_id: str, event: str, ref: str | None = None) -> dict[str, Any]:
        """Record that the user was told about ``event`` (``REPORT_EVENTS``). ``ref`` is the
        ``to_report`` item's: the plan command for ``handled``, the stage (``<attempt>/<gear>``)
        for ``progress`` and ``decision_overdue``."""
        return self._reporting.reported(plan_id, event, ref)

    def record_run(self, plan_id: str, run: Any) -> dict[str, Any]:
        """Store an agent's report about the plan, at its current revision. With ``command_id``,
        the report is about that plan command and marks it handled; when handling it replaced
        the plan, the plan's other pending commands move to the new plan."""
        return self._reporting.record_run(plan_id, run)

    def runs(self, plan_id: str, last: int) -> dict[str, Any]:
        """The plan's last agent reports, oldest first."""
        self._state.owned_plan(plan_id)
        count = max(1, min(last, MAX_AGENT_RUNS))
        return {
            "plan_id": plan_id,
            "runs": [
                {
                    "revision": run.revision,
                    "agent": run.agent,
                    "report": run.report,
                    "created_at": timestamp(run.created_at),
                }
                for run in self._state.store.agent_runs(plan_id, count)
            ],
        }

    def report(self, plan_id: str) -> dict[str, Any]:
        """The plan's delivery report: its ``report.md`` and the ``report.json`` record behind it
        (``running`` while the loop runs, ``final`` once it ends)."""
        self._state.owned_plan(plan_id)
        directory = self._state.workspace / plan_id / DELIVERY_DIR
        record_path = directory / run_record.RECORD_FILE
        markdown_path = directory / run_record.REPORT_FILE
        if not record_path.is_file() or not markdown_path.is_file():
            raise NotFoundError(
                "report_not_written",
                f"Plan {plan_id} has no report yet: it is written when its first gear stage ends",
                {"plan_id": plan_id},
            )
        record = json.loads(record_path.read_text())
        return {
            "plan_id": plan_id,
            "state": record["header"]["record_state"],
            "markdown": markdown_path.read_text(),
            "record": record,
        }

    def attempt_result(self, plan_id: str, number: int) -> dict[str, Any]:
        self._state.owned_plan(plan_id)
        attempt = self._state.attempt(plan_id, number)
        stages = [stage for stage in self._state.store.stages(plan_id) if stage.attempt == number]
        return {
            "attempt": number,
            "revision": attempt.revision,
            "reason": attempt.reason,
            "stages": [self._views.stage_detail(stage) for stage in stages],
        }

    # --- diagnosis: read-only evidence for explaining a failure (Intake, the plan supervisor)

    def diagnose(self, plan_id: str | None = None, attempt: int | None = None) -> dict[str, Any]:
        """The evidence of a failure, to explain it: this conversation's refused calls without
        ``plan_id``, else one attempt of the plan (see ``Diagnosis.diagnose``)."""
        return self._diagnosis.diagnose(plan_id, attempt)

    def search_plans(self, sql: str) -> dict[str, Any]:
        """Find past plans: run ``sql``, one SQLite query a model wrote, over the plan index's ``plans``
        table (``plan_index.QUERY_COLUMNS``): one row per plan this gateway has, of every conversation,
        ``this_conversation`` 1 for this owner's. The index is brought up to date first. Returns
        ``plan_index.run_query``'s result; ``invalid_query`` for a query it refuses."""
        with self._plan_index() as index:
            rows = index.rows(config=plan_index.names_config(sql))
        visible = [{**row, "this_conversation": int(row["session_id"] == self._state.owner)} for row in rows]
        return plan_index.run_query(visible, sql)

    def plan_facts(self, plan_ids: Any) -> dict[str, Any]:
        """The facts of each plan of ``plan_ids`` (``plan_index.plan_facts``), of any conversation, for an
        observation of it: ``{"plans": [{plan_id, found, facts}]}`` in the order given. ``found`` is false,
        with no facts, for a plan this gateway does not have or whose record (``plan.json``) or run record
        (``report.json``) cannot be read."""
        require_schema(PLAN_IDS_SCHEMA, plan_ids, "invalid_arguments", ARGUMENTS_MESSAGE)
        found = []
        for plan_id in plan_ids:
            try:
                plan = self._state.store.plan(plan_id)
            except NotFoundError:
                found.append({"plan_id": plan_id, "found": False, "facts": None})
                continue
            documents = plan_index.read_documents(self._state.workspace / plan_id)
            if not (documents.record and documents.report):
                found.append({"plan_id": plan_id, "found": False, "facts": None})
                continue
            facts = plan_index.plan_facts(plan, self._state.store.stages(plan_id), documents)
            found.append({"plan_id": plan_id, "found": True, "facts": facts})
        return {"plans": found}

    @contextmanager
    def _plan_index(self) -> Iterator[plan_index.PlanIndex]:
        """The plan index, brought up to date with the loop store and the plans' folders."""
        path = self._ports.plan_index
        if path is None:
            raise ValidationError("plan_search_unavailable", "This gateway keeps no plan index")
        index = plan_index.PlanIndex(path)
        try:
            index.sync(self._state.store, self._state.workspace, self._ports.clock())
            yield index
        finally:
            index.close()

    def plan_history(self, plan_id: str) -> dict[str, Any]:
        """The plan store's record of the plan: every attempt with its stages and steps and every plan
        command with its handling (see ``Diagnosis.plan_history``)."""
        return self._diagnosis.plan_history(plan_id)

    def read_file(self, path: str, start: int = 1) -> dict[str, Any]:
        """Lines of one text file a diagnosis may read, from line ``start`` (see
        ``Diagnosis.read_file``)."""
        return self._diagnosis.read_file(path, start)

    def search_logs(
        self,
        text: str | None = None,
        plan_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int | None = None,
    ) -> dict[str, Any]:
        """The gateway log's latest lines about this conversation (see ``Diagnosis.search_logs``)."""
        return self._diagnosis.search_logs(
            text=text, plan_id=plan_id, since=since, until=until, last=last
        )

    def create_plan(
        self,
        idempotency_key: str,
        task: Any,
        expected_digest: str | None = None,
        origin: Any = None,
        user_prompts: Sequence[Mapping[str, str]] = (),
    ) -> dict[str, Any]:
        """Complete the task with the defaults and compile it into a plan, queued for the plan
        executor.

        With ``expected_digest``, only the exact task of that draft is compiled. ``user_prompts``:
        the conversation's user prompts, oldest first, whose latest ones the plan's record keeps
        (``_write_plan_record``). A refusal is logged with why and the task (``plan.create_failed``,
        ``_logged_refusal``).
        """
        call = WriteCall(idempotency_key, "create_plan", {"task": task, "digest": expected_digest})
        refused = {"idempotency_key": idempotency_key, "digest": expected_digest, "task": task}
        with self._logged_refusal("plan.create_failed", **refused):
            return self._once(
                call,
                lambda: self._checked(task)
                or self._plans.create_plan(
                    task, expected_digest, origin=origin, user_prompts=user_prompts
                ),
            )

    def propose_plan(
        self,
        idempotency_key: str,
        task: Any = None,
        expected_digest: str | None = None,
        origin: Any = None,
        provided: Any = None,
        texts: Any = None,
        draft: Any = None,
    ) -> dict[str, Any]:
        """Keep this owner's plan proposal for approval, replacing the one before; no plan exists
        until ``approve_plan``. The normal form is ``draft``: the ``{id, sha256}`` handle
        ``task-draft`` returned, whose stored completed task is proposed exactly. The full
        ``task`` form completes and checks it like ``create_plan`` (``provided`` and ``texts``
        classify its fields); with ``expected_digest``, only the exact task of that draft is
        proposed. Returns the draft (``task-draft``'s output). A refusal is logged with why and
        the task (``plan.propose_failed``, ``_logged_refusal``)."""
        call = WriteCall(
            idempotency_key,
            "propose_plan",
            {"task": task, "digest": expected_digest, "draft": draft},
        )
        refused = {
            "idempotency_key": idempotency_key,
            "digest": expected_digest,
            "task": task,
            "draft": draft,
        }
        with self._logged_refusal("plan.propose_failed", **refused):
            return self._once(
                call,
                lambda: self._checked(task if task is not None else {})
                or self._plans.propose_plan(
                    task,
                    expected_digest,
                    origin=origin,
                    provided=provided,
                    texts=texts,
                    draft_handle=draft,
                ),
            )

    def approve_plan(
        self,
        idempotency_key: str,
        user_prompts: Sequence[Mapping[str, str]] = (),
        origin: Any = None,
    ) -> dict[str, Any]:
        """Create the plan of this owner's proposal, exactly as proposed, queued for the plan
        executor; the proposal is then gone. ``no_proposal`` when there is none. ``user_prompts``
        as for ``create_plan``. A refusal is logged with why (``plan.approve_failed``,
        ``_logged_refusal``)."""
        call = WriteCall(idempotency_key, "approve_plan", {})
        with self._logged_refusal("plan.approve_failed", idempotency_key=idempotency_key):
            return self._once(
                call,
                lambda: self._plans.approve_plan(origin=origin, user_prompts=user_prompts),
            )

    def proposal(self) -> dict[str, Any]:
        """This owner's plan proposal waiting for approval (its draft and when it was proposed),
        or ``{"proposal": None}``. A proposal made with another DEFT profile than the gateway's
        now (``deft_profile_change``) gets a ``deft_profile_changed`` warning in its
        ``summary.warnings``, naming both: it cannot be approved until it is proposed again."""
        stored = self._state.store.proposal(self._state.owner)
        if stored is None:
            return {"proposal": None}
        draft = stored.draft
        change = deft_profile_change(draft["summary"], self._state.context.vlm_endpoint)
        if change is not None:
            # Made before the DEFT profile changed: show it as stale, so it is proposed again
            # before approval.
            summary = draft["summary"]
            stale = {
                "code": DEFT_PROFILE_CHANGED,
                "message": deft_change_text(change),
                "details": change,
            }
            draft = {
                **draft,
                "summary": {**summary, "warnings": [*(summary.get("warnings") or ()), stale]},
            }
        return {"proposal": {**draft, "proposed_at": timestamp(stored.created_at)}}

    def replan(self, idempotency_key: str, plan_id: str, change: Any, reason: str) -> dict[str, Any]:
        """Replace a plan because the user changed its goal: a new plan, linked to the old one.

        The new plan's task is the old plan's task with ``change`` applied (a partial TaskSpec;
        ``data`` or ``datasets`` replace the datasets as a whole), completed and checked like
        any new task. The old plan is stopped (unless it already ended) and keeps its history;
        the new plan records ``parent_plan_id`` and is queued like any new plan. A plan can be
        replaced once. A refusal is logged with why and the change (``plan.replan_failed``,
        ``_logged_refusal``).
        """
        call = WriteCall(
            idempotency_key, "replan", {"plan_id": plan_id, "change": change, "reason": reason}
        )
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key, "change": change}
        with self._logged_refusal("plan.replan_failed", **refused):
            return self._once(
                call,
                lambda: self._experiments.guard(plan_id)
                or self._checked(change)
                or self._plans.replan(self._state.owned_plan(plan_id), change, reason),
            )

    def start(self, idempotency_key: str, plan_id: str, executor: str) -> dict[str, Any]:
        """Start a queued plan for ``executor``: attempt 1's first stage, and the executor's lease."""
        call = WriteCall(idempotency_key, "start", {"plan_id": plan_id, "executor": executor})
        return self._once(call, lambda: self._plans.start(self._state.owned_plan(plan_id), executor))

    def propose(self, idempotency_key: str, plan_id: str, proposal: Any) -> dict[str, Any]:
        """Judge the latest stage and start the next model in a new revision. A refusal is logged
        with why (``revision.propose_failed``, ``_logged_refusal``)."""
        call = WriteCall(idempotency_key, "propose", {"plan_id": plan_id, "proposal": proposal})
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key}
        with self._logged_refusal("revision.propose_failed", **refused):
            return self._once(call, lambda: self._propose(plan_id, proposal))

    def _propose(self, plan_id: str, proposal: Any) -> dict[str, Any]:
        plan = self._state.owned_plan(plan_id)
        self._code.check_decision(proposal, "invalid_proposal")
        require(policy_of(plan).after_stage(self._next_stage.policy_view(plan)), "propose")
        return self._plans.propose(plan_id, proposal)

    def start_next_stage(self, idempotency_key: str, plan_id: str, decision: Any) -> dict[str, Any]:
        """Judge the latest stage and start the latest attempt's next stage: the offered gear
        ``decision`` names (``{judgment, gear, workflow?, settings?, reason}``), from the latest
        stage's checkpoint. Refused with ``stage_not_ready`` unless that stage succeeded and gave a
        checkpoint, ``nothing_unmet_for_gear`` when its verdict leaves nothing unmet,
        ``gear_not_offered`` for a gear the site does not offer, ``gear_does_not_address`` when the
        gear does not address what is unmet, ``gear_already_ran`` when the attempt already ran a
        stage of it and ``attempt_gpu_budget_exhausted`` when the attempt has no GPU hours left."""
        call = WriteCall(idempotency_key, "start_next_stage", {"plan_id": plan_id, "decision": decision})
        return self._once(
            call,
            lambda: self._code.check_decision(decision, "invalid_decision")
            or self._next_stage.start_next_stage(plan_id, decision),
        )

    def finish(self, idempotency_key: str, plan_id: str, decision: Any) -> dict[str, Any]:
        """End the loop with ``candidate_found`` or ``exhausted``."""
        call = WriteCall(idempotency_key, "finish", {"plan_id": plan_id, "decision": decision})
        return self._once(call, lambda: self._delivery.finish(plan_id, decision))

    def propose_follow_up(
        self, idempotency_key: str, plan_id: str, change: Any, reason: str
    ) -> dict[str, Any]:
        """Keep ``change`` as the idle task plan's pending follow-up and return its preview:
        the workflow it resolves to (id, version, steps, gear), its inputs as InputArtifacts
        (each ``{from_stage, slot}`` resolved to the artifact that stage gave), its settings and
        budget. Checked like a next stage's workflow plus run inputs; ``not_a_task_plan`` on an
        optimize plan, ``plan_not_idle`` unless the plan is ``idle``, ``from_stage_unknown`` /
        ``from_stage_slot_missing`` for a stage reference the plan has no artifact for."""
        call = WriteCall(
            idempotency_key,
            "propose_follow_up",
            {"plan_id": plan_id, "change": change, "reason": reason},
        )
        return self._once(
            call,
            lambda: self._experiments.guard(plan_id)
            or self._checked(change)
            or self._follow_ups.propose(plan_id, change, reason),
        )

    def approve_follow_up(self, idempotency_key: str, plan_id: str) -> dict[str, Any]:
        """Write the pending follow-up's revision (a ``follow_up`` decision with its resolved
        workflow, inputs and any raised budget), add its stage to the same attempt and start it;
        ``no_pending_follow_up`` when none was proposed."""
        call = WriteCall(idempotency_key, "approve_follow_up", {"plan_id": plan_id})
        return self._once(
            call,
            lambda: self._experiments.guard(plan_id) or self._follow_ups.approve(plan_id),
        )

    def _checked(self, value: Any) -> None:
        """Refuse a task or change naming a code bundle the owner has not approved
        (``CodeBundles.check_references``)."""
        self._code.check_references(value)

    def propose_code(self, idempotency_key: str, bundle: Any) -> dict[str, Any]:
        """Check an agent-written code bundle and keep it ``validated``: its digest, approval level
        and the preview a user approves (``CodeBundles.propose``)."""
        call = WriteCall(idempotency_key, "propose_code", {"bundle": bundle})
        return self._once(call, lambda: self._code.propose(bundle))

    def approve_code(self, idempotency_key: str, sha256: str) -> dict[str, Any]:
        """Record the user's approval of a bundle after its preview was shown."""
        call = WriteCall(idempotency_key, "approve_code", {"sha256": sha256})
        return self._once(call, lambda: self._code.approve(sha256))

    def run_code(
        self,
        idempotency_key: str,
        plan_id: str,
        sha256: str,
        of: str | None,
        gear: str | None,
        reason: str,
        resources: Any = None,
        variants: Any = None,
        from_stage: int | None = None,
        interactive: Any = None,
    ) -> dict[str, Any]:
        """Run a bundle on an idle task plan as a follow-up stage, within its approval level.
        ``resources``: a ``schema.code.CodeResources`` the sandbox then enforces; ``variants``: a
        warm batch's settings (one Job, ``run_variant`` per settings — exactly one with
        ``interactive``: the session's first turn); ``from_stage``: an earlier finished
        ``run_code`` stage whose workspace files are the run's ``input`` (exclusive with ``of``);
        ``interactive``: ``{max_turns, idle_s}`` to open a warm session on the Job — the answer
        carries its ``session_id``, the call's cached copy the same one on a retry. Supplied
        arguments only fingerprint the call."""
        call = WriteCall(
            idempotency_key,
            "run_code",
            {
                "plan_id": plan_id, "sha256": sha256, "of": of, "gear": gear, "reason": reason,
                **({"resources": resources} if resources is not None else {}),
                **({"variants": variants} if variants is not None else {}),
                **({"from_stage": from_stage} if from_stage is not None else {}),
                **({"interactive": interactive} if interactive is not None else {}),
            },
        )
        return self._once(
            call,
            lambda: self._experiments.guard(plan_id)
            or self._code.run(
                plan_id, sha256, of, gear, reason, resources, variants, from_stage, interactive
            ),
        )

    def edit_code(self, idempotency_key: str, sha256: str, edits: Any, reason: str) -> dict[str, Any]:
        """Write a child bundle of exact contextual edits (``CodeBundles.edit``): kept ``validated``
        — a parent's approval is never inherited."""
        call = WriteCall(
            idempotency_key,
            "edit_code",
            {"sha256": sha256, "edits": edits, "reason": reason},
        )
        return self._once(call, lambda: self._code.edit(sha256, edits, reason))

    def diff_code(self, sha256: str, other: str) -> dict[str, Any]:
        """The bounded unified diff of two of the owner's bundles' sources (``CodeBundles.diff``)."""
        return self._code.diff(sha256, other)

    def compare_code(self, plan_id: str, stages: Any) -> dict[str, Any]:
        """The execution evidence of the plan's ``run_code`` stages at ``stages``' positions —
        read-only, for comparing revisions (``CodeBundles.compare``)."""
        return self._code.compare(plan_id, stages)

    def code_session(self, plan_id: str, session_id: str) -> dict[str, Any]:
        """The live state of the plan's ``run_code`` session ``session_id`` — read-only, the
        worker's own words plus the stage's status (``CodeBundles.session``)."""
        return self._code.session(plan_id, session_id)

    def code_next(
        self,
        idempotency_key: str,
        plan_id: str,
        session_id: str,
        turn: int,
        settings: Any = None,
        close: bool = False,
    ) -> dict[str, Any]:
        """Queue the session's ``turn`` command (``settings``, or ``close`` to end it) — a queued
        acknowledgement only; the reply arrives on ``code-session`` (``CodeBundles.advance``)."""
        if not isinstance(close, bool):
            raise ValidationError("invalid_arguments", "code-next's close is a boolean")
        call = WriteCall(
            idempotency_key,
            "code_next",
            {
                "plan_id": plan_id, "session_id": session_id, "turn": turn,
                **({"settings": settings} if settings is not None else {}),
                **({"close": close} if close else {}),
            },
        )
        return self._once(
            call,
            lambda: self._experiments.guard(plan_id)
            or self._code.advance(
                plan_id, session_id, turn, settings, close, idempotency_key
            ),
        )

    def promote_code(self, idempotency_key: str, sha256: str, merge_request: str) -> dict[str, Any]:
        """Record the merge request that promotes an approved bundle into its gear."""
        call = WriteCall(idempotency_key, "promote_code", {"sha256": sha256, "merge_request": merge_request})
        return self._once(call, lambda: self._code.promote(sha256, merge_request))

    def read_code(
        self,
        sha256: str | None = None,
        path: str | None = None,
        start: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """One bundle with its sources, a bounded line window of one of its files (``path``,
        ``start``, ``limit``), or the owner's bundles."""
        return self._code.read(sha256, path, start, limit)

    def read_source(
        self, idempotency_key: str, plan_id: str, image: str, module: str, reason: str
    ) -> dict[str, Any]:
        """Read one module's source inside an image (``CodeBundles.read_source``): a read-only Job
        on an idle task plan, one of its ``code.automatic_runs``; a repeat of the same read answers
        from the plan's earlier stage."""
        call = WriteCall(
            idempotency_key,
            "read_source",
            {"plan_id": plan_id, "image": image, "module": module, "reason": reason},
        )
        return self._once(
            call,
            lambda: self._experiments.guard(plan_id)
            or self._code.read_source(plan_id, image, module, reason),
        )

    def study_evaluator(self, dataset: EvaluationSet) -> StudyEvaluator:
        """The host-only evaluator of one locked evaluation set — no agent action reaches
        it: ``dataset`` pins which studies it may score."""
        return StudyEvaluator(self._state, self._code, dataset, self._once)

    def registered_evaluator(
        self,
        site: "ExecutionSite",
        study_id: str,
        stage: int,
        *,
        dataset_key: str,
        workspace_sha256: str,
        features_sha256: str,
        image: str,
        time_s: int,
        classes: int,
        baseline: tuple[int, ...],
        labels_sha256: str,
        labels: Callable[[], tuple[int, ...]],
        control: Any = None,
    ) -> StudyEvaluator:
        """Bind a trusted site's replay to an owned trial, never to a caller-supplied Job ID.

        Only the evaluator receives the private provider. The adapter gets the trial's
        plan and revision, and resolves its public inputs from the host's own stores.
        """
        study = owned_study(self._state, study_id)
        trial = successful_trial(study, stage)
        worker = RegisteredReplay(
            site, study.plan_id, trial["revision"], self._state.workspace / CODE_DIR, image, control
        )
        return self.study_evaluator(ReplaySet(
            dataset_key=dataset_key, workspace_sha256=workspace_sha256, classes=classes,
            baseline=baseline, labels_sha256=labels_sha256, labels=labels,
            read_artifact=worker.read_artifact, features_sha256=features_sha256,
            time_s=time_s, image=image, run_fresh=worker,
        ))

    def propose_study(
        self,
        idempotency_key: str,
        plan_id: str,
        objective: str,
        from_stage: int,
        max_trials: int,
        max_failed_trials: int,
        wall_s: int,
        session: Any = None,
    ) -> dict[str, Any]:
        """Preview a bounded experiment study on an idle task plan (``experiments.py``): its
        scope — the objective, the earlier succeeded ``run_code`` stage whose verified workspace
        every trial reads, the trial, failure and wall-time bounds — and the digest
        ``study-approve`` approves, exactly. ``session`` (``{gpu, max_turns, idle_s}``, absent
        for plain CPU trials) opts each trial into a live turn-taking session; a supplied one
        fingerprints the call."""
        call = WriteCall(
            idempotency_key,
            "propose_study",
            {
                "plan_id": plan_id, "objective": objective, "from_stage": from_stage,
                "max_trials": max_trials, "max_failed_trials": max_failed_trials,
                "wall_s": wall_s,
                **({"session": session} if session is not None else {}),
            },
        )
        return self._once(
            call,
            lambda: self._experiments.propose(
                plan_id, objective, from_stage, max_trials, max_failed_trials, wall_s,
                session=session,
            ),
        )

    def approve_study(
        self, idempotency_key: str, plan_id: str, digest: str
    ) -> dict[str, Any]:
        """Approve the plan's proposed study, exactly the preview's digest (``experiments.py``):
        the study starts ``deciding``, the idle plan's executor lease is released and the plan's
        ``status`` parks it on the study's ``gear_decision``."""
        call = WriteCall(
            idempotency_key,
            "approve_study",
            {"plan_id": plan_id, "digest": digest},
        )
        return self._once(call, lambda: self._experiments.approve(plan_id, digest))

    def study_status(self, plan_id: str) -> dict[str, Any]:
        """The plan's latest study (read-only): its id, state, version, scope, trials and
        rejections, or ``{"study": None}``."""
        return self._experiments.status(plan_id)

    def stop_study(self, idempotency_key: str, plan_id: str) -> dict[str, Any]:
        """Revoke the plan's active study: no more decisions; a running trial drains to the
        study's ``stopped``."""
        call = WriteCall(idempotency_key, "stop_study", {"plan_id": plan_id})
        return self._once(call, lambda: self._experiments.stop(plan_id))

    def close(self, idempotency_key: str, plan_id: str, reason: str) -> dict[str, Any]:
        """End an idle task plan (``completed``) and write its delivery (the best stage's model
        card and the final run record), as ``finish`` does an optimize plan's."""
        call = WriteCall(idempotency_key, "close", {"plan_id": plan_id, "reason": reason})
        return self._once(call, lambda: self._closed(plan_id, reason))

    def _closed(self, plan_id: str, reason: str) -> dict[str, Any]:
        self._experiments.guard(plan_id)
        closed = self._follow_ups.close(plan_id, reason)
        return {**closed, "delivery": self._delivery.completed(plan_id)}

    def answer_decision(self, idempotency_key: str, plan_id: str, decision: Any) -> dict[str, Any]:
        """Answer the decision the plan is parked on (``status`` ``decision``): a running
        stage's, or an idle plan's study decision (an ``experiment-<study>-<version>`` step —
        ``experiments.py``)."""
        call = WriteCall(idempotency_key, "answer_decision", {"plan_id": plan_id, "decision": decision})
        return self._once(call, lambda: self._answer_decision(plan_id, decision))

    def _answer_decision(self, plan_id: str, decision: Any) -> dict[str, Any]:
        step = decision.get("step") if isinstance(decision, Mapping) else None
        if isinstance(step, str) and step.startswith(f"{EXPERIMENT_STEP}-"):
            return self._experiments.answer(plan_id, decision)
        self._code.check_decision(decision, "invalid_decision")
        return self._next_stage.answer_decision(plan_id, decision)

    def resume_plan(
        self,
        idempotency_key: str,
        plan_id: str,
        automatic: bool = False,
        runtime_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume a plan that failed because its worker failed the preflight check, once the user fixed
        the worker, because its host killed a step's Job, once the host has the memory, or because
        the VLM endpoint of its gap analysis rate-limited it: the same plan (its
        revision, the proposal the user approved) runs again from where it stopped. Its failed stage
        runs again, and its step is submitted again by the next reconcile: the gear session continues
        its saved state, checking the worker again first, and runs its killed or rate-limited step
        again as a new attempt. The
        plan's lease is released for the plan executor, and the time it spent failed is not counted
        against its wall-clock budget. ``automatic``: the plan scheduler's resume of a plan waiting
        for it (``queue``'s ``resuming``), counted against ``max_auto_resumes``; a resume by the user
        starts that count again. ``runtime_config``: new values for settings that change only how the
        work runs (the teacher's ``runtime_config``, e.g. fewer data-loader workers after a Job was
        killed for memory), applied to the steps still to run and recorded with the gear session;
        ``not_runtime_config`` names any other setting. ``plan_not_resumable`` for a plan a failed
        step of its workflow
        ended (a plan that judges no candidate: it needs a new plan), ``plan_not_failed`` for a plan
        that did not fail, ``plan_replaced``
        for one that was replaced, ``no_automatic_resume`` for an automatic resume of a plan that
        waits for none."""
        arguments = {
            "plan_id": plan_id,
            **({"automatic": True} if automatic else {}),
            **({"runtime_config": dict(runtime_config)} if runtime_config else {}),
        }
        call = WriteCall(idempotency_key, "resume_plan", arguments)
        return self._once(
            call,
            lambda: self._lifecycle.resume_plan(
                self._state.owned_plan(plan_id), automatic, runtime_config or {}
            ),
        )

    def retry(self, idempotency_key: str, plan_id: str, retry: Any = None) -> dict[str, Any]:
        """Retry a plan that ended ``failed`` or ``exhausted``, from where it stopped — the user's
        command; the plan supervisor cannot issue it. A failed plan resumes its last stage
        unchanged; an exhausted one retries only with a raised budget (``retry {budget:
        {gpu_hours: <new total>}}``, else ``budget_exhausted``). The retry is recorded as a
        revision (``decided_by: user``) and the last stage runs its not-finished steps again —
        succeeded ones keep their results; a last stage that ended succeeded returns the plan to
        the plan supervisor's decision. A refusal is logged with why (``plan.retry_failed``)."""
        call = WriteCall(
            idempotency_key, "retry", {"plan_id": plan_id, "retry": retry if retry else {}}
        )
        refused = {"plan_id": plan_id, "idempotency_key": idempotency_key, "retry": retry}
        with self._logged_refusal("plan.retry_failed", **refused):
            return self._once(
                call,
                lambda: self._plans.retry(self._state.owned_plan(plan_id), retry or {}),
            )

    def stop(self, idempotency_key: str, plan_id: str, reason: str) -> dict[str, Any]:
        """Stop the loop; a running stage is cancelled by the next reconciles."""
        call = WriteCall(idempotency_key, "stop", {"plan_id": plan_id, "reason": reason})
        return self._once(call, lambda: self._lifecycle.stop(self._state.owned_plan(plan_id), reason))

    def reconcile(self) -> None:
        """Move every unfinished loop toward its plan: limits, job submission, polling and
        cancellation. A plan created with another DEFT profile is left to actions run with that
        profile (``_runs_here``): its gear sessions save and send its Astra Jobs with the profile of
        the action that submits or drives them."""
        for plan in self._state.store.active_plans():
            if plan.status is not LoopStatus.QUEUED and self._runs_here(plan):
                was_idle = plan.status is LoopStatus.IDLE
                self._lifecycle.reconcile(plan)
                if (
                    was_idle
                    and self._state.store.plan(plan.plan_id).status is LoopStatus.COMPLETED
                ):
                    self._delivery.completed(plan.plan_id)

    def _runs_here(self, plan: Plan) -> bool:
        """Whether this service's DEFT profile (``CvContext.vlm_endpoint``) is the one ``plan``'s
        record names (``resolved.vlm_endpoint``): the same model, base URL and credential reference.
        A plan whose record names none, or that has no readable record, runs with any profile."""
        recorded = self._recorded_profiles.get(plan.plan_id, False)
        if recorded is False:
            try:
                record = json.loads(
                    (self._state.workspace / plan.plan_id / PLAN_FILE).read_bytes()
                )
                recorded = record["resolved"].get("vlm_endpoint")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                recorded = None
            if not isinstance(recorded, Mapping):
                recorded = None
            self._recorded_profiles[plan.plan_id] = recorded
        if not recorded:
            return True
        current = self._state.context.vlm_endpoint
        return current is not None and _same_profile(recorded, current)

    @contextmanager
    def _logged_refusal(self, event: str, **fields: Any) -> Iterator[None]:
        """Log a call the block refuses (a ``KhaiError``) as ``event``, at WARNING: why (``_reason``,
        first on the line), then ``fields``, secret-looking text masked (``masked_json``); the error is
        raised on."""
        try:
            yield
        except KhaiError as error:
            refused = masked_json({**_reason(error), **fields})
            log_event(_LOGGER, event, level=logging.WARNING, session_id=self._state.owner, **refused)
            raise

    def _once(self, call: WriteCall, act: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        # ``transaction()`` is ``BEGIN IMMEDIATE``: the read of the stored response and the act
        # hold the write lock, so a concurrent service on the same store waits, then sees the
        # recorded response — it never double-spends the claim (a study's trial, a run's charge)
        with self._state.store.transaction():
            cached = call.cached(self._state.store, self._state.owner)
            if cached is not None:
                return cached
            fingerprint = call.fingerprint
            response = act()
            self._state.store.add_response(
                self._state.owner, call.idempotency_key, StoredResponse(call.action, fingerprint, response)
            )
        return response


def _same_profile(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Whether two DEFT profiles (``model``, ``base_url``, ``api_key_env``) are the same; a trailing
    slash of the base URL does not count."""
    return (
        recorded.get("model") == current.get("model")
        and str(recorded.get("base_url") or "").rstrip("/")
        == str(current.get("base_url") or "").rstrip("/")
        and recorded.get("api_key_env") == current.get("api_key_env")
    )


def _reason(error: KhaiError) -> dict[str, Any]:
    """Why ``error`` refused a call, as log fields: its ``error_code``, its message (``reason``), each
    of the ``issues`` it lists and its other ``details``. A refused task's ``defaults_applied`` is
    left out: what the defaults filled in is not why it was refused."""
    shown = {
        key: value
        for key, value in error.detail.items()
        if key not in ("issues", "defaults_applied", "ask_user")
    }
    return {
        "error_code": error.code,
        "reason": error.message,
        "issues": error.detail.get("issues"),
        "details": shown or None,
    }
