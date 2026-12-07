# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's run record (``report.json``) and the report printed from it (``report.md``).

One record per plan, rebuilt from the loop and gear-session records each time a gear stage ends
(``record_state`` ``running``) and when the plan ends (``final``). Every number is copied from the
plan's records (Data Gear rounds, judged targets, budget, delivered model card) or computed here by a fixed
rule; the plan supervisor's own words appear only as its labelled ``planner_note``. The stop case,
each root cause's status and the next steps come from the rules in ``VOCABULARY``, never from a model.
``check`` refuses a record that contradicts itself; ``render`` prints ``report.md`` from the record
alone.

Not in this version: the test-set (benchmark) score (the sealed benchmark is not scored by a plan yet),
planning-model tokens per plan, and a root cause status outside the model.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from khai.harness.agents.decision_provenance import disclosure, summarize

SCHEMA_VERSION = "khai.run-record.v0.2"
RECORD_FILE, REPORT_FILE = "report.json", "report.md"
RUNNING, FINAL = "running", "final"
IMPROVED_BAR, HURT_BAR = 0.05, -0.05  # placeholders until Applied Science sets them
PAUSE_AFTER = 2  # attempts without a clear improvement
TOP_CAUSES = 5  # causes listed in the report and turned into next steps
FIRST_SCREEN_ACTIONS = 3
TUNING, POOL, TEST, TRAINING = "tuning", "pool", "test", "training"
ROLES = {  # dataset role -> its data role and what KHAI may do with it
    "proxy": {"role": TUNING, "may_train": False, "may_choose": True},
    "mining_pool": {"role": POOL, "may_train": True, "may_choose": False},
    "benchmark": {"role": TEST, "may_train": False, "may_choose": False},
    "training": {"role": TRAINING, "may_train": True, "may_choose": False},
}
PLANNING_MODEL_COUNTED = (
    "llm.call events tagged with the plan: the plan supervisor, the gear agent and Intake's turns about the "
    "plan; Intake's turns before the plan existed are not counted"
)
# What a CV method sends off the worker, by its module and name (methods not listed send nothing).
SENT_BY_METHOD = {
    (
        "gap_analysis",
        "astra_attribute",
    ): "tuning-set images and attribute claims, to its VLM endpoint (verification)",
}
TEST_NOT_SCORED = "not scored (a plan does not score the sealed benchmark yet)"
TEST_NOT_GIVEN = "not scored (no benchmark was given)"
START = "start"  # the delivered checkpoint is the one the attempt started from
KEEP_BEST_RULE = "keep a round only when it beats the best tuning-set score so far"
KEEP_TRAINED_RULE = "keep the trained checkpoint as it is (the workflow judges no candidate)"
NOTHING_TRAINED_RULE = "the workflow trains nothing: the end score is the start checkpoint's"
MINED = {"aimed_at": "all failed searches", "how": "searched the data pool"}
TRAINED = {"aimed_at": "the whole training set", "how": "trained on the user's training set"}
ONE_RUN = "one training run per round"

# How each stop case is decided (``stop_case``) and what it says.
STOP_RULES = {
    "target_met": "stop when a candidate meets every target",
    "teachers_tried": "stop when every allowed teacher was tried without meeting the targets",
    "budget": "stop when the GPU-hours are used",
    "user_stop": "stop when the user asks",
    "worker_failed": "stop when the worker fails its check before a gear runs",
    "step_failed": "stop when a step fails in a workflow that judges no candidate (it does not resume)",
    "completed": "stop when the workflow's steps have run (it judges no candidate)",
    "running": "the plan is still running",
}

VOCABULARY = {
    "data_roles": {
        TUNING: "scored every round to choose what to try and which round is best; never trained on",
        POOL: "where KHAI searches for new training images",
        TEST: "scores the final result once, at the end; never trained on, never used to choose",
        TRAINING: "the user's own training set: trained on as it is, never used to choose",
    },
    "group_map": "mean average precision over measured query IDs supplied for the group",
    "gain_over_failed": "the group's mAP change minus the change over measured mining seed queries",
    "verdicts": {
        "improved": f"the cause's gain over failed searches is {IMPROVED_BAR} or more mAP on the tuning set",
        "hurt": f"the cause's gain over failed searches is {HURT_BAR} or less",
        "unclear": "anything else: too small to call from one training run",
    },
    "statuses": {
        "open": "found; tried at most once without a clear result",
        "improved": "the last attempt improved it",
        "paused": f"{PAUSE_AFTER} attempts without a clear improvement; reopens when new data for it arrives",
    },
    "bars": "placeholders until Applied Science sets them",
    "gpu_hours": "hours GPU Jobs ran, as the plan's budget counts them: wall time, not multiplied by a Job's "
    "GPUs; a round recorded before its Jobs' run time was kept has none",
    "status_written_by": "the loop code, from the measurements and the rules above; never by a model",
}


def data_of(data: Mapping[str, Any], skipped: set[str]) -> dict[str, Any]:
    """The request's ``data`` without the ``if_present`` roles a plan's staging skipped: a skipped
    role reads as if it was never given (a skipped benchmark scores ``TEST_NOT_GIVEN``)."""
    return {
        role: entry
        for role, entry in data.items()
        if role not in skipped or not (isinstance(entry, Mapping) and entry.get("if_present"))
    }


def build(plan: Mapping[str, Any], state: str) -> dict[str, Any]:
    """The run record of ``plan``: a mapping the loop service assembles from its store, with
    ``plan_id``, ``status``, ``resumable`` (whether ``resume_plan`` takes it), ``reason`` (the plan
    supervisor's words), ``generated_at``, ``data``
    (the request's datasets by role), ``kpi`` (``metric``, ``target``, ``direction``, judged ``value``,
    ``met``; ``target`` and ``met`` None when the plan was given no target: it reports what it measured),
    ``budget`` (``gpu_hours``, ``gpu_hours_used``, ``max_teachers``, ``teachers_used``),
    ``attempts`` (each ``number``, ``teacher``, the Data Gear ``methods`` and ``rounds``), ``delivered``
    (the model card, or None while the plan runs), ``unjudged`` (the workflow judges no candidate: it
    keeps what it trained, ``Workflow.profile``), ``planning_model`` (its ``calls`` and tokens tagged
    with the plan, or None when the telemetry cannot total them), ``progress`` (the running stage's,
    or None) and ``wall_seconds`` (since the plan started, or None).
    """
    rounds = [
        {**record, "attempt": attempt["number"], "key": _round_key(attempt, record, plan["attempts"])}
        for attempt in plan["attempts"]
        for record in attempt["rounds"]
        if "effect" in record
    ]
    causes = _causes(rounds)
    base, unexplained = _failure_base(rounds)
    kpi, budget = plan["kpi"], plan["budget"]
    case = stop_case(plan["status"], bool(kpi["met"]), budget)
    if case == "worker_failed" and not plan["resumable"]:  # a failed workflow step: nothing to resume
        case = "step_failed"
    unjudged = bool(plan.get("unjudged"))
    delivered_round = _delivered_round(rounds, plan.get("delivered"), unjudged)
    start = _metric(rounds[0]["effect"]["metric_before"], kpi["metric"]) if rounds else None
    end = kpi.get("value")
    if start is None and delivered_round == START:  # the end score is the start checkpoint's own
        start = end
    rule = KEEP_BEST_RULE if not unjudged else KEEP_TRAINED_RULE if rounds else NOTHING_TRAINED_RULE
    route = TRAINED if unjudged else MINED
    spread = [f"{ONE_RUN}, so the run-to-run spread is not measured"] if rounds else []  # nothing trained
    test_set = TEST_NOT_SCORED if "benchmark" in plan["data"] else TEST_NOT_GIVEN
    record = {
        "header": {
            "schema_version": SCHEMA_VERSION,
            "run_id": plan["plan_id"],
            "record_state": state,
            "generated_at": plan["generated_at"],
            "status": plan["status"],
            "stop": {
                "case": case,
                "rule": STOP_RULES[case],
                "observed": _observed(case, budget),
                "planner_note": plan.get("reason"),
            },
            "target_met": kpi["met"],
            "headline": {
                "metric": kpi["metric"],
                "data_role": TUNING,
                "start": start,
                "end": end,
                "change": _change(rounds, delivered_round),
                "end_is": delivered_round,
                "target": kpi["target"],
                "direction": kpi["direction"],
                "gap": _gap(kpi, end),
            },
            "test_set": test_set,
            "main_caveat": "; ".join([*spread, test_set]),
        },
        "vocabulary": VOCABULARY,
        "constraints": {
            "datasets": {role: dict(ROLES[role]) for role in plan["data"]},
            "data_sent_off_site": _sent_off_site(plan["attempts"]),
            "budget": {
                "unit": "GPU-hours",
                "limit": budget["gpu_hours"],
                "spent": budget["gpu_hours_used"],
                "left": budget["gpu_hours"] - budget["gpu_hours_used"],
            },
        },
        "final": _final(
            plan.get("delivered"),
            {"delivered": delivered_round, "selection_rule": rule},
            {"metric": kpi["metric"], "start": start, "end": end},
        ),
        "failure_base": base,
        "root_causes": causes,
        "unexplained_share": unexplained,
        "iterations": {r["key"]: {**_iteration(r, kpi["metric"]), **route} for r in rounds},
        "next_actions": _next_actions(case, causes, rounds),
        "do_not_retry": [
            {"cause": key, "route": "search the data pool (every failed search)", "reason": "paused"}
            for key, cause in causes.items()
            if cause["status"] == "paused"
        ],
        "not_checked": [
            "the test set: " + test_set,
            "near copies and the same person across the tuning set and the data pool: not measured",
            *([f"the run-to-run spread: {ONE_RUN}"] if rounds else []),
            "whether the gain holds on live traffic",
            "what the planning model receives: not audited",
        ],
        "progress": plan.get("progress"),
        "cost": {
            "gpu_hours": budget["gpu_hours_used"],
            "wall_hours": plan["wall_seconds"] / 3600 if plan.get("wall_seconds") is not None else None,
            "gpu_hours_by_round": {r["key"]: _hours(r) for r in rounds},
            "images_added": sum(r["action"].get("selected") or 0 for r in rounds),
            "planning_model": (
                {**plan["planning_model"], "counted": PLANNING_MODEL_COUNTED}
                if plan.get("planning_model") is not None
                else None
            ),
        },
        "resume": {
            "possible": plan["resumable"],
            "how": f"ask KHAI to resume {plan['plan_id']}" if plan["resumable"] else None,
        },
        "provenance": {
            "decision_provenance": plan.get("decision_provenance", summarize([])),
            "teachers": [attempt["teacher"] for attempt in plan["attempts"]],
            "checkpoint_source": (plan.get("delivered") or {}).get("source"),
        },
    }
    check(record)
    return record


def stop_case(status: str, met: bool, budget: Mapping[str, Any]) -> str:
    """The stop case of a plan in ``status`` (``met``: every target met), by the order of
    ``STOP_RULES``."""
    if status == "candidate_found" and met:
        return "target_met"
    if status == "completed":
        return "completed"
    if status == "stopped":
        return "user_stop"
    if status == "failed":
        return "worker_failed"
    if status == "exhausted":
        return "budget" if budget["gpu_hours_used"] >= budget["gpu_hours"] else "teachers_tried"
    return "running"


def check(record: Mapping[str, Any]) -> None:
    """Refuse (``ValueError``) a record that contradicts itself."""
    header, issues = record["header"], []
    headline = header["headline"]
    end, target = headline["end"], headline["target"]
    if end is not None and target is not None:
        reaches = end >= target if headline["direction"] == "maximize" else end <= target
        if reaches is not header["target_met"] and header["stop"]["case"] != "running":
            issues.append(f"target_met {header['target_met']} but {end} vs target {target}")
    budget = record["constraints"]["budget"]
    if abs(budget["limit"] - budget["spent"] - budget["left"]) > 1e-9:
        issues.append("budget left is not limit minus spent")
    by_round = [h for h in record["cost"]["gpu_hours_by_round"].values() if h is not None]
    if sum(by_round) > budget["spent"] + 1e-6:
        issues.append(f"the rounds used {sum(by_round)} GPU-hours, more than the plan's {budget['spent']}")
    for key, cause in record["root_causes"].items():
        if cause.get("failed_queries") == 0 and cause["failing"] != 0:
            issues.append(f"{key}: {cause['failing']} affected with zero failed queries")
        if cause["share"] is not None and not 0 <= cause["share"] <= 1:
            issues.append(f"{key}: share {cause['share']} outside 0..1")
    for key, iteration in record["iterations"].items():
        before, after = iteration["tuning"]
        change = iteration["change"]
        if change is not None and before is not None and after is not None:
            if (after - before) * change["change"] < -1e-9 and abs(after - before) > change["ci95"]:
                issues.append(f"{key}: tuning {before} -> {after} disagrees with its change {change}")
    if issues:
        raise ValueError("The run record contradicts itself: " + "; ".join(issues))


def render(record: Mapping[str, Any]) -> str:
    """``report.md`` from the record alone: the first screen, then the detail."""
    header, final = record["header"], record["final"]
    headline, stop = header["headline"], header["stop"]
    verdicts = {True: "reached the target", False: "short of the target", None: "no target given"}
    verdict = verdicts[header["target_met"]]
    lines = [
        f"# KHAI run {header['run_id']}: {verdict}",
        "",
        f"_Record {header['record_state']}, {header['generated_at']}._",
        "",
        f"- **Why it stopped:** {stop['case'].replace('_', ' ')} ({stop['rule']}; {stop['observed']})",
        f"- **{headline['metric']} on the tuning set:** {_fmt(headline['start'])} → {_fmt(headline['end'])}"
        f"{_change_text(headline['change'])}; target {_goal(headline)}"
        + (f", short by {_fmt(headline['gap'])}" if header["target_met"] is False else ""),
        f"- **Test set:** {header['test_set']}",
        f"- **Model to use:** {_model_text(final, stop['case'])}",
        *_delivered_lines(final),
        f"- **Main caveat:** {header['main_caveat']}",
    ]
    if notice := disclosure(record.get("provenance", {}).get("decision_provenance", {})):
        lines.append(f"- **Decision fallbacks:** {notice}")
    actions = record["next_actions"]
    shown = "; ".join(f"{a['what']} ({a['who']})" for a in actions[:FIRST_SCREEN_ACTIONS])
    more = len(actions) - FIRST_SCREEN_ACTIONS
    lines.append(f"- **Next:** {shown or 'nothing for KHAI'}" + (f"; +{more} more below" if more > 0 else ""))
    progress = record.get("progress")
    if progress:
        lines.append(
            f"- **Running now:** step {progress.get('running')}, {progress.get('steps_done')} of "
            f"{progress.get('steps_total')} steps done, round {progress.get('round')}"
        )
    if stop["planner_note"]:
        lines.append(f"- **Plan supervisor's note:** {stop['planner_note']}")
    base, causes = record["failure_base"], record["root_causes"]
    if header["schema_version"] == "khai.run-record.v0.1":
        base = None  # This report recorded a mining seed count as its failure population.
    if base or causes:
        lines += ["", "## What held it back", ""]
        if base:
            lines.append(
                f"Gap analysis found {_fmt(base['failed'])} failures among {_fmt(base['of'])} samples "
                f"at the start of {base['round']} ({base['data_role']} set). Groups can overlap. "
                f"Outside all groups in {base['round']}: {_pct(record['unexplained_share'])}."
            )
        lines += [
            "",
            "| Cause | Group | Share of failures | Group mAP, first → last attempt "
            "| Gain over mining seeds | Status |",
            "|---|---|---|---|---|---|",
        ]
        for key, cause in list(causes.items())[:TOP_CAUSES]:
            first, last = cause["attempts"][0]["group_map"], cause["attempts"][-1]["group_map"]
            found_in = cause["found_in"]
            denominator = cause.get("failed_queries")
            share = f"n/a ({_fmt(cause['failing'])} affected in {found_in})"
            if denominator is not None:
                share = (
                    f"{_pct(cause['share'])} ({_fmt(cause['failing'])} of {_fmt(denominator)} in {found_in})"
                )
            lines.append(
                f"| {key} | {cause['name']} | {share} "
                f"| {_fmt(first[0])} → {_fmt(last[1])} "
                f"| {_signed(cause['attempts'][-1]['gain_over_failed'])} | {cause['status']} |"
            )
        if len(causes) > TOP_CAUSES:
            lines.append(f"\n{len(causes) - TOP_CAUSES} more causes in report.json.")
    lines += [
        "",
        "## Rounds",
        "",
        "| Round | Aimed at | Asked | Added | Tuning " + headline["metric"] + " | GPU-hours | Kept |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, it in record["iterations"].items():
        lines.append(
            f"| {key} | {it['aimed_at']} | {_fmt(it['asked'])} | {_fmt(it['added'])} "
            f"| {_fmt(it['tuning'][0])} → {_fmt(it['tuning'][1])}{_change_text(it['change'])} "
            f"| {_fmt(it['gpu_hours'])} | {_yes(it['kept'])} |"
        )
    budget = record["constraints"]["budget"]
    lines += [
        "",
        "## Data",
        "",
        "| Dataset | Role | May train | May choose |",
        "|---|---|---|---|",
        *(
            f"| {name} | {d['role']} | {_yes(d['may_train'])} | {_yes(d['may_choose'])} |"
            for name, d in record["constraints"]["datasets"].items()
        ),
        "",
        "Sent off the worker: "
        + (
            "; ".join(f"{d['method']}: {d['sends']}" for d in record["constraints"]["data_sent_off_site"])
            or "nothing by the CV methods"
        )
        + ".",
        "",
        "## Cost",
        "",
        f"{_fmt(budget['spent'])} of {_fmt(budget['limit'])} GPU-hours; "
        f"{_fmt(record['cost']['wall_hours'])} hours since the plan started; "
        f"{_fmt(record['cost']['images_added'])} images added; {_tokens(record['cost']['planning_model'])}.",
        "",
        "## Next steps",
        "",
        *(f"{n}. {a['what']} ({a['who']})" for n, a in enumerate(actions, 1)),
        "",
        "## Not checked",
        "",
        *(f"- {item}" for item in record["not_checked"]),
        "",
        "## Resume",
        "",
        record["resume"]["how"] or "This plan has ended; start a new plan to continue.",
        "",
    ]
    return "\n".join(lines)


def _sent_off_site(attempts: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """What the attempts' CV methods send off the worker (``SENT_BY_METHOD``)."""
    sent = {
        (module, method["name"]): SENT_BY_METHOD[(module, method["name"])]
        for attempt in attempts
        for module, method in (attempt.get("methods") or {}).items()
        if (module, method.get("name")) in SENT_BY_METHOD
    }
    return [{"method": f"{module}.{name}", "sends": what} for (module, name), what in sorted(sent.items())]


def _round_key(attempt: Mapping[str, Any], record: Mapping[str, Any], attempts: Sequence[Any]) -> str:
    key = f"r{record['iteration']}"
    return key if len(attempts) == 1 else f"t{attempt['number']}.{key}"


def _metric(metrics: Mapping[str, Any], name: str) -> float | None:
    value = metrics.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _causes(rounds: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The failure groups of every round as root causes, ``RC-01``… in order of first appearance (a
    group keeps its id across rounds), each with its attempts, verdicts and status."""
    causes: dict[str, dict[str, Any]] = {}
    keys: dict[str, str] = {}
    for record in rounds:
        failed = _failed_queries(record)
        for failure in record["root_causes"]["failures"]:
            if "group" not in failure:
                continue
            identity = failure.get("id") or failure["group"]
            if identity not in keys:
                keys[identity] = f"RC-{len(keys) + 1:02d}"
                causes[keys[identity]] = {
                    "name": failure["group"],
                    "kind": failure["kind"],
                    "found_in": record["key"],
                    "failing": failure["failing"],
                    "group_searches": failure["of"],
                    "failed_queries": failed,
                    "share": failure["failing"] / failed if failed else None,
                    "examples": failure["examples"],
                    "attempts": [],
                }
            group_map = failure["group_map"]
            gain = _gain(group_map, record["root_causes"].get("failed_map"))
            causes[keys[identity]]["attempts"].append(
                {
                    "round": record["key"],
                    "route": "search the data pool (every failed search)",
                    "group_map": [group_map["before"], group_map["after"]],
                    "of": group_map["of"],
                    "gain_over_failed": gain,
                    "verdict": _verdict(gain),
                }
            )
    for cause in causes.values():
        cause["status"] = _status(cause["attempts"])
    return causes


def _gain(group: Mapping[str, Any], failed: Mapping[str, Any] | None) -> float | None:
    """The group's mAP change minus the change of the round's measured mining seeds."""
    values = (group["before"], group["after"], *((failed or {}).get(k) for k in ("before", "after")))
    if any(v is None for v in values):
        return None
    return (group["after"] - group["before"]) - (failed["after"] - failed["before"])


def _verdict(gain: float | None) -> str:
    if gain is None:
        return "unclear"
    if gain >= IMPROVED_BAR:
        return "improved"
    return "hurt" if gain <= HURT_BAR else "unclear"


def _status(attempts: Sequence[Mapping[str, Any]]) -> str:
    if attempts and attempts[-1]["verdict"] == "improved":
        return "improved"
    return "paused" if len(attempts) >= PAUSE_AFTER else "open"


def _failed_queries(record: Mapping[str, Any]) -> int | None:
    """Older rounds stored the mining seed count under failed_queries and omitted analyzed_queries."""
    causes = record["root_causes"]
    analyzed = causes.get("analyzed_queries")
    if analyzed is None:
        return None
    failed, grouped = causes.get("failed_queries"), causes.get("grouped_queries")
    if failed is not None and (
        not 0 <= failed <= analyzed or (grouped is not None and not 0 <= grouped <= failed)
    ):
        raise ValueError(f"The run record contradicts itself: inconsistent failure counts in {record['key']}")
    return failed


def _failure_base(rounds: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any] | None, float | None]:
    """The first measured gap-analysis population and its fraction outside all reported groups."""
    for record in rounds:
        causes = record["root_causes"]
        failed, analyzed = _failed_queries(record), causes.get("analyzed_queries")
        if failed is not None and analyzed is not None:
            grouped = causes.get("grouped_queries")
            base = {"data_role": TUNING, "round": record["key"], "failed": failed, "of": analyzed}
            return base, 1 - grouped / failed if failed and grouped is not None else None
    return None, None


def _iteration(record: Mapping[str, Any], metric: str) -> dict[str, Any]:
    effect, action = record["effect"], record["action"]
    return {
        "asked": action.get("max_samples"),
        "added": action.get("selected"),
        "training_rows": action.get("training_rows"),
        "epochs": action.get("epochs"),
        "tuning": [_metric(effect["metric_before"], metric), _metric(effect["metric_after"], metric)],
        "change": effect.get("map_change"),
        "gpu_hours": _hours(record),
        "kept": effect.get("kept"),
    }


def _hours(record: Mapping[str, Any]) -> float | None:
    """The round's GPU-hours as the plan's budget counts them: the hours its GPU Jobs ran, not multiplied
    by their GPUs (``cost.execution_seconds``). None for a round recorded before its Jobs' run time was
    kept: its ``gpu_seconds`` alone are wall time x GPUs, which the budget does not count."""
    seconds = (record.get("cost") or {}).get("execution_seconds")
    return seconds / 3600 if seconds is not None else None


def _delivered_round(
    rounds: Sequence[Mapping[str, Any]], card: Mapping[str, Any] | None, unjudged: bool
) -> str | None:
    """The round whose checkpoint is delivered: the last kept round of the delivered attempt (its last
    round when the workflow judges no candidate: ``unjudged``, it keeps what it trained), else its
    starting checkpoint (``START``); None while the plan runs."""
    if card is None or card.get("from") is None:
        return None
    attempt = card["from"]["attempt"]
    kept = [r["key"] for r in rounds if r["attempt"] == attempt and (unjudged or r["effect"].get("kept"))]
    return kept[-1] if kept else START


def _change(rounds: Sequence[Mapping[str, Any]], delivered: str | None) -> dict[str, Any] | None:
    """The delivered round's KPI change with its 95% range (from that round's start)."""
    for record in rounds:
        if record["key"] == delivered:
            return record["effect"].get("map_change")
    return None


def _final(
    card: Mapping[str, Any] | None, checkpoints: Mapping[str, Any], tuning: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The delivered result: which checkpoint and by what rule (``checkpoints``), the model file, the
    tuning-set scores (``tuning``: metric, start, end), the other ``files`` in the delivery folder (name ->
    path) and, for a mining-only plan, what it ``mined`` (count, by failure kind, its files); None while
    the plan runs."""
    if card is None:
        return None
    return {
        "checkpoints": dict(checkpoints),
        "model": {
            "file": card.get("file"),
            "sha256": card.get("sha256"),
            "name": card.get("model"),
            "teacher": card.get("teacher"),
        },
        "tuning": dict(tuning),
        "test": None,
        "files": dict(card.get("files") or {}),
        "mined": dict(card["mined"]) if card.get("mined") else None,
    }


def _observed(case: str, budget: Mapping[str, Any]) -> str:
    used = f"{budget['gpu_hours_used']:.2f} of {budget['gpu_hours']} GPU-hours used"
    if case == "teachers_tried":
        return f"{budget['teachers_used']} of {budget['max_teachers']} teachers tried; {used}"
    return used


def _next_actions(
    case: str, causes: Mapping[str, Mapping[str, Any]], rounds: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Next steps from the stop case and the causes' statuses (rules, in this order)."""
    if case in ("target_met", "completed", "running"):
        return []
    if case == "worker_failed":
        return [
            {"who": "you", "what": "fix the worker, then ask KHAI to resume the plan", "from_cause": None}
        ]
    if case == "step_failed":
        return [
            {
                "who": "you",
                "what": "fix what the step's error names, then ask KHAI for a new plan",
                "from_cause": None,
            }
        ]
    hours = [h for h in (_hours(r) for r in rounds) if h is not None]
    per_round = sum(hours) / len(hours) if hours else None
    actions = []
    for key, cause in list(causes.items())[:TOP_CAUSES]:
        if cause["status"] == "open":
            actions.append(
                {
                    "who": "KHAI",
                    "what": f"another round on {cause['name']}",
                    "from_cause": key,
                    "gpu_hours": per_round,
                }
            )
        elif cause["status"] == "paused":
            actions.append(
                {"who": "you", "what": f"add labelled images of {cause['name']}", "from_cause": key}
            )
    if case == "budget":
        actions.append({"who": "you", "what": "approve more GPU-hours", "from_cause": None})
    if case == "teachers_tried":
        actions.append({"who": "you", "what": "allow another teacher or more rounds", "from_cause": None})
    return actions


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:,.0f}"
    return "n/a" if value is None else f"{value:,}" if isinstance(value, int) else str(value)


def _tokens(usage: Mapping[str, Any] | None) -> str:
    if usage is None:
        return "planning-model tokens: not recorded"
    return (
        f"planning model: {_fmt(usage['calls'])} calls, {_fmt(usage['input_tokens'])} input and "
        f"{_fmt(usage['output_tokens'])} output tokens ({usage['counted']})"
    )


def _yes(value: Any) -> str:
    return "n/a" if value is None else "yes" if value else "no"


def _signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _goal(headline: Mapping[str, Any]) -> str:
    if headline["target"] is None:
        return "none"
    return ("≥ " if headline["direction"] == "maximize" else "≤ ") + _fmt(headline["target"])


def _gap(kpi: Mapping[str, Any], end: float | None) -> float | None:
    """How far ``end`` is from the target (0.0 once met; None without a target or a score)."""
    if kpi["target"] is None or end is None:
        return None
    return 0.0 if kpi["met"] else abs(kpi["target"] - end)


def _change_text(change: Mapping[str, Any] | None) -> str:
    if not change:
        return ""
    return f" ({change['change']:+.3f} ± {change['ci95']:.3f}, {change['of']:,} searches)"


def _delivered_lines(final: Mapping[str, Any] | None) -> list[str]:
    """The first screen's lines on what the delivery folder holds besides the model: what a mining-only
    plan mined (how many pool samples, per failure kind, the file listing them) and the other files."""
    if not final:
        return []
    lines = []
    mined = final.get("mined")
    if mined:
        kinds = ", ".join(f"{k['kind']} ({k['failures']} failures)" for k in mined.get("by_kind") or [])
        where = mined.get("samples") or mined.get("selection")
        lines.append(
            f"- **Mined:** {mined.get('count')} pool samples"
            + (f" for {kinds}" if kinds else "")
            + (f"; listed in {where}" if where else "")
        )
    files = final.get("files") or {}
    if files:
        lines.append(f"- **Files delivered:** {', '.join(sorted(files.values()))}")
    return lines


def _model_text(final: Mapping[str, Any] | None, case: str) -> str:
    if final is None:
        return "not chosen yet: the plan is running" if case == "running" else "none: the plan delivered none"
    model = final["model"]
    shown = {
        "round": final["checkpoints"]["delivered"],
        "teacher": model["teacher"],
        "sha256": model["sha256"],
    }
    details = ", ".join(f"{name} {value}" for name, value in shown.items() if value is not None)
    return f"{model['file'] or 'no local file'}" + (f" ({details})" if details else "")


__all__ = [
    "FINAL",
    "RECORD_FILE",
    "REPORT_FILE",
    "RUNNING",
    "SCHEMA_VERSION",
    "build",
    "check",
    "render",
    "stop_case",
]
