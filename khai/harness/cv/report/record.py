# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's run record (``report.json``) and the report printed from it (``report.md``).

One record per plan, rebuilt from the records of its runs each time a round or a gear ends
(``record_state`` ``running``) and when the plan ends (``final``). Every number is copied from the
plan's records (Data Gear rounds, judged targets, budget, delivered model card) or computed here by a fixed
rule; the plan supervisor's own words appear only as its labelled ``planner_note``, and those of an agent
that reviewed a round only as the ``note`` of that ``review``. The stop case,
each root cause's status and the next steps come from the rules in ``VOCABULARY``, never from a model.
The KPI's change from the start checkpoint (the baseline) to the delivered model is given absolute and
relative, for the plan and for each round. A plan that runs one workflow rather than the DEFT loop (an
evaluation, a gap analysis, mining or training on its own) also gets its ``outcome``: what its evaluation
scored, a summary of its gap analysis and what it mined. A plan can have several gears, one after the other
(``gears``). A round that has tried training ``settings`` is a trial, and one with a ``copy`` has made a small
copy of a model. What only one gear knows is in its class (``khai.harness.cv.plan.gear``): why its rounds
end, what the user can do then, and its section of the report. ``check`` refuses a record that contradicts
itself; ``render`` prints ``report.md`` from the record.

The test set (the request's benchmark) is scored once, after the final checkpoint was chosen: the
delivered Data Gear checkpoint (the winner) and the checkpoint it started from (the baseline) on the
sealed benchmark (``final.test``: the KPI metric of both, their change and how many samples it
averages; ``header.test_set`` says it in words). It is never trained on and never used to choose.

Each round's cost is its GPU-hours, the hours it took, the planning-model calls and tokens tagged with the
plan while it ran, and what its steps say they used of the models they call themselves, such as a gap
analysis's VLM (``iterations``). ``rounds_summary`` puts them beside the KPI, the other scores, the rows added
and the root causes found, worked on and improved, with a total; ``report.md`` and ``report.html`` print it
as the "Rounds summary".

Not in this version: a root cause status outside the model.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from khai.core.cv.vocab import Operation
from khai.core.workflow.names import StepType
from khai.core.workflow.references import has_reference
from khai.harness.cv.plan.review import REVIEW_SKILL
from khai.harness.cv.plan.spec import DATA_GEAR, kind_of
from khai.harness.cv.registries.workflows import MAKE_IMAGES
from khai.harness.cv.report import root_causes as ledger_report
from khai.harness.cv.report.rounds import USAGE_FIELDS, added_usage
from khai.harness.cv.report.steps import gave_text
from khai.harness.cv.report.tables import (
    METRIC_LABELS,
    change_pair,
    change_text,
    fmt,
    kept_text,
    nested,
    score_names,
    settings_text,
    signed,
    steps_text,
    yes,
)
from khai.harness.workflow.words import how_many

if TYPE_CHECKING:
    from khai.harness.cv.plan.gear import Gears

# v0.3 adds the KPI's absolute and relative change and the outcome; v0.4 drops provenance.decision_provenance
# (the gear agent's decisions), which readers of an older record ignore; v0.5 adds each DEFT round's choice
# between mining and generating (an iteration's ``choice``; a generate round's aim and causes' routes); v0.6
# each round's samples mined, generated and added, its training set and every tuning-set score; v0.7 a round
# that generated's verifier pass rate (``verifier_pass_rate`` of ``verifier_judged``) and generation time;
# v0.8 a round may mine and generate: its ``choice`` names the steps that got failures (``actions``, was one
# ``action``); v0.9 the test set's score (``final.test``); v0.10 the delivered model file's size
# (``final.model.size_bytes``; an older record has none); v0.11 the stop case says why the rounds ended
# (``ROUNDS_ENDED``) and what went wrong in a plan that failed (``problem``), the plan's targets besides the
# KPI (``header.other_targets``), which checkpoint a gap analysis looked at, and the test set may have no
# score of the start checkpoint (``baseline`` None); v0.12 what each gear of a plan did (``gears``; none in an
# older record), the ``gear`` of each iteration, the training ``settings`` that a trial of a search tried, and
# whether a round has ``failed``; v0.13 the small ``copy`` of the model that a round made (None in any other
# round), the round whose model a delivered copy was made from (``final.checkpoints.made_from``) with that
# model's score on the test set (``final.test.original``), and the stop cases ``no_fit`` and ``accuracy_met``;
# v0.14 the plans that this one builds on (``header.parent_plan_id`` and ``continues``) and what it has taken
# over from them (``taken_over``, an iteration's ``taken_from``), how often the test set was used
# (``final.test.times_used``), and how to go on after the plan (``resume.new_plan``, ``header.replaced_by``);
# v0.15 what an agent said about the rows of a round before it mined (an iteration's ``review``); v0.16 the
# steps of the site's own skills that the plan has run, and what they gave (``extra_steps``); v0.17 a round
# that ended the loop before it did anything about its failures aimed at nothing, and is no attempt of a root
# cause (whose ``attempts`` can be empty); v0.18 a round can send failure groups to a step of the site that
# makes rows for them (``OWN_ROUTE``): these rows are among the ``generated`` ones; v0.19 the synthetic images
# of a plan that only makes images (``outcome.generation`` and ``final.generated``); v0.20 the hours that each
# round took, what it used of the planning model and of the models that its steps call themselves (an
# iteration's ``wall_hours``, ``planning_model`` and ``step_model``; a root cause's ``step_model``; the cost's
# ``step_model`` and ``planning_model_outside_rounds``; None in an older record)
SCHEMA_VERSION = "khai.run-record.v0.20"
# the steps a round's router sends failures to
MINE, GENERATE = Operation.MINE.value, Operation.GENERATE.value
RECORD_FILE, REPORT_FILE, PAGE_FILE = "report.json", "report.md", "report.html"
RUNNING, FINAL = "running", "final"
IMPROVED_BAR, HURT_BAR = 0.05, -0.05  # placeholders until Applied Science sets them
IMPROVED = "improved"  # the verdict of an attempt that improved its cause
ROUNDS_SUMMARY = "Rounds summary"
SUMMARY_NOTE = (
    "Root causes: found in the round, worked on by it, and improved by it (its attempt has the verdict "
    "improved). In the total each cause counts once, and the GPU-hours and hours add up the rounds (the "
    "plan's own, with the scores of the start model, are under Cost)."
)
PAUSE_AFTER = 2  # attempts without a clear improvement
TOP_CAUSES = 5  # causes listed in the report and turned into next steps
TOP_FAILURES = 5  # failure groups an outcome's gap analysis lists, by the analyzer's rank
EXAMPLES = 3  # example sample ids of each listed failure group
POLICY_KEYS = ("top_k", "max_samples", "min_similarity")  # the mining policy an outcome shows
FIRST_SCREEN_ACTIONS = 3
TUNING, POOL, TEST, TRAINING, CALIBRATION = "tuning", "pool", "test", "training", "calibration"
ROLES = {  # dataset role -> its data role and what KHAI may do with it
    "proxy": {"role": TUNING, "may_train": False, "may_choose": True},
    "mining_pool": {"role": POOL, "may_train": True, "may_choose": False},
    "benchmark": {"role": TEST, "may_train": False, "may_choose": False},
    "training": {"role": TRAINING, "may_train": True, "may_choose": False},
    "calibration": {"role": CALIBRATION, "may_train": False, "may_choose": False},
}
PLANNING_MODEL_COUNTED = (
    "llm.call events tagged with the plan: the plan supervisor, the agents of its steps, and Intake's turns "
    "about the plan; Intake's turns before the plan existed are not counted"
)
STEP_MODELS_COUNTED = (
    "the models that the steps call themselves, such as the gap analysis's VLM, as each step's result says "
    "(a khai.model-usage output); n/a for a step whose image does not say it"
)
# What a CV method sends off the worker, by its module and name (methods not listed send nothing).
SENT_BY_METHOD = {
    (
        "gap_analysis",
        "astra_attribute",
    ): "tuning-set images and attribute claims, to its VLM endpoint (verification); the failure groups' "
    "names and error rates by round, to the same endpoint (advice on mining or generating)",
    (
        "gap_analysis",
        "astra_discover",
    ): "tuning-set images and queries, to its VLM endpoint (description of failed searches); those "
    "descriptions, and the names and error rates of the failure types by round, to the same endpoint (the "
    "failure types, and advice on mining or generating)",
    (
        "synthetic",
        "zimage_t2i_v2",
    ): "prompts built from the failure groups' attributes, to the image generator; the generated images, "
    "to the PAS verifier and, for dress and cropped-jacket checks, to the DEFT VLM (no tuning-set or pool "
    "image)",
}
# The same for the agent that reviews a round (``khai.harness.cv.plan.review``), whichever method it uses.
SENT_BY_REVIEW = (
    "the failure groups with their sizes, and what it reads of the scores of single searches, to the "
    "language model of KHAI's agents"
)
# ... and for a step of the site's own skills, of which KHAI only knows whom it may ask
SENT_BY_AGENT = "what it reads of its inputs, to the language model of KHAI's agents"
SENT_BY_PROGRAM = "what its program sends (KHAI does not know it), to {}"
TEST_NOT_GIVEN = "not scored (no benchmark was given)"
TEST_PENDING = "not scored yet: the benchmark scores the final checkpoint once, after it is chosen"
TEST_SCORING = "being scored: the final checkpoint is chosen, and the benchmark scores it once"
TEST_NOT_RECORDED = "not scored (no benchmark score was recorded)"
# The name ``header.test_set`` had for this before the benchmark was scored (readers that import it keep
# working): the same words, so a record without a benchmark score still says "not scored".
TEST_NOT_SCORED = TEST_NOT_RECORDED
# ``test.status`` of a plan's benchmark scoring (``build``'s ``test``)
SCORED, FAILED, UNSCORED, SCORING = "scored", "failed", "not_scored", "scoring"
START = "start"  # the delivered checkpoint is the one the attempt started from
KEEP_BEST_RULE = "keep a round only when it beats the best tuning-set score so far"
KEEP_TRAINED_RULE = "keep the trained checkpoint as it is (the workflow judges no candidate)"
NOTHING_TRAINED_RULE = "the workflow trains nothing: the end score is the start checkpoint's"
SMALL_COPY_RULE = "take the first small copy that meets every target, the most accurate precision first"
MINED = {"aimed_at": "all failed samples", "how": "searched the data pool"}
TRAINED = {"aimed_at": "the whole training set", "how": "trained on the user's training set"}
# What a round aimed at that ended the loop before it did anything about its failures, by its reason
ENDED_EARLY = {
    "no_failures": {"aimed_at": "nothing: no failure is left", "how": "ended the rounds"},
    "needs_review": {
        "aimed_at": "nothing: a person has to look at the failures first",
        "how": "ended the rounds",
    },
}
GENERATED = "generated synthetic images"
MADE_BY_SITE = "made training rows with a step of the site"
# Where a round sent a failure group (a root cause's attempt): mining searches from the failed samples of
# every group the round did not generate for.
MINE_ROUTE = "search the data pool (its failed samples)"
GENERATE_ROUTE = "generate synthetic images"
OWN_ROUTE = "make training rows with a step of the site"
OTHER_GROUPS = "nothing: the round generated images for other groups"
ONE_RUN = "one training run per round"
ENGINES_NOT_SCORED = "the TensorRT engines were not scored, only the small copy that they were built from"
# How each stop case is decided (``stop_case``) and what it says. The gears have more: ``Gear.stops``.
STOP_RULES = {
    "max_rounds": "stop when every round of the plan has run",
    "target_met": "stop when a candidate meets every target",
    "accuracy_met": "stop when the model is accurate enough; another target is missed or was not measured",
    "teachers_tried": "stop when every allowed teacher was tried without meeting the targets",
    "budget": "stop when the GPU-hours are used",
    "wall_time": "stop when the plan's maximum runtime is used",
    "user_stop": "stop when the user asks",
    "supervisor": "stop when the plan supervisor ends the plan with the best model so far",
    "worker_failed": "stop when the worker fails its check before a gear runs",
    "not_repaired": "stop when something fails that neither KHAI nor the plan supervisor can repair",
    "step_failed": "stop when a step fails in a workflow that judges no candidate (it does not resume)",
    "completed": "stop when the workflow's steps have run (it judges no candidate)",
    "running": "the plan is still running",
}
# How a Data Gear can end after which another gear may still make its model better
GOES_ON_AFTER = ("max_rounds", "no_gain", "no_data_left")

STEP_STOPS = "stop when a step of the workflow says so"  # with a reason that is not in the list above

VOCABULARY = {
    "data_roles": {
        TUNING: "scored every round to choose what to try and which round is best; never trained on",
        POOL: "where KHAI searches for new training images",
        TEST: "scores the final result once, at the end; never trained on, never used to choose",
        TRAINING: "the user's own training set: trained on as it is, never used to choose",
        CALIBRATION: "shows which values are usual inside the model, for its int8 copy; never trained on, "
        "never used to choose",
    },
    "gears": "the parts of the plan's work, in the order in which they ran: data (the DEFT loop, or the one "
    "workflow that the user asked for), hpo (the search for better training settings) and model (small "
    "copies of the best model); data-2 is the second gear of its kind. Each has why it ended (stop), how "
    "many rounds, trials or copies it ran, and the tuning-set score of the best model when it ended (none "
    "for a gear model without a copy that meets every target)",
    "trial": "one round of the gear hpo: the start model was trained once more, on the same rows, with other "
    "training settings. Its settings name only what differs from the plan's own settings: none for the trial "
    "that uses exactly those",
    "copy": "one round of the gear model: a copy of the best model at a lower precision, which is smaller "
    "and faster and loses some accuracy. Its score is the one of the copy as a PyTorch model. What was "
    "measured (latency_ms, memory_mb and so on) is of the TensorRT engines that were built from it, all "
    "together, on the GPU measured_on. The engines themselves were not scored: their answers can differ a "
    "little from those of the copy. misses names the targets that the copy misses; none: it was taken",
    "test_change": "the winner's test-set score minus the baseline's (the start checkpoint's), scored once "
    "on the held-out benchmark after the final checkpoint was chosen; independent of tuning: it chose "
    "nothing. original is the score of the model that a delivered small copy was made from",
    "times_used": "how many plans have scored a model on this test set: this plan, unless it took the score "
    "over (taken_from), and the plans that it builds on. Whoever knows an earlier score can be guided by it, "
    "so a test set that is used many times is a weaker proof",
    "taken_over": "what the plan did not have to do again: finished steps of the plans that it builds on, "
    "with the GPU-hours that they took there, which this plan's own GPU-hours do not count. The plan builds "
    "on the one whose place it took (parent_plan_id), or on the ended one that it goes on from (continues), "
    "and on those before them. A round whose work was all done before names the plans that did it "
    "(taken_from)",
    "group_map": "mean average precision over measured query IDs supplied for the group",
    "gain_over_failed": "the group's mAP change minus the change over measured mining seed queries",
    "change": "the delivered round's mean AP change over the searches scored both before and after that "
    "round, with the half-width of its 95% range (a paired bootstrap)",
    "absolute_change": "the later tuning-set score minus the earlier one, in the metric's units: for the "
    "plan, end minus start (the delivered model against the start checkpoint, the baseline); for a round, "
    "after minus before. None when a score is missing or the plan trains no candidate",
    "relative_change": "the absolute change divided by the earlier score (0.1 is 10%); also None when that "
    "score is 0",
    "outcome": "what a plan that runs one workflow (not the DEFT loop) found: what its evaluation scored, "
    "its gap analysis summarized and what it mined, copied or counted from their results",
    "choice": "how a DEFT round split its failures between mining and generating, made by the loop code "
    "from the gap analysis's advice per failure group: the round generates synthetic images for the groups "
    "advised to generate that the generator can make, when a generator is set (/model sdg), and searches the "
    "data pool for the failed samples of every other group, so it may do both (``actions``). Its share is "
    "the generated groups' part of the open failures. The groups that the plan gives to a step of the "
    "site's own skills are not part of this split: they always go there",
    "review": "what an agent (the skill data-gear/review) said before a round mined, after a look at its "
    "failures: the most pool rows that the round may take (max_samples; none: no limit), and why, in its own "
    "words (note). The plan that the user approved says that an agent may do this. None for a round without "
    "such an agent",
    "extra_steps": "the steps of the site's own skills that the plan ran because the user asked for them: "
    "what each is for (purpose), its settings, and what it gave each time that it ran (gave), with the "
    "round, or None for a step outside the rounds. Of rows it says only how many (rows)",
    "added": "the samples (rows) a round added to training: the pool rows it mined plus the synthetic rows "
    "it generated (pas-sdg writes three captioned rows for each image it accepts). The rows that a step of "
    "the site's own skills made for its failure groups count as generated ones",
    "training_set": "the samples (rows) a round's training read, as its train Job counts them: every pool "
    "row mined and every synthetic row generated so far; training_synthetic is how many of them are "
    "synthetic",
    "verifier_pass_rate": "for a round that generated: the share of its generated images the synthetic-data "
    "verifier (a VLM) confirmed, of the images it judged (verifier_judged); an image dropped before the "
    "verifier (by the generator, the person detector's framing check or a verifier error) is not judged. "
    "None for a round that did not generate, a method without a verifier, or when it judged no image",
    "generation_seconds": "for a round that generated: how long its synthetic data generation step took, "
    "from its start to its result (wall time); None for a round that did not generate",
    "scores": "every metric the tuning-set evaluation reported after the round's training (scores_before: "
    "the checkpoint the round started from). For PAS retrieval, retrieval_map is the mean average precision "
    "(mAP), recall_at_1 the rank-1 and recall_at_5 the rank-5 accuracy: the share of searches with a "
    "relevant image among their first 1 or 5 results",
    "gap_analysis": {
        "failed": "tuning-set samples with at least one failure (the analyzer's count); None when the "
        "analyzer counted them by a hardness threshold, which is not the population of its failure groups",
        "affected": "distinct samples the kind's failure groups list; a lower bound (at_least) when a group "
        "lists fewer samples than it affects",
        "group": "the failure group's slice of the data; None for the failure kind as a whole",
    },
    "verdicts": {
        "improved": f"the cause's gain over failed searches is {IMPROVED_BAR} or more mAP on the tuning set",
        "hurt": f"the cause's gain over failed searches is {HURT_BAR} or less",
        "unclear": "anything else: too small to call from one training run",
    },
    "statuses": {
        "open": "found; tried at most once without a clear result",
        "improved": "the last attempt improved it",
        "paused": f"{PAUSE_AFTER} measured attempts without a clear improvement; reopens when new data for "
        "it arrives. An attempt is only measured for an image search",
    },
    "bars": "placeholders until Applied Science sets them",
    "gpu_hours": "GPU-hours as the plan's budget counts them: the hours its GPU Jobs ran times the GPUs the "
    "plan's containers get (a plan approved before the budget counted GPUs: the hours alone); a round "
    "recorded before its Jobs' run time was kept has none",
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


def build(plan: Mapping[str, Any], state: str, gears: "Gears") -> dict[str, Any]:
    """The run record of ``plan``: a mapping the loop service assembles from its store, with
    ``plan_id``, ``status``, ``resumable`` (whether ``resume_plan`` takes it), ``reason`` (the plan
    supervisor's words), ``problem`` (what went wrong, for a plan that failed), ``generated_at``, ``data``
    (the request's datasets by role), ``kpi`` (``metric``, ``target``, ``direction``, judged ``value``,
    ``met``; ``target`` and ``met`` None when the plan was given no target: it reports what it measured),
    ``other_targets`` (the plan's targets besides the KPI, judged in the same way; none when not given),
    ``budget`` (``gpu_hours``, ``gpu_hours_used``, ``max_teachers``, ``teachers_used`` and, when the plan
    records them, the GPUs its GPU-hours count, ``gpu_count`` and ``gpu_count_basis``, and its maximum
    runtime, ``wall_clock_s``),
    ``attempts`` (each ``number``, ``teacher``, the Data Gear ``methods`` and ``rounds``; of a plan that runs
    workflow files also the name of its ``gear``, why it has ended, ``stop``, None while it runs, its
    ``gpu_hours`` and the ``score`` of the best model that it had), ``agreed`` (the settings that the user
    has agreed to while the plan ran, by step card), ``extra_steps`` (the steps of the site's own skills: each
    ``uses``, ``purpose``, ``settings``, ``type``, the ``servers`` that it calls and its ``results``: the
    ``gear``, the ``round`` or None, and what it ``gave``), the plan whose place it took
    (``parent_plan_id``) or that it goes on from (``continues``), what it did not have to do again
    (``taken_over``: for each earlier plan its ``plan_id``, how many ``steps`` and their ``gpu_hours``),
    ``replaced_by`` (the plan that took its place), ``can_continue`` (a new plan can go on from it; False when
    not given), ``suggestions`` (what gears that it does not have could do for its model, in words; none when
    not given), ``stop`` (the stop case, such as a name in
    ``STOP_RULES``, when the one who ran the plan knows it; else ``stop_case`` finds it from the status and
    the budget), ``delivered`` (the model card, or None while
    the plan runs), ``unjudged`` (the workflow judges no candidate: it
    keeps what it trained, ``Workflow.profile``), ``trains`` (the workflow has a training step; True
    when not given), ``planning_model`` (its ``calls`` and tokens tagged
    with the plan, or None when the telemetry cannot total them), ``progress`` (the running stage's,
    or None), ``wall_seconds`` (since the plan started, or None) and ``outcome``: for a plan that runs
    one workflow rather than the DEFT loop, its ``workflow`` (``id``, ``title`` and ``steps``), the
    ``metrics`` its delivered stage measured and the ``gap_report`` it delivered (the analyzer's
    result, or None); None or absent for the DEFT loop. ``test`` is the benchmark scoring (absent or None:
    none recorded): its ``status`` (``scored``, with the ``metric``, the ``winner``'s and the
    ``baseline``'s score, how many samples it averages, ``of``, the scored ``checkpoint`` and its
    ``gpu_hours``, how many plans have used the test set, ``times_used``, and those that have scored the same
    model before, ``taken_from``; ``failed`` or ``not_scored`` with a ``reason``; ``scoring`` while it runs).
    """
    rounds = [
        {
            **record,
            "attempt": attempt["number"],
            "gear": _kind(attempt),
            "key": _round_key(attempt, record, plan["attempts"]),
        }
        for attempt in plan["attempts"]
        for record in attempt["rounds"]
        if "effect" in record
    ]
    causes = _causes(rounds)
    base, unexplained = _failure_base(rounds)
    kpi, budget = plan["kpi"], plan["budget"]
    case = plan.get("stop") or stop_case(plan["status"], bool(kpi["met"]), budget)
    if case == "worker_failed" and not plan["resumable"]:  # a failed workflow step: nothing to resume
        case = "step_failed"
    unjudged = bool(plan.get("unjudged"))
    trains = bool(plan.get("trains", True))
    trained = bool(rounds) and trains  # a round trained a checkpoint (a mining-only round trains none)
    delivered_round = _delivered_round(rounds, plan.get("delivered"), unjudged, trained)
    start = _metric(rounds[0]["effect"]["metric_before"], kpi["metric"]) if rounds else None
    end = kpi.get("value")
    if start is None and delivered_round == START:  # the end score is the start checkpoint's own
        start = end
    compares = not unjudged or any(map(_is_trial, rounds))
    rule = KEEP_BEST_RULE if compares else KEEP_TRAINED_RULE if trained else NOTHING_TRAINED_RULE
    made_from = _made_from(rounds, delivered_round)
    if made_from is not None:
        rule = SMALL_COPY_RULE if rule == NOTHING_TRAINED_RULE else f"{rule}; then {SMALL_COPY_RULE}"
    route = TRAINED if unjudged and trains else MINED
    caveats = [] if made_from is None else [ENGINES_NOT_SCORED]
    if trained:
        caveats.append(f"{ONE_RUN}, so the run-to-run spread is not measured")
    test = plan.get("test") if "benchmark" in plan["data"] else None
    test_set = _test_set(test, "benchmark" in plan["data"], case)
    scored = (test or {}).get("status") == SCORED
    # A plan that trains nothing has no candidate to compare with its start checkpoint.
    compared = changes(start, end) if rule != NOTHING_TRAINED_RULE else changes(None, None)
    outcome = plan.get("outcome")
    record = {
        "header": {
            "schema_version": SCHEMA_VERSION,
            "run_id": plan["plan_id"],
            "record_state": state,
            "generated_at": plan["generated_at"],
            "status": plan["status"],
            "parent_plan_id": plan.get("parent_plan_id"),
            "continues": plan.get("continues"),
            "replaced_by": plan.get("replaced_by"),
            "stop": {
                "case": case,
                "rule": _rule(case, gears),
                "observed": _observed(case, budget, rounds, gears),
                "problem": plan.get("problem"),
                "planner_note": plan.get("reason"),
            },
            "target_met": kpi["met"],
            "other_targets": [dict(one) for one in plan.get("other_targets") or ()],
            "headline": {
                "metric": kpi["metric"],
                "data_role": TUNING,
                "start": start,
                "end": end,
                **compared,
                "change": _change(rounds, delivered_round),
                "end_is": delivered_round,
                "target": kpi["target"],
                "direction": kpi["direction"],
                "gap": _gap(kpi, end),
            },
            "test_set": test_set,
            "main_caveat": "; ".join([*caveats, *([] if scored else [test_set])]) or "none recorded",
        },
        "vocabulary": VOCABULARY,
        "constraints": {
            "datasets": {role: dict(ROLES[role]) for role in plan["data"]},
            "data_sent_off_site": _sent_off_site(plan["attempts"], plan.get("extra_steps") or ()),
            "budget": {
                "unit": "GPU-hours",
                "limit": budget["gpu_hours"],
                "spent": budget["gpu_hours_used"],
                "left": budget["gpu_hours"] - budget["gpu_hours_used"],
                # the GPUs the GPU-hours count and the maximum runtime, when the plan records them
                **{
                    key: budget[key]
                    for key in ("gpu_count", "gpu_count_basis", "wall_clock_s")
                    if key in budget
                },
            },
        },
        "final": _final(
            plan.get("delivered"),
            {"delivered": delivered_round, "selection_rule": rule, "made_from": made_from},
            {"metric": kpi["metric"], "start": start, "end": end},
            _test(test),
        ),
        "outcome": (
            _outcome(outcome, kpi, delivered_round, plan.get("delivered"), rounds) if outcome else None
        ),
        "gears": _gears(plan["attempts"], unjudged),
        "taken_over": [dict(one) for one in plan.get("taken_over") or ()],
        "agreed_settings": {card: dict(settings) for card, settings in (plan.get("agreed") or {}).items()},
        "extra_steps": [_extra_step(one, plan["attempts"]) for one in plan.get("extra_steps") or ()],
        "failure_base": base,
        "root_causes": causes,
        "root_cause_standing": plan.get("root_cause_standing"),
        "unexplained_share": unexplained,
        "iterations": {
            r["key"]: {
                **_iteration(r, kpi["metric"]),
                **(gears.of(r["gear"]).aim(r) or _aim(r, route)),
                "copy": _copy(r, rounds),
            }
            for r in rounds
        },
        "next_actions": _next_actions(
            case,
            causes,
            rounds,
            _ends(plan["attempts"], case),
            gears,
            loop=outcome is None,
            suggestions=plan.get("suggestions") or (),
        ),
        "do_not_retry": [
            {
                "cause": key,
                "route": "; ".join(dict.fromkeys(attempt["route"] for attempt in cause["attempts"])),
                "reason": "paused",
            }
            for key, cause in causes.items()
            if cause["status"] == "paused"
        ],
        "not_checked": [
            *([] if scored else ["the test set: " + test_set]),
            *([] if made_from is None else [f"the accuracy of the engines: {ENGINES_NOT_SCORED}"]),
            "near copies and the same person or object across the tuning set and the data pool: not measured",
            *([f"the run-to-run spread: {ONE_RUN}"] if trained else []),
            "whether the gain holds on live traffic",
            "what the planning model receives: not audited",
        ],
        "progress": plan.get("progress"),
        "cost": {
            "gpu_hours": budget["gpu_hours_used"],
            "wall_hours": plan["wall_seconds"] / 3600 if plan.get("wall_seconds") is not None else None,
            "gpu_hours_by_round": {r["key"]: _hours(r) for r in rounds},
            "images_added": sum(_added(r["action"]) or 0 for r in rounds),
            "planning_model": (
                {**plan["planning_model"], "counted": PLANNING_MODEL_COUNTED}
                if plan.get("planning_model") is not None
                else None
            ),
            "planning_model_outside_rounds": _outside_rounds(plan, rounds),
            "step_model": _step_model(rounds),
        },
        "resume": {
            "possible": plan["resumable"],
            "how": f"ask KHAI to resume {plan['plan_id']}" if plan["resumable"] else None,
            "new_plan": (
                f"ask KHAI for a new plan that goes on from {plan['plan_id']}"
                if plan.get("can_continue")
                else None
            ),
        },
        "provenance": {
            "teachers": list(dict.fromkeys(attempt["teacher"] for attempt in plan["attempts"])),
            "checkpoint_source": (plan.get("delivered") or {}).get("source"),
        },
    }
    check(record)
    return record


def stop_case(status: str, met: bool, budget: Mapping[str, Any]) -> str:
    """The stop case of a plan in ``status`` (``met``: every target met), by the order of
    ``STOP_RULES``: an ``exhausted`` plan ran out of GPU hours, else of its maximum runtime (``budget``
    has ``seconds_left`` 0), else of teachers."""
    if status == "candidate_found" and met:
        return "target_met"
    if status == "completed":
        return "completed"
    if status == "stopped":
        return "user_stop"
    if status == "failed":
        return "worker_failed"
    if status == "exhausted":
        if budget["gpu_hours_used"] >= budget["gpu_hours"]:
            return "budget"
        return "wall_time" if budget.get("seconds_left") == 0 else "teachers_tried"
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


def kpi_change(record: Mapping[str, Any]) -> dict[str, Any]:
    """The KPI's change as the model card shows it, from the record's headline: the tuning-set score of
    the start checkpoint (``baseline``) and of the delivered model (``candidate``: None when the plan
    trains nothing, so it has no candidate), their difference (``absolute_change``) and that over the
    baseline (``relative_change``)."""
    headline = record["header"]["headline"]
    checkpoints = (record.get("final") or {}).get("checkpoints") or {}
    trained = checkpoints.get("selection_rule") != NOTHING_TRAINED_RULE
    return {
        "metric": headline["metric"],
        "data_role": headline["data_role"],
        "baseline": headline["start"],
        "candidate": headline["end"] if trained else None,
        "absolute_change": headline["absolute_change"],
        "relative_change": headline["relative_change"],
    }


def rounds(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The DEFT rounds as the final report tabulates them, from the record's ``iterations``: before each
    attempt's first round a ``start`` row (``t<n>.start`` when the plan had several attempts) with the
    tuning-set ``scores`` of the checkpoint it started from; then for each round its router ``choice``
    (the steps that got failures: mine, generate or both; None without a router), the pool rows it
    ``mined``, the synthetic rows it ``generated``, the rows it ``added`` to training, the
    ``training_set`` its training read (every pool row mined and synthetic row generated so far) and how
    many of those are ``synthetic``, for a round
    that generated its ``verifier_pass_rate`` (of the ``verifier_judged`` images) and how long its
    generation took (``generation_minutes``), its tuning-set ``scores`` after training and whether it was
    ``kept`` (``failed``: why it failed instead; ``taken_from``: the earlier plans that had already done it;
    ``review``: what an agent said about its rows).
    The trials of a search are not among them (``trials``). Empty for a plan that ran no round."""
    table: list[dict[str, Any]] = []
    attempt = None
    for key, it in _of_gear(record, DATA_GEAR).items():
        prefix = key.rpartition(".")[0]
        if not table or prefix != attempt:
            attempt = prefix
            start = f"{prefix}.{START}" if prefix else START
            table.append({"round": start, "scores": it.get("scores_before") or {}})
        table.append(
            {
                "round": key,
                "choice": (it.get("choice") or {}).get("actions"),
                "mined": it.get("mined"),
                "generated": it.get("generated"),
                "added": it.get("added"),
                "training_set": it.get("training_set"),
                "synthetic": it.get("training_synthetic"),
                "verifier_pass_rate": it.get("verifier_pass_rate"),
                "verifier_judged": it.get("verifier_judged"),
                "generation_minutes": _minutes(it.get("generation_seconds")),
                "scores": it.get("scores") or {},
                "kept": it.get("kept"),
                **_only_if_any(it, "failed", "taken_from", "review"),
            }
        )
    return table


def costs(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the plan used, as the report prints it, for the agent that explains it to the user (the
    delivery's ``cost``): the whole ``plan`` (``gpu_hours``, ``wall_hours`` and the ``planning_model`` and
    ``step_model`` calls and tokens); the planning model's calls ``outside_rounds`` (``before`` the first
    round, ``between`` rounds, ``after`` the last); each round or trial (``by_round``: its ``gear`` and the
    same four); and each root cause that a step model worked on (``by_cause``: its ``group`` and
    ``step_model``). Calls and tokens are ``{calls, input_tokens, output_tokens}``, without the split by
    group; None where nobody counted them."""
    cost = record["cost"]
    return {
        "plan": {
            "gpu_hours": cost["gpu_hours"],
            "wall_hours": cost.get("wall_hours"),
            "planning_model": _counts_of(cost.get("planning_model")),
            "step_model": _counts_of(cost.get("step_model")),
        },
        "outside_rounds": cost.get("planning_model_outside_rounds"),
        "by_round": [
            {
                "round": key,
                "gear": it.get("gear"),
                "gpu_hours": it.get("gpu_hours"),
                "wall_hours": it.get("wall_hours"),
                "planning_model": _counts_of(it.get("planning_model")),
                "step_model": _counts_of(it.get("step_model")),
            }
            for key, it in record["iterations"].items()
        ],
        "by_cause": [
            {"cause": key, "group": cause["name"], "step_model": _counts_of(cause["step_model"])}
            for key, cause in record["root_causes"].items()
            if cause.get("step_model")
        ],
    }


def trials(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The trials of the searches for better training settings, from the record's ``iterations``: the
    ``settings`` that each one tried (empty for those of the plan), the rows that it trained on
    (``training_set``), its tuning-set ``scores`` and whether it was ``kept`` (``failed`` and ``taken_from``
    as in ``rounds``)."""
    return [
        {
            "trial": key,
            "settings": it["settings"],
            "training_set": it["training_set"],
            "scores": it["scores"],
            "kept": it["kept"],
            **_only_if_any(it, "failed", "taken_from"),
        }
        for key, it in _trials(record).items()
    ]


def copies(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The small copies of the best model, from the record's ``iterations``: the ``precision`` of each one,
    the round whose model it was ``made_from``, its tuning-set ``scores``, what was ``measured`` of its engine
    and on which GPU (``measured_on``), the targets that it ``misses`` (None: it was not judged) and whether
    it was taken (``kept``; ``failed`` and ``taken_from`` as in ``rounds``)."""
    return [
        {
            "copy": key,
            **it["copy"],
            "scores": it["scores"],
            "kept": it["kept"],
            **_only_if_any(it, "failed", "taken_from"),
        }
        for key, it in record["iterations"].items()
        if it.get("copy")
    ]


def _only_if_any(iteration: Mapping[str, Any], *names: str) -> dict[str, Any]:
    """The fields of an iteration that say something about it; most have none of them."""
    return {name: iteration[name] for name in names if iteration.get(name)}


def _trials(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The iterations that have tried training settings."""
    return {key: it for key, it in record["iterations"].items() if it.get("settings") is not None}


def _is_trial(made: Mapping[str, Any]) -> bool:
    """Whether a round has tried training settings."""
    return made["action"].get("settings") is not None


def _rule(case: str, gears: "Gears") -> str:
    """How a stop case is decided."""
    known = gears.stops.get(case)
    return known.rule if known else STOP_RULES.get(case, STEP_STOPS)


def _of_gear(record: Mapping[str, Any], kind: str) -> dict[str, Mapping[str, Any]]:
    """The iterations of one kind of gear. An older record only has those of the Data Gear."""
    return {key: it for key, it in record["iterations"].items() if it.get("gear", DATA_GEAR) == kind}


def render(record: Mapping[str, Any], gears: "Gears") -> str:
    """``report.md`` from the record: the first screen, then the detail, with a section for each gear."""
    header, final = record["header"], record["final"]
    headline, stop = header["headline"], header["stop"]
    lines = [
        f"# KHAI run {header['run_id']}: {_standing(header)}",
        "",
        f"_Record {header['record_state']}, {header['generated_at']}._",
        "",
        *_earlier_lines(record),
        f"- **Why it stopped:** {stop['case'].replace('_', ' ')} ({stop['rule']}; {stop['observed']})",
        *([f"- **What went wrong:** {nested(stop['problem'])}"] if stop.get("problem") else []),
        f"- **{headline['metric']} on the tuning set:** {fmt(headline['start'])} → {fmt(headline['end'])}"
        f"{change_text(_whole_change(record))}; target {_goal(headline)}"
        + (f", short by {fmt(headline['gap'])}" if headline["gap"] else ""),
        *(
            [f"- **Change from the baseline:** {change_pair(headline)}"]
            if headline.get("absolute_change") is not None
            else []
        ),
        *(
            f"- **{one['metric']}:** {_value_text(one, record)}; target {_goal(one)}"
            for one in header.get("other_targets") or ()
        ),
        f"- **Test set:** {header['test_set']}",
        f"- **Model to use:** {_model_text(final, stop['case'])}",
        *_settings_lines(record),
        *_agreed_lines(record),
        *_delivered_lines(final),
        f"- **{_cost_label(record)}:** {_cost_text(record)}",
        f"- **Main caveat:** {header['main_caveat']}",
    ]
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
        if progress.get("steps"):
            lines.append(f"- **Steps:** {_steps_line(progress['steps'])}")
    if stop["planner_note"]:
        lines.append(f"- **Plan supervisor's note:** {stop['planner_note']}")
    lines += _gear_lines(record, gears)
    lines += _outcome_lines(record)
    lines += _standing_lines(record)
    base, causes = _shown_base(record), record["root_causes"]
    if (base or causes) and not record.get("root_cause_standing"):  # with a ledger, its report has them
        lines += ["", "## What held it back", ""]
        if base:
            lines.append(_base_text(record, base))
        listed = dict(list(causes.items())[:TOP_CAUSES])
        heads, cells_of = _cause_columns(listed)
        lines += [
            "",
            f"| Cause | Group | {' | '.join(heads)} | Status |",
            "|---" * (3 + len(heads)) + "|",
        ]
        for key, cause in listed.items():
            lines.append(f"| {' | '.join([key, cause['name'], *cells_of(cause), cause['status']])} |")
        if len(causes) > TOP_CAUSES:
            lines.append(f"\n{len(causes) - TOP_CAUSES} more causes in report.json.")
    for gear in gears:
        lines += gear.section(record, _of_gear(record, gear.name))
    lines += _extra_step_lines(record)
    budget = record["constraints"]["budget"]
    lines += [
        "",
        "## Data",
        "",
        "| Dataset | Role | May train | May choose |",
        "|---|---|---|---|",
        *(
            f"| {name} | {d['role']} | {yes(d['may_train'])} | {yes(d['may_choose'])} |"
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
        f"{fmt(budget['spent'])} of {fmt(budget['limit'])} GPU-hours; "
        f"{fmt(record['cost']['wall_hours'])} hours since the plan started; "
        f"{fmt(record['cost']['images_added'])} samples (rows) added to training; "
        f"{_tokens(record['cost']['planning_model'])}"
        f"{_step_tokens(record['cost'].get('step_model'))}.",
        *_kpi_cost_lines(record),
        "",
        "## Next steps",
        "",
        *([f"{n}. {a['what']} ({a['who']})" for n, a in enumerate(actions, 1)] or ["Nothing for KHAI."]),
        "",
        "## Not checked",
        "",
        *(f"- {item}" for item in record["not_checked"]),
        "",
        "## Resume",
        "",
        _resume_text(record),
        "",
    ]
    return "\n".join(lines)


def _sent_off_site(
    attempts: Sequence[Mapping[str, Any]], extra_steps: Sequence[Mapping[str, Any]]
) -> list[dict[str, str]]:
    """What the attempts' CV methods send off the worker (``SENT_BY_METHOD``), and what an agent of a round
    gets to see (``SENT_BY_REVIEW``). Of the steps of the site's own skills KHAI only knows whom they ask."""
    sent = {
        (module, method["name"]): SENT_BY_METHOD[(module, method["name"])]
        for attempt in attempts
        for module, method in (attempt.get("methods") or {}).items()
        if (module, method.get("name")) in SENT_BY_METHOD
    }
    found = [{"method": f"{module}.{name}", "sends": what} for (module, name), what in sorted(sent.items())]
    if any(record.get("review") for attempt in attempts for record in attempt["rounds"]):
        found.append({"method": REVIEW_SKILL, "sends": SENT_BY_REVIEW})
    for one in extra_steps:
        if one["type"] == StepType.AGENT.value:
            found.append({"method": one["uses"], "sends": SENT_BY_AGENT})
        if one.get("servers"):
            sends = SENT_BY_PROGRAM.format(" and ".join(one["servers"]))
            found.append({"method": one["uses"], "sends": sends})
    return found


def _extra_step(step: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A step of the site's own skills, with the round of each result by the name that it has in the
    record."""
    of_gear = {attempt.get("gear"): attempt for attempt in attempts}

    def named(result: Mapping[str, Any]) -> dict[str, Any]:
        round = result["round"]
        key = round and _round_key(of_gear[result["gear"]], {"iteration": round}, attempts)
        return {**result, "round": key}

    shown = {name: step[name] for name in ("uses", "purpose", "settings")}
    return {**shown, "results": [named(one) for one in step["results"]]}


def _round_key(attempt: Mapping[str, Any], record: Mapping[str, Any], attempts: Sequence[Any]) -> str:
    """The name of a round: ``r2``, or with its gear when the plan had several (``hpo.r2``; ``t2.r2`` for the
    second teacher of a plan that ran no workflow files)."""
    key = f"r{record['iteration']}"
    return key if len(attempts) == 1 else f"{attempt.get('gear') or 't' + str(attempt['number'])}.{key}"


def _kind(attempt: Mapping[str, Any]) -> str:
    return kind_of(attempt.get("gear") or DATA_GEAR)


def _gears(attempts: Sequence[Mapping[str, Any]], unjudged: bool) -> list[dict[str, Any]]:
    """What each gear of a plan did; empty for a plan that ran no workflow files. Its ``rounds`` are those
    that have run to their end. ``unjudged``: the rounds of its Data Gear judge no model, so they do not say
    whether they have."""

    def ran(attempt: Mapping[str, Any]) -> int:
        if unjudged and _kind(attempt) == DATA_GEAR:
            return len(attempt["rounds"])
        effects = [one["effect"] for one in attempt["rounds"]]
        return sum(one["kept"] is not None or one["failed"] is not None for one in effects)

    return [
        {
            "gear": attempt["gear"],
            "model": attempt["teacher"],
            "stop": attempt["stop"],
            "rounds": ran(attempt),
            "score": attempt["score"],
            "gpu_hours": attempt["gpu_hours"],
        }
        for attempt in attempts
        if "gear" in attempt
    ]


def _ends(attempts: Sequence[Mapping[str, Any]], case: str) -> dict[str, str]:
    """Why the newest gear of each kind has ended, the last gear of the plan first. ``case``: why the plan has
    stopped, which counts where a gear has no reason of its own. Work that is done once has had its only round
    when it is completed."""
    ends: dict[str, str] = {}
    for attempt in reversed(attempts):
        stop = attempt.get("stop") or case
        ends.setdefault(_kind(attempt), "max_rounds" if stop == "completed" else stop)
    return ends or {DATA_GEAR: case}


def _metric(metrics: Mapping[str, Any], name: str) -> float | None:
    value = metrics.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _scores(metrics: Mapping[str, Any]) -> dict[str, float]:
    """The evaluation's metrics that are numbers, by name."""
    return {
        name: value
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _causes(rounds: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The failure groups of every round as root causes, ``RC-01``… in order of first appearance (a
    group keeps its id across rounds), each with its attempts, verdicts and status. A round that did nothing
    about its failures is no attempt."""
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
            action = record["action"]
            if _added(action) is None and action.get("trained_rows") is None:
                continue
            group_map = failure["group_map"]
            gain = _gain(group_map, record["root_causes"].get("failed_map"))
            causes[keys[identity]]["attempts"].append(
                {
                    "round": record["key"],
                    "route": _route(action, failure["group"]),
                    "group_map": [group_map["before"], group_map["after"]],
                    "of": group_map["of"],
                    "gain_over_failed": gain,
                    "verdict": _verdict(gain),
                }
            )
    for cause in causes.values():
        cause["status"] = _status(cause["attempts"])
        cause["step_model"] = None
    named = {cause["name"]: cause for cause in causes.values()}
    for record in rounds:
        used_by = ((record.get("cost") or {}).get("step_model") or {}).get("by_group") or {}
        for group, used in used_by.items():
            if group in named:
                named[group]["step_model"] = added_usage([named[group]["step_model"] or {}, used])
    for cause in causes.values():
        if cause["step_model"] is not None:
            cause["step_model"].pop("by_group")
    return causes


def _step_model(rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """What the steps of every round used of the models that they call themselves; None when no round says."""
    said = [used for one in rounds if (used := (one.get("cost") or {}).get("step_model"))]
    return added_usage(said) if said else None


def _outside_rounds(plan: Mapping[str, Any], rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The planning model's calls outside the rounds: ``before`` the first round, ``between`` rounds (the
    plan's count less the others, so that the rows add up to it) and ``after`` the last one (None while a
    round goes on). None when nobody counts the calls."""
    total, outside = plan.get("planning_model"), plan.get("planning_model_outside_rounds")
    if total is None or outside is None:
        return None
    after = outside.get("after")
    inside = [used for one in rounds if (used := (one.get("cost") or {}).get("planning_model"))]
    counted = [outside["before"], after or {}, *inside]
    between = {
        name: max(0, int(total.get(name) or 0) - sum(int(one.get(name) or 0) for one in counted))
        for name in USAGE_FIELDS
    }
    return {
        "before": dict(outside["before"]),
        "between": between,
        "after": None if after is None else dict(after),
    }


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
    return "paused" if sum(a["gain_over_failed"] is not None for a in attempts) >= PAUSE_AFTER else "open"


def _is_measured(attempt: Mapping[str, Any]) -> bool:
    """Whether the evaluations before or after the round have scores of the group's own samples."""
    return any(score is not None for score in attempt["group_map"])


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


def _standing(header: Mapping[str, Any]) -> str:
    """How the plan stands with its targets, for the title of the report."""
    met = [header["target_met"], *(one["met"] for one in header.get("other_targets") or ())]
    if False not in met:
        return "reached the target" if True in met else "no target given"
    if header["target_met"] is not False:
        return "not every target is reached"
    return "not measured against the target" if header["headline"]["end"] is None else "short of the target"


def _iteration(record: Mapping[str, Any], metric: str) -> dict[str, Any]:
    effect, action = record["effect"], record["action"]
    before, after = _metric(effect["metric_before"], metric), _metric(effect["metric_after"], metric)
    # a round that generated: its router sent failures to generation, or (without a router) its generate
    # step made rows
    generating = GENERATE in (action.get("choice") or ()) or bool(action.get("generated"))
    return {
        "asked": action.get("max_samples"),
        "mined": action.get("selected"),
        "generated": _generated(action),
        "added": _added(action),
        "training_rows": action.get("training_rows"),
        "training_set": action.get("trained_rows"),
        "training_synthetic": action.get("trained_synthetic"),
        "verifier_pass_rate": action.get("verifier_pass_rate") if generating else None,
        "verifier_judged": action.get("verifier_judged") if generating else None,
        "generation_seconds": action.get("generation_seconds") if generating else None,
        "epochs": action.get("epochs"),
        "gear": record["gear"],
        "settings": action.get("settings"),
        "scores_before": _scores(effect["metric_before"]),
        "scores": _scores(effect["metric_after"]),
        "tuning": [before, after],
        **changes(before, after),
        "change": effect.get("map_change"),
        "gpu_hours": _hours(record),
        "wall_hours": (record.get("cost") or {}).get("wall_hours"),
        "planning_model": (record.get("cost") or {}).get("planning_model"),
        "step_model": (record.get("cost") or {}).get("step_model"),
        "kept": effect.get("kept"),
        "failed": effect.get("failed"),
        "taken_from": list(record.get("taken_from") or ()),
        "review": record.get("review"),
    }


def _added(action: Mapping[str, Any]) -> int | None:
    """The samples (rows) a round added: the pool rows it mined and the synthetic rows it generated (an
    image can have several captioned rows); None when it recorded neither."""
    return _sum(action.get("selected"), _generated(action))


def _generated(action: Mapping[str, Any]) -> int | None:
    """The synthetic rows of a round: those of its generate step, and those of a step of the site."""
    return _sum(action.get("generated"), action.get("own_rows"))


def _sum(*counts: int | None) -> int | None:
    """The sum of the counts that were recorded; None without any."""
    recorded = [count for count in counts if count is not None]
    return sum(recorded) if recorded else None


def _aim(record: Mapping[str, Any], route: Mapping[str, str]) -> dict[str, Any]:
    """What a round aimed at and how: the failure groups that a step of the site made rows for and those it
    generated images for, when its router sent them some, and the failed samples of the others when it also
    mined; the user's training set when it trained without rows of its own; nothing when it ended the loop
    first (``ENDED_EARLY``); else ``route`` (mining every failed sample, or training on the user's training
    set); with the router's ``choice`` (actions, share, reason) when it made one."""
    action = record["action"]
    actions = action.get("choice")
    made: list[tuple[str, str]] = []  # what it made rows for, and how
    if own := action.get("own_groups"):
        made.append((", ".join(own), MADE_BY_SITE))
    if actions and GENERATE in actions:
        made.append((", ".join(action.get("choice_causes") or []), GENERATED))
    if made:
        # without a choice its router had only mining for the others, if there were any
        if MINE in actions if actions is not None else action.get("selected"):
            made.append(("the other failed samples", MINED["how"]))
        aim: dict[str, Any] = dict(zip(("aimed_at", "how"), map("; ".join, zip(*made)), strict=True))
    else:
        if _added(action) is None:  # it has no rows of its own
            ended_by = (record["effect"].get("check") or {}).get("cause")
            trained = action.get("trained_rows") is not None
            route = TRAINED if trained else ENDED_EARLY.get(ended_by, route)
        aim = dict(route)
    if actions is not None:
        aim["choice"] = {
            "actions": actions,
            "share": action.get("choice_share"),
            "reason": action.get("choice_reason"),
        }
    return aim


def _route(action: Mapping[str, Any], group: str) -> str:
    """Where a round sent a failure group: to the step of the site that it is for, to synthetic images when
    its router generated for it, else to the data pool when the round mined (or had no router), else to
    nothing (it generated only, for other groups)."""
    actions = action.get("choice")
    if group in (action.get("own_groups") or ()):
        return OWN_ROUTE
    if actions is None:
        return MINE_ROUTE
    if GENERATE in actions and group in (action.get("choice_causes") or []):
        return GENERATE_ROUTE
    return MINE_ROUTE if MINE in actions else OTHER_GROUPS


def _hours(record: Mapping[str, Any]) -> float | None:
    """The round's GPU-hours as the plan's budget counts them: the hours its GPU Jobs ran
    (``cost.execution_seconds``) times the GPUs the budget counts (``cost.gpus``; 1 for a round of a
    plan whose budget counts none). None for a round recorded before its Jobs' run time was kept: its
    ``gpu_seconds`` alone are the GPUs each Job used, not those the budget counts. A round of the workflow
    engine says its ``gpu_hours`` itself."""
    cost = record.get("cost") or {}
    if "gpu_hours" in cost:
        return cost["gpu_hours"]
    seconds = cost.get("execution_seconds")
    return seconds * (cost.get("gpus") or 1) / 3600 if seconds is not None else None


def _delivered_round(
    rounds: Sequence[Mapping[str, Any]], card: Mapping[str, Any] | None, unjudged: bool, trained: bool = True
) -> str | None:
    """The round whose checkpoint is delivered: the last kept round of the delivered attempt (its last
    round when the workflow judges no candidate: ``unjudged``, it keeps what it trained; a search always
    compares its trials), else its starting checkpoint (``START``, also for a workflow that judges none and
    trained nothing: ``trained`` false, e.g. mining on its own); None while the plan runs."""
    if card is None or card.get("from") is None:
        return None
    made = [r for r in rounds if r["attempt"] == card["from"]["attempt"]]
    if unjudged and not trained and not any(r.get("copy") for r in made):
        return START
    kept = [r["key"] for r in made if r["effect"].get("kept") or (unjudged and r["gear"] == DATA_GEAR)]
    return kept[-1] if kept else START


def _made_from(rounds: Sequence[Mapping[str, Any]], key: str | None) -> str | None:
    """The round that trained the model of which the round ``key`` has made a small copy (``START``: none
    did, it is the start checkpoint). None when the round has made no copy."""
    copy = next((r.get("copy") for r in rounds if r["key"] == key), None)
    if not copy:
        return None
    # the first one: a later round can have the same model, such as a trial with the settings of the plan
    trained = (r for r in rounds if not r.get("copy"))
    return next((r["key"] for r in trained if r["effect"].get("checkpoint") == copy["made_from"]), START)


def _copy(record: Mapping[str, Any], rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The small copy that a round has made, with the round of its model in place of a checksum."""
    copy = record.get("copy")
    return {**copy, "made_from": _made_from(rounds, record["key"])} if copy else None


def _change(rounds: Sequence[Mapping[str, Any]], delivered: str | None) -> dict[str, Any] | None:
    """The delivered round's KPI change with its 95% range (from that round's start)."""
    for record in rounds:
        if record["key"] == delivered:
            return record["effect"].get("map_change")
    return None


def changes(before: float | None, after: float | None) -> dict[str, float | None]:
    """``absolute_change`` (``after`` minus ``before``) and ``relative_change`` (that over ``before``'s
    size; None for a ``before`` of 0), both None without both scores."""
    if before is None or after is None:
        return {"absolute_change": None, "relative_change": None}
    absolute = after - before
    return {"absolute_change": absolute, "relative_change": absolute / abs(before) if before else None}


def _outcome(
    given: Mapping[str, Any],
    kpi: Mapping[str, Any],
    checkpoint: str | None,
    card: Mapping[str, Any] | None,
    rounds: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """What a plan that runs one workflow found (``build``'s ``outcome``): the workflow it ran, what its
    evaluation scored, its gap analysis summarized, what it mined and the images it made; each part None
    when the plan has not delivered it (or its workflow has no such step)."""
    workflow, files = given["workflow"], (card or {}).get("files") or {}
    return {
        "workflow": {"id": workflow["id"], "title": workflow["title"], "steps": list(workflow["steps"])},
        "evaluation": _evaluation(given.get("metrics") or {}, kpi, checkpoint),
        "gap_analysis": _gap_analysis(
            given.get("gap_report"), files.get("gap_report"), card, checkpoint, rounds
        ),
        "mining": _mining((card or {}).get("mined"), [r for r in rounds if r["gear"] == DATA_GEAR]),
        "generation": dict(card["generated"]) if (card or {}).get("generated") else None,
    }


def _evaluation(
    metrics: Mapping[str, Any], kpi: Mapping[str, Any], checkpoint: str | None
) -> dict[str, Any] | None:
    """What the plan's evaluation scored on the tuning set: which checkpoint (``START``, the round whose
    checkpoint it scored, or None while the plan runs), the KPI against its target and every metric the
    evaluation reported; None when it measured nothing."""
    measured = _scores(metrics)
    if kpi.get("value") is None and not measured:
        return None
    return {
        "data_role": TUNING,
        "checkpoint": checkpoint,
        "kpi": {key: kpi.get(key) for key in ("metric", "value", "target", "direction", "met")},
        "metrics": dict(sorted(measured.items())),
    }


def _gap_analysis(
    report: Any,
    file: str | None,
    card: Mapping[str, Any] | None = None,
    delivered: str | None = None,
    rounds: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any] | None:
    """A summary of the delivered gap analysis (the analyzer's result, ``gap_report.json``): the samples it
    analysed and how many have a failure, whose failures they are (``checkpoint``: ``START``, or the round
    that trained the model, such as the ``delivered`` one; None when the report does not say, or while the
    plan runs), the analyzer, its failure groups per kind and the first ``TOP_FAILURES`` by its rank, and its
    limitations; None without one."""
    if not isinstance(report, Mapping):
        return None
    nested, provenance = _mapping(report.get("gap_report")), _mapping(report.get("provenance"))
    failures = sorted(
        (failure for failure in report.get("failures") or () if isinstance(failure, Mapping)),
        key=lambda failure: (failure.get("rank") or 0, str(failure.get("id"))),
    )
    analyzed = report.get("sample_count")
    # As in the rounds: a hardness threshold counts another population than the failure groups.
    failed = nested.get("bad_sample_count") if not nested.get("threshold") else None
    context = _mapping(report.get("context"))
    role, analyzed_model = context.get("dataset_role"), _mapping(context.get("checkpoint")).get("sha256")
    trained_in = {r["effect"].get("checkpoint"): r["key"] for r in rounds}
    if card is None or analyzed_model is None:
        whose = None
    elif analyzed_model == card.get("sha256"):
        whose = delivered
    else:
        whose = trained_in.get(analyzed_model, START)
    return {
        "file": file,
        "data_role": ROLES[role]["role"] if role in ROLES else TUNING,
        "checkpoint": whose,
        "analyzer": nested.get("analyzer") or provenance.get("analyzer"),
        "analyzer_version": nested.get("analyzer_version") or provenance.get("analyzer_version"),
        "model": nested.get("model"),
        "analyzed": analyzed,
        "failed": failed,
        "failed_share": failed / analyzed if isinstance(failed, int) and analyzed else None,
        "failure_groups": len(failures),
        "by_kind": _kinds(failures),
        "top": [_failure_row(failure) for failure in failures[:TOP_FAILURES]],
        "ranking": _mapping(report.get("ranking_policy")).get("description") or nested.get("ranking_policy"),
        "limitations": [str(text) for text in report.get("limitations") or ()],
    }


def _kinds(failures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per failure kind, most affected first: its failure groups and the distinct samples they list
    (``affected``; a lower bound, ``at_least``, when a group lists fewer samples than it affects)."""
    kinds: dict[str, dict[str, Any]] = {}
    for failure in failures:
        kind = kinds.setdefault(str(failure.get("kind")), {"groups": 0, "samples": set(), "at_least": False})
        listed = [str(sample) for sample in failure.get("sample_ids") or ()]
        kind["groups"] += 1
        kind["samples"].update(listed)
        kind["at_least"] = kind["at_least"] or len(listed) < (failure.get("affected_count") or 0)
    rows = [
        {
            "kind": name,
            "groups": kind["groups"],
            "affected": len(kind["samples"]),
            "at_least": kind["at_least"],
        }
        for name, kind in kinds.items()
    ]
    return sorted(rows, key=lambda row: (-row["affected"], row["kind"]))


def _failure_row(failure: Mapping[str, Any]) -> dict[str, Any]:
    """One failure group as the outcome lists it: its rank, kind, group (its slice; None for the kind as
    a whole), how many of its samples it affects, its priority and a few example sample ids."""
    return {
        "rank": failure.get("rank"),
        "kind": failure.get("kind"),
        "group": failure.get("slice"),
        "affected": failure.get("affected_count"),
        "of": failure.get("support"),
        "share": failure.get("affected_fraction"),
        "priority": failure.get("priority_score"),
        "examples": [str(sample) for sample in failure.get("sample_ids") or ()][:EXAMPLES],
    }


def _mining(mined: Mapping[str, Any] | None, rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """What a mining-only plan mined (the model card's ``mined``) and how (its round's action: the mining
    method and policy, the failed tuning-set samples it searched from, the similarity of what it found);
    None when it delivered no selection."""
    if not mined:
        return None
    action = (rounds[-1].get("action") or {}) if rounds else {}
    return {
        "mined": mined.get("count"),
        "data_role": POOL,
        "method": action.get("method"),
        "policy": {key: action[key] for key in POLICY_KEYS if action.get(key) is not None},
        "query_samples": action.get("seeds"),
        "similarity": action.get("similarity"),
        "by_kind": [dict(kind) for kind in mined.get("by_kind") or ()],
        "files": {key: mined[key] for key in ("samples", "selection") if mined.get(key)},
    }


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _final(
    card: Mapping[str, Any] | None,
    checkpoints: Mapping[str, Any],
    tuning: Mapping[str, Any],
    test: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The delivered result: which checkpoint and by what rule (``checkpoints``), the model file, the
    tuning-set scores (``tuning``: metric, start, end), the test-set score (``test``, ``_test``), the other
    ``files`` in the delivery folder (name -> path) and, for a mining-only plan, what it ``mined`` (count,
    by failure kind, its files), for one that only makes images what it ``generated``; None while the plan
    runs."""
    if card is None:
        return None
    return {
        "checkpoints": dict(checkpoints),
        "model": {
            "file": card.get("file"),
            "sha256": card.get("sha256"),
            "size_bytes": card.get("size_bytes"),
            "name": card.get("model"),
            "teacher": card.get("teacher"),
        },
        "tuning": dict(tuning),
        "test": dict(test) if test is not None else None,
        "files": dict(card.get("files") or {}),
        "mined": dict(card["mined"]) if card.get("mined") else None,
        "generated": dict(card["generated"]) if card.get("generated") else None,
    }


def _test(test: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``final.test``: a scored benchmark's ``metric`` with the ``winner``'s and the ``baseline``'s score
    on it (None: that one was not scored), their ``change`` (winner minus baseline), the score of the
    ``original`` that a small copy was made from (None: the winner is no copy, or one of the baseline), how
    many samples it averages (``of``), the scored ``checkpoint`` and its ``gpu_hours``, how many plans have
    used the test set (``times_used``; None in a plan that ran no workflow files) and the earlier ones that
    this score comes from (``taken_from``), as the test role (``data_role``); a failed one's ``reason``; None
    when it was not scored (``header.test_set`` says why)."""
    if test is None or test.get("status") not in (SCORED, FAILED):
        return None
    if test["status"] == FAILED:
        return {"status": FAILED, "data_role": TEST, "reason": test.get("reason")}
    return {
        "status": SCORED,
        "data_role": TEST,
        "dataset": "benchmark",
        "metric": test["metric"],
        "winner": test["winner"],
        "baseline": test.get("baseline"),
        "change": changes(test.get("baseline"), test["winner"])["absolute_change"],
        "original": test.get("original"),
        "of": test.get("of"),
        "checkpoint": test.get("checkpoint"),
        "gpu_hours": test.get("gpu_hours"),
        "times_used": test.get("times_used"),
        "taken_from": list(test.get("taken_from") or ()),
    }


def test_set(test: Mapping[str, Any] | None) -> str:
    """What the test set says of a benchmark scoring (``build``'s ``test``), in words: its scores, why it
    failed or was not scored, or that it is being scored (None: ``TEST_NOT_RECORDED``)."""
    status = (test or {}).get("status")
    if status == SCORED:
        winner, baseline, of = test["winner"], test.get("baseline"), test.get("of")
        kind = "queries" if test["metric"] in METRIC_LABELS else "samples"
        size = f", {fmt(of)} {kind}" if of is not None else ""
        start = "the baseline has no score on it"
        if baseline is not None:
            start = f"baseline {fmt(float(baseline))}, change {signed(winner - baseline)}"
        if test.get("original") is not None:
            start += f"; the model that this small copy was made from has {fmt(float(test['original']))}"
        used, before = test.get("times_used") or 1, test.get("taken_from")
        when = f"scored{' once,' if used == 1 else ''} after the final checkpoint was chosen"
        if before:
            when = f"the score is the one of {' and '.join(before)}, for the same checkpoint"
        if used > 1:
            start += f"; {used} plans have used this test set, so its score is a weaker proof than at first"
        return (
            f"{test['metric']} {fmt(float(winner))} on the held-out benchmark{size}, independent of"
            f" tuning ({when}); {start}"
        )
    if status == FAILED:
        return f"failed: {test.get('reason') or 'no reason recorded'}"
    if status == UNSCORED:
        return f"not scored ({test.get('reason') or 'no reason recorded'})"
    if status == SCORING:
        return TEST_SCORING
    return TEST_NOT_RECORDED


def _test_set(test: Mapping[str, Any] | None, given: bool, case: str) -> str:
    """``header.test_set``: ``TEST_NOT_GIVEN`` without a benchmark, ``TEST_PENDING`` while the plan runs
    and none was recorded, else ``test_set``."""
    if not given:
        return TEST_NOT_GIVEN
    if test is None and case == "running":
        return TEST_PENDING
    return test_set(test)


def _observed(
    case: str, budget: Mapping[str, Any], rounds: Sequence[Mapping[str, Any]], gears: "Gears"
) -> str:
    used = f"{budget['gpu_hours_used']:.2f} of {budget['gpu_hours']} GPU-hours used"
    if case == "teachers_tried":
        return f"{budget['teachers_used']} of {budget['max_teachers']} teachers tried; {used}"
    if case in ("max_rounds", "accuracy_met", *gears.stops):
        first = gears.first
        ran = Counter(gears.of(r["gear"]).name for r in rounds)
        said = [
            how_many(ran[gear.name], gear.round_name)
            + (f" of {gear.name}" if gear is not first and gear.round_name == first.round_name else "")
            for gear in gears
            if gear is first or gear.name in ran
        ]
        before = sum(bool(r.get("taken_from")) for r in rounds)
        ran_before = f", {before} of them in an earlier plan" if before else ""
        reasons = review_reasons(rounds) if case == "needs_review" else []
        return "; ".join([*reasons, f"{' and '.join(said)} ran{ran_before}", used])
    return used


def review_reasons(rounds: Sequence[Mapping[str, Any]]) -> list[str]:
    """What a person has to look at, in the words of the last round of the DEFT loop."""
    last = next((r for r in reversed(rounds) if r["gear"] == DATA_GEAR), None)
    if last is None:
        return []
    return list((last["effect"].get("check") or {}).get("reasons") or ())  # an old round has no check


def _next_actions(
    case: str,
    causes: Mapping[str, Mapping[str, Any]],
    rounds: Sequence[Mapping[str, Any]],
    ends: Mapping[str, str],
    gears: "Gears",
    loop: bool = True,
    suggestions: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Next steps from the stop case, from why the gears of each kind have ended (``ends``) and from the
    causes' statuses (rules, in this order). ``loop``: the plan runs the DEFT loop, which can have more
    rounds. ``suggestions``: what gears that the plan does not have could do for its model."""
    if case in ("target_met", "completed", "running"):
        return []
    if case in ("worker_failed", "not_repaired"):
        what = "the worker" if case == "worker_failed" else "what the error names"
        return [{"who": "you", "what": f"fix {what}, then ask KHAI to resume the plan", "from_cause": None}]
    if case == "step_failed":
        return [
            {
                "who": "you",
                "what": "fix what the step's error names, then ask KHAI for a new plan",
                "from_cause": None,
            }
        ]
    hours = [h for h in (_hours(r) for r in rounds if not r.get("taken_from")) if h is not None]
    per_round = sum(hours) / len(hours) if hours else None
    actions = []
    data_end = ends.get(DATA_GEAR, case)
    another_helps = data_end not in ("target_met", *gears.stops)
    for key, cause in [] if case == "accuracy_met" else list(causes.items())[:TOP_CAUSES]:
        if cause["status"] == "open" and another_helps:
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
    if case == "wall_time":
        actions.append({"who": "you", "what": "allow a longer maximum runtime", "from_cause": None})
    if case == "teachers_tried":
        actions.append({"who": "you", "what": "allow another teacher or more rounds", "from_cause": None})
    more = "allow more rounds" if loop else "train longer or on more data, or run the DEFT loop"
    said = [
        gears.of(kind).next_step(stop, rounds) or (more if stop == "max_rounds" else "")
        for kind, stop in ends.items()
    ]
    ended = list(dict.fromkeys(filter(None, said)))
    if case == "accuracy_met":
        ended.append(
            "measure the other targets where the model will run, or let KHAI make small copies of it"
        )
    if data_end in GOES_ON_AFTER:
        ended += suggestions
    return [*({"who": "you", "what": one, "from_cause": None} for one in ended), *actions]


def first_screen(record: Mapping[str, Any]) -> dict[str, str]:
    """The texts of the first screen of ``report.md``, for another layout of the same report
    (``report.html``): the ``title``, the ``kpi`` on the tuning set with its ``target``, ``why_stopped``, the
    ``model`` to use, the ``cost`` under its ``cost_label`` (so far while the plan runs), the ``test_set``,
    the ``main_caveat`` and how to go on (``resume``)."""
    header = record["header"]
    headline, stop = header["headline"], header["stop"]
    return {
        "title": f"KHAI run {header['run_id']}: {_standing(header)}",
        "kpi": f"{fmt(headline['start'])} → {fmt(headline['end'])}{change_text(_whole_change(record))}",
        "target": f"target {_goal(headline)}"
        + (f", short by {fmt(headline['gap'])}" if headline["gap"] else ""),
        "why_stopped": f"{stop['case'].replace('_', ' ')} ({stop['rule']}; {stop['observed']})",
        "model": _model_text(record["final"], stop["case"]),
        "cost": _cost_text(record),
        "cost_label": _cost_label(record),
        "test_set": header["test_set"],
        "main_caveat": header["main_caveat"],
        "resume": _resume_text(record),
    }


def _cost_label(record: Mapping[str, Any]) -> str:
    """``Cost`` of an ended plan, ``Cost so far`` of one that still runs."""
    return "Cost" if record["header"]["record_state"] == FINAL else "Cost so far"


def _cost_text(record: Mapping[str, Any]) -> str:
    """The plan's cost in one line: GPU-hours of its budget, hours since it started, planning-model tokens."""
    budget, cost = record["constraints"]["budget"], record["cost"]
    usage = cost.get("planning_model")
    tokens = (
        f"{fmt(total_tokens(usage))} planning-model tokens in "
        f"{fmt(usage['calls'])} calls"
        if usage
        else "planning-model tokens not recorded"
    )
    steps = cost.get("step_model")
    by_steps = (
        f", {fmt(total_tokens(steps))} step-model tokens in "
        f"{fmt(steps['calls'])} calls"
        if steps
        else ""
    )
    return (
        f"{fmt(budget['spent'])} of {fmt(budget['limit'])} GPU-hours, {fmt(cost.get('wall_hours'))} hours, "
        f"{tokens}{by_steps}"
    )


def _shown_base(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The failures of the first gap analysis that the shares of the causes count from; none for a record of
    v0.1, which recorded a mining seed count there."""
    if record["header"]["schema_version"] == "khai.run-record.v0.1":
        return None
    return record["failure_base"]


def _base_text(record: Mapping[str, Any], base: Mapping[str, Any]) -> str:
    return (
        f"Gap analysis found {fmt(base['failed'])} failures among {fmt(base['of'])} samples "
        f"at the start of {base['round']} ({base['data_role']} set). Groups can overlap. "
        f"Outside all groups in {base['round']}: {_pct(record['unexplained_share'])}."
    )


def _cause_columns(causes: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], Any]:
    """The columns of the run's own causes: their heads, and the cells of one cause: its share of the
    failures, for the queries of an image search (which have a score of their own) its group's score from the
    first attempt to the last and its gain over the mining seeds, and its step-model calls and tokens."""
    measured = any(_is_measured(attempt) for cause in causes.values() for attempt in cause["attempts"])
    used = any(cause.get("step_model") for cause in causes.values())
    heads = [
        "Share of failures",
        *(["Group mAP, first → last attempt", "Gain over mining seeds"] if measured else []),
        *(["Step-model calls", "Step-model tokens"] if used else []),
    ]

    def cells_of(cause: Mapping[str, Any]) -> list[str]:
        attempts, found_in = cause["attempts"], cause["found_in"]
        denominator = cause.get("failed_queries")
        share = f"n/a ({fmt(cause['failing'])} affected in {found_in})"
        if denominator is not None:
            share = f"{_pct(cause['share'])} ({fmt(cause['failing'])} of {fmt(denominator)} in {found_in})"
        cells = [share]
        if measured:
            first = attempts[0]["group_map"][0] if attempts else None
            last = attempts[-1]["group_map"][1] if attempts else None
            gain = attempts[-1]["gain_over_failed"] if attempts else None
            cells += [f"{fmt(first)} → {fmt(last)}", signed(gain)]
        if used:
            cells += _usage_cells(cause.get("step_model")).split(" | ")
        return cells

    return heads, cells_of


def _joined_columns(record: Mapping[str, Any]) -> tuple[list[str], Any] | None:
    """The run's own columns of each cause (``_cause_columns``) for the ledger's table, joined by the failure
    group; a group that the run has no cause of has none."""
    causes = record["root_causes"]
    if not causes:
        return None
    heads, cells_of = _cause_columns(causes)
    by_group = {cause["name"]: cause for cause in causes.values()}

    def joined(group: str) -> list[str]:
        cause = by_group.get(group)
        return cells_of(cause) if cause else ["–"] * len(heads)

    return heads, joined


RESULT_SECTION, STANDING_SECTION = "I. Root cause to result", "II. Root cause analysis"
ACTION_WORDS = {"mine": "mine", "generate": "SDG"}
MOSTLY_FIRST = 0.4  # the share of the plan's gain from which its first round brings most of it


def _standing_lines(record: Mapping[str, Any]) -> list[str]:
    """What the root causes of the gap analysis's ledger led to, step by step (``RESULT_SECTION``), and the
    analysis of where they stand, with the root-cause report of the latest round (``STANDING_SECTION``). None
    without a ledger."""
    standing = record.get("root_cause_standing")
    if not standing:
        return []
    return [
        *_result_lines(record, standing),
        "",
        f"## {STANDING_SECTION}",
        "",
        *ledger_report.analysis_lines(standing, _gained(record)),
        *(["", _base_text(record, base)] if (base := _shown_base(record)) else []),
        "",
        *ledger_report.report_lines(standing, _joined_columns(record)),
    ]


def _data_rounds(record: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    return list(_of_gear(record, DATA_GEAR).items())


def _gained(record: Mapping[str, Any]) -> str | None:
    """Where the gain on the tuning set came from: most of it in round 1, or spread over the rounds."""
    gains = [(key, (it.get("change") or {}).get("change")) for key, it in _data_rounds(record)]
    gains = [(key, gain) for key, gain in gains if gain is not None]
    total = record["header"]["headline"].get("absolute_change")
    if not gains or not total or total <= 0:
        return None
    first_key, first = gains[0]
    if first >= MOSTLY_FIRST * total:
        last_key, last = gains[-1]
        later = f"; later rounds add less (the last, {last_key}: {last:+.3f})" if len(gains) > 1 else ""
        share = f"{first:+.3f} of {total:+.3f} on the tuning set"
        return f"Most of the gain comes in {first_key} ({share}){later}."
    best_key, best = max(gains, key=lambda one: one[1])
    return f"The gain is spread over the rounds; the largest is {best_key}'s ({best:+.3f} of {total:+.3f})."


def _result_lines(record: Mapping[str, Any], standing: Mapping[str, Any]) -> list[str]:
    """The plan in a paragraph, how it is measured, and a row for the start and one for each round of the Data
    Gear: the root causes it addressed, what it did about them, the failing tuning queries after it (the gap
    analysis of the round after it; none after the last), the KPI on the tuning set after it and on the test
    set for the delivered round, and the gain from it."""
    headline = record["header"]["headline"]
    metric = headline["metric"]
    failing = {one["round"]: one for one in standing["rounds"]}
    final = record["final"] or {}  # none while the plan runs
    test = final.get("test") or {}
    scored = test.get("winner") is not None
    delivered = (final.get("checkpoints") or {}).get("delivered")
    first = failing.get(1)
    lines = [
        "",
        f"## {RESULT_SECTION}",
        "",
        _result_text(record, test if scored else None),
        "",
        "Metric and test-set setup:",
        "",
        f"- Metric: {metric}, on the tuning set"
        + (f" ({fmt(first['queries'])} queries)" if first and first["queries"] else "")
        + (f" and once on the held-out test set ({fmt(test.get('of'))} queries)" if scored else "")
        + ".",
        "- A query fails when the gap analysis finds that its result misses what it asks for. The gap "
        "report, the routing and the mining use only the tuning set, so the failing counts in the table are "
        "of it"
        + (f": {_failing_cell(first)} at the start" if first else "")
        + ".",
        f"- Target: {_goal(headline)}.",
        "",
        f"| Step | Root cause addressed | Corrective action | Failing tuning queries | Tuning {metric} "
        f"| Test {metric} | Gain from this step |",
        "|---|---|---|---|---|---|---|",
        f"| Base (start) | — | — | {_failing_cell(first)} | {fmt(headline['start'])} "
        f"| {fmt(test.get('baseline')) if scored else '—'} | — |",
    ]
    for index, (key, it) in enumerate(_data_rounds(record)):
        number = _round_number(key)
        actions = [
            *([f"**Mine:** {fmt(it['mined'])} rows"] if it.get("mined") else []),
            *([f"**Generate:** {fmt(it['generated'])} images"] if it.get("generated") else []),
        ]
        best = key == delivered
        gain = f"{_change_cell(it.get('change'))} tuning"
        if best and scored:
            gain += f"; {signed(test.get('change'))} test, from the base"
        lines.append(
            f"| DEFT round {number or key}{' (delivered)' if best else ''} "
            f"| {_addressed(failing.get(number), index)} | {'; '.join(actions) or 'nothing'} "
            f"| {_failing_cell(failing.get(number + 1) if number else None)} | {fmt(it['tuning'][1])} "
            f"| {fmt(test['winner']) if best and scored else '—'} | {gain} |"
        )
    lines += [
        "",
        "Failing tuning queries: those that the gap analysis found failing after the step, at the start of "
        "the next round (none after the last round). The test set scores only the start and the delivered "
        "model.",
    ]
    return lines


def _result_text(record: Mapping[str, Any], test: Mapping[str, Any] | None) -> str:
    """The plan in a sentence or two: the KPI from the start to the end against its target, the test set, and
    where the gain came from."""
    headline = record["header"]["headline"]
    met = record["header"]["target_met"]
    target = (
        "" if headline["target"] is None
        else f", {'meeting' if met else 'short of'} the target {_goal(headline)}"
        + (f" by {fmt(headline['gap'])}" if not met and headline.get("gap") else "")
    )
    text = (
        f"DEFT lifts the tuning-set {headline['metric']} from {fmt(headline['start'])} to "
        f"{fmt(headline['end'])}{target}."
    )
    if test:
        text += (
            f" On the held-out test set: {fmt(test['baseline'])} → {fmt(test['winner'])} "
            f"({signed(test.get('change'))})."
        )
    gained = _gained(record)
    return f"{text} {gained}" if gained else text


def _addressed(round_: Mapping[str, Any] | None, index: int) -> str:
    """The weak groups that the gap analysis found at the start of a round, and where its router sent the open
    root causes (also those of earlier rounds that it no longer lists)."""
    if not round_:
        return "n/a"
    actions = round_.get("actions") or {}
    sent = ", ".join(
        f"{count} to {ACTION_WORDS.get(action, action)}" for action, count in sorted(actions.items())
    )
    found = (
        f"Base model fails on {round_['weak']} weak groups" if index == 0
        else f"Same, for the {round_['weak']} groups still weak"
    )
    return found + (f" (router: {sent})" if sent else "")


def _failing_cell(round_: Mapping[str, Any] | None) -> str:
    if not round_ or round_["failed"] is None or round_["queries"] is None:
        return "n/a"
    share = f" ({round_['failed'] / round_['queries']:.1%})" if round_["queries"] else ""
    return f"{fmt(round_['failed'])}{share}"


def _round_number(key: str) -> int | None:
    """The number of a round of the Data Gear as the gap analysis counts it (``r3`` → 3); None for another."""
    found = re.fullmatch(r"r(\d+)", key)
    return int(found[1]) if found else None


def rounds_summary(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rounds summary that ``report.md`` and ``report.html`` print: a row for each round or trial with its
    key numbers, and their ``total``. None for a plan that ran no round.

    Each row: the ``round`` and its ``gear``; the KPI on the tuning set before and after it (``tuning``) and
    its ``change``; its other tuning-set ``scores`` after it (``metrics``: their names, the KPI's left out);
    the router's ``choice`` and what it ``aimed_at``; the rows it ``mined``, ``generated`` and ``added`` to
    training, its ``training_set`` and the ``synthetic`` rows in it, its ``verifier`` (pass rate, judged) and
    ``generation_minutes``; its root ``causes``: how many it ``found``, ``worked_on`` and
    ``improved`` (an attempt with the verdict improved); its ``gpu_hours``, ``wall_hours``, ``planning_model``
    and ``step_model``; and whether it was ``kept`` (or why it ``failed``). ``outside``: the planning model's
    calls outside the rounds. ``start``: the KPI and the scores of the start model. ``shown``: which of the
    columns that only some gears fill (choice, aim, data, training set, generation) any round has.

    The ``total``: the KPI from the start to the delivered model with the plan's change and that model's
    scores; the sums of the rows (rows added, GPU-hours, hours, step-model calls and tokens); the planning
    model's calls and tokens of the whole plan, which the rounds and the rows outside them add up to; the
    causes each counted once (found, worked on in any round, improved in any round); and how many rounds were
    kept."""
    iterations = record["iterations"]
    if not iterations:
        return None
    header, causes = record["header"], list(record["root_causes"].values())
    headline = header["headline"]
    scored = [{"scores": one.get("scores") or {}} for one in iterations.values()]
    metrics = score_names(scored, headline["metric"])[1:]
    rows = []
    for key, one in iterations.items():
        tried = [attempt for cause in causes for attempt in cause["attempts"] if attempt["round"] == key]
        rows.append(
            {
                "round": key,
                "gear": one.get("gear"),
                "tuning": one["tuning"],
                "change": one.get("change"),
                "scores": {name: (one.get("scores") or {}).get(name) for name in metrics},
                "choice": (one.get("choice") or {}).get("actions"),
                "aimed_at": one.get("aimed_at"),
                "mined": one.get("mined"),
                "generated": one.get("generated"),
                "added": one.get("added"),
                "training_set": one.get("training_set"),
                "synthetic": one.get("training_synthetic"),
                "verifier": (one.get("verifier_pass_rate"), one.get("verifier_judged")),
                "generation_minutes": _minutes(one.get("generation_seconds")),
                "causes": {
                    "found": sum(cause["found_in"] == key for cause in causes),
                    "worked_on": len(tried),
                    "improved": sum(attempt.get("verdict") == IMPROVED for attempt in tried),
                },
                "gpu_hours": one.get("gpu_hours"),
                "wall_hours": one.get("wall_hours"),
                "planning_model": one.get("planning_model"),
                "step_model": one.get("step_model"),
                "kept": one.get("kept"),
                "failed": one.get("failed"),
            }
        )
    delivered = iterations.get(headline["end_is"]) or {}
    cost = record["cost"]
    total = {
        "tuning": (headline["start"], headline["end"]),
        "change": headline.get("absolute_change"),
        "scores": {name: (delivered.get("scores") or {}).get(name) for name in metrics},
        "choice": None,
        "aimed_at": "",
        "mined": _measured_sum(row["mined"] for row in rows),
        "generated": _measured_sum(row["generated"] for row in rows),
        "added": _measured_sum(row["added"] for row in rows),
        "training_set": rows[-1]["training_set"],  # the last round's: it holds every row added before
        "synthetic": rows[-1]["synthetic"],
        "verifier": (None, None),
        "generation_minutes": _measured_sum(row["generation_minutes"] for row in rows if row["generated"]),
        "causes": {
            "found": sum(row["causes"]["found"] for row in rows),
            "worked_on": sum(1 for cause in causes if cause["attempts"]),
            "improved": sum(
                1 for cause in causes if any(one.get("verdict") == IMPROVED for one in cause["attempts"])
            ),
        },
        "gpu_hours": _measured_sum(row["gpu_hours"] for row in rows),
        "wall_hours": _measured_sum(row["wall_hours"] for row in rows),
        "planning_model": _counts_of(cost.get("planning_model")),
        "step_model": _counts_of(cost.get("step_model")),
        "kept": sum(row["kept"] is True for row in rows),
        "rounds": len(rows),
    }
    first = next(iter(iterations.values()))
    return {
        "metric": headline["metric"],
        "metrics": metrics,
        "start": {"tuning": headline["start"], "scores": first.get("scores_before") or {}},
        "rows": rows,
        "outside": cost.get("planning_model_outside_rounds"),
        "total": total,
        "shown": {
            "choice": any(row["choice"] is not None for row in rows),
            "aimed_at": any(row["aimed_at"] for row in rows),
            "data": any(row[name] is not None for row in rows for name in ("mined", "generated")),
            "training": any(row["training_set"] is not None for row in rows),
            "generation": any(row["generated"] for row in rows),
        },
    }


def _measured_sum(values: Iterable[Any]) -> Any:
    """The sum of the values; None when one of them was not measured, so that no total is short."""
    known = list(values)
    return None if not known or None in known else sum(known)


def _counts_of(usage: Mapping[str, Any] | None) -> dict[str, int] | None:
    """``usage`` without its split by group and its note."""
    return None if usage is None else {name: usage[name] for name in USAGE_FIELDS}


TEXT, NUMBER, KEPT = "text", "number", "kept"  # how a column of the rounds summary is shown
PLANNING = "planning"  # the columns that the rows of the planning model outside the rounds fill


def summary_table(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The rounds summary (``rounds_summary``) as a table for ``report.md`` and ``report.html`` alike: its
    ``heads``, the ``kinds`` of its columns (``TEXT``, ``NUMBER``, ``KEPT``), its ``planning`` columns, and
    its ``rows``: the start, each round, the planning model's rows outside the rounds (``outside``: a name,
    then cells only in its columns) and the ``total``. A column shows only when some round has its numbers:
    the router's choice, what the round aimed at, what was mined and generated, the training set, the
    verifier and the time to generate."""
    shown, metrics = summary["shown"], summary["metrics"]
    columns: list[tuple[str, str, Any]] = [
        ("Round", TEXT, lambda row: row["round"]),
        ("Gear", TEXT, lambda row: row.get("gear") or ""),
        *([("Choice", TEXT, lambda row: steps_text(row["choice"]) if row["choice"] is not None else "")]
          if shown["choice"] else []),
        *([("Aimed at", TEXT, lambda row: row["aimed_at"] or "")] if shown["aimed_at"] else []),
        (f"Tuning {summary['metric']}, before → after", TEXT, lambda row: f"{fmt(row['tuning'][0])} → "
                                                                       f"{fmt(row['tuning'][1])}"),
        ("Change ± 95%", TEXT, lambda row: row["change_text"]),
        *((f"{METRIC_LABELS.get(name, name)} after", NUMBER, lambda row, name=name: fmt(row["scores"][name]))
          for name in metrics),
        *([("Mined", NUMBER, lambda row: fmt(row["mined"])),
           ("Generated", NUMBER, lambda row: fmt(row["generated"]))] if shown["data"] else []),
        ("Rows added", NUMBER, lambda row: fmt(row["added"])),
        *([("Training set (synthetic)", NUMBER, _training_text)] if shown["training"] else []),
        *([("Verifier pass", NUMBER, lambda row: _verifier_text(*row["verifier"])),
           ("SDG time", NUMBER, lambda row: _minutes_text(row["generation_minutes"]))]
          if shown["generation"] else []),
        ("Root causes found / worked on / improved", NUMBER,
         lambda row: "{found} / {worked_on} / {improved}".format(**row["causes"])),
        ("GPU-hours", NUMBER, lambda row: fmt(row["gpu_hours"])),
        ("Hours", NUMBER, lambda row: fmt(row["wall_hours"])),
        ("Planning-model calls", PLANNING, lambda row: _usage_of(row["planning_model"], "calls")),
        ("Planning-model tokens", PLANNING, lambda row: _usage_of(row["planning_model"], "tokens")),
        ("Step-model calls", NUMBER, lambda row: _usage_of(row["step_model"], "calls")),
        ("Step-model tokens", NUMBER, lambda row: _usage_of(row["step_model"], "tokens")),
        ("Kept", KEPT, lambda row: row["kept_text"]),
    ]
    heads = [head for head, _, _ in columns]
    kinds = [NUMBER if kind == PLANNING else kind for _, kind, _ in columns]
    planning = [index for index, (_, kind, _) in enumerate(columns) if kind == PLANNING]

    def cells(row: Mapping[str, Any]) -> list[str]:
        return [cell(row) for _, _, cell in columns]

    start = summary["start"]
    start_cells = [
        "start", "", *([""] if shown["choice"] else []), *([""] if shown["aimed_at"] else []),
        fmt(start["tuning"]), "",
        *(fmt(start["scores"].get(name)) for name in metrics),
    ]
    start_cells += [""] * (len(heads) - len(start_cells))
    rows: list[dict[str, Any]] = [{"kind": "start", "cells": start_cells}]
    outside = summary["outside"]
    if outside:
        rows.append(_outside_cells("before the rounds", outside["before"], len(heads), planning))
    for row in summary["rows"]:
        shown_row = {**row, "change_text": _change_cell(row["change"]),
                     "kept_text": kept_text(row) if row["kept"] is not None or row["failed"] else "n/a"}
        rows.append(
            {"kind": "round", "cells": cells(shown_row), "kept": row["kept"], "failed": row["failed"]}
        )
    if outside and any(outside["between"].values()):
        rows.append(_outside_cells("between rounds", outside["between"], len(heads), planning))
    if outside and outside["after"] is not None:
        rows.append(_outside_cells("after the rounds", outside["after"], len(heads), planning))
    total = summary["total"]
    shown_total = {**total, "round": "total", "gear": "", "change_text": signed(total["change"]),
                   "kept_text": f"{total['kept']} of {total['rounds']} kept"}
    rows.append({"kind": "total", "cells": cells(shown_total)})
    return {"heads": heads, "kinds": kinds, "planning": planning, "rows": rows}


def _outside_cells(name: str, usage: Mapping[str, Any], width: int, planning: list[int]) -> dict[str, Any]:
    """A row of the planning model's calls outside the rounds: its name and the planning model's cells."""
    cells = [name, *[""] * (width - 1)]
    cells[planning[0]], cells[planning[1]] = _usage_of(usage, "calls"), _usage_of(usage, "tokens")
    return {"kind": "outside", "cells": cells}


def _usage_of(usage: Mapping[str, Any] | None, what: str) -> str:
    """The calls of a usage, or its tokens (input and output together); n/a when they were not counted."""
    if not usage:
        return "n/a"
    return fmt(usage["calls"] if what == "calls" else total_tokens(usage))


def _training_text(row: Mapping[str, Any]) -> str:
    return f"{fmt(row['training_set'])} ({fmt(row['synthetic'])})"


def _verifier_text(rate: float | None, judged: int | None) -> str:
    return "" if rate is None else f"{rate:.0%} of {fmt(judged)} judged"


def _minutes_text(minutes: float | None) -> str:
    return "" if minutes is None else f"{minutes} min"


def _kpi_cost_lines(record: Mapping[str, Any]) -> list[str]:
    """The rounds summary (``rounds_summary``, ``summary_table``) as a Markdown table, under the section of
    the cost: a start row, a row for each round, rows of the planning model before the first round, between
    rounds and after the last one (so that its column adds up to the plan's count), and the total. An older
    record lacks some numbers: n/a."""
    summary = rounds_summary(record)
    if summary is None:
        return []
    table = summary_table(summary)
    heads = table["heads"]
    lines = ["", f"### {ROUNDS_SUMMARY}", "", f"| {' | '.join(heads)} |", "|---" * len(heads) + "|"]
    for row in table["rows"]:
        cells = list(row["cells"])
        if row["kind"] == "total":
            cells[0] = "**total**"
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", SUMMARY_NOTE, "", f"Step models: {STEP_MODELS_COUNTED}."]
    return lines


def _change_cell(change: Mapping[str, Any] | None) -> str:
    if not change or change.get("change") is None:
        return "n/a"
    ci95 = change.get("ci95")
    return f"{change['change']:+.3f}" + (f" ± {ci95:.3f}" if ci95 is not None else "")


def total_tokens(usage: Mapping[str, Any]) -> int:
    """The tokens of a usage, input and output together: the report shows only the total."""
    return usage["input_tokens"] + usage["output_tokens"]


def _usage_cells(usage: Mapping[str, Any] | None) -> str:
    """The calls and the tokens (input and output together) of a usage, as two cells; n/a when not counted."""
    if not usage:
        return "n/a | n/a"
    return f"{fmt(usage['calls'])} | {fmt(total_tokens(usage))}"


def _step_tokens(usage: Mapping[str, Any] | None) -> str:
    if usage is None:
        return ""
    return (
        f"; step models: {fmt(usage['calls'])} calls, {fmt(total_tokens(usage))} tokens"
    )


def _tokens(usage: Mapping[str, Any] | None) -> str:
    if usage is None:
        return "planning-model tokens: not recorded"
    return (
        f"planning model: {fmt(usage['calls'])} calls, {fmt(total_tokens(usage))} tokens ({usage['counted']})"
    )


def _value_text(judged: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    """The value of a target besides the KPI, or why it has none."""
    if judged["value"] is not None:
        return fmt(judged["value"])
    of_copies = any(judged["metric"] in one["measured"] for one in copies(record))
    return "measured only of the small copies" if of_copies else "not measured"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _minutes(seconds: float | None) -> float | None:
    """Seconds as minutes, to a tenth; None stays None."""
    return None if seconds is None else round(seconds / 60, 1)


def _goal(headline: Mapping[str, Any]) -> str:
    if headline["target"] is None:
        return "none"
    return ("≥ " if headline["direction"] == "maximize" else "≤ ") + fmt(headline["target"])


def _gap(kpi: Mapping[str, Any], end: float | None) -> float | None:
    """How far ``end`` is from the target (0.0 once met; None without a target or a score)."""
    if kpi["target"] is None or end is None:
        return None
    return 0.0 if kpi["met"] else abs(kpi["target"] - end)


def _whole_change(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The change of the KPI with its range, where it is the one of the whole plan: only when the delivered
    round itself began from the start checkpoint."""
    headline = record["header"]["headline"]
    delivered = record["iterations"].get(headline["end_is"]) or {"tuning": (None, None)}
    return headline["change"] if delivered["tuning"][0] == headline["start"] else None


def _steps_line(steps: Sequence[Mapping[str, Any]]) -> str:
    """The running stage's steps that started, each with its status and, when it runs again, its
    attempt (``progress.steps``); the steps still pending are counted."""
    shown = [
        f"{step['step']} {step['status']}"
        + (f" (attempt {step['attempt']})" if step.get("attempt", 1) > 1 else "")
        for step in steps
        if step["status"] != "pending"
    ]
    pending = sum(step["status"] == "pending" for step in steps)
    return ", ".join([*shown, *([f"{pending} pending"] if pending else [])]) or "none started"


def _earlier_lines(record: Mapping[str, Any]) -> list[str]:
    """The plans that this one builds on, and what it did not have to do again."""
    header = record["header"]
    others = {"Takes the place of": header.get("parent_plan_id"), "Goes on from": header.get("continues")}
    lines = [f"- **{what}:** {plan_id}" for what, plan_id in others.items() if plan_id]
    taken = ", ".join(
        f"{how_many(one['steps'], 'finished step')} of {one['plan_id']} ({fmt(one['gpu_hours'])} GPU-hours)"
        for one in record.get("taken_over") or ()
    )
    return [*lines, f"- **Not done again:** {taken}"] if taken else lines


def _resume_text(record: Mapping[str, Any]) -> str:
    """How the work can go on after the plan."""
    header, resume = record["header"], record["resume"]
    new_plan = resume.get("new_plan")  # none in a record older than v0.14
    if header.get("replaced_by"):
        return f"Plan {header['replaced_by']} has taken the place of this one."
    if resume["how"]:
        return f"{resume['how']}, or {new_plan}" if new_plan else resume["how"]
    if header["stop"]["case"] == "running":
        return "This plan is still running."
    if new_plan:
        return f"This plan has ended. To go on, {new_plan}. It does not repeat the finished steps."
    return "This plan has ended; start a new plan to continue."


def _settings_lines(record: Mapping[str, Any]) -> list[str]:
    """The training settings of the delivered model, when a search has found them."""
    checkpoints = (record["final"] or {}).get("checkpoints") or {}
    trained = checkpoints.get("made_from") or checkpoints.get("delivered")
    made_by = _trials(record).get(trained)
    if made_by is None:
        return []
    return [f"- **Its training settings:** {settings_text(made_by['settings'])}; the others are the plan's"]


def _agreed_lines(record: Mapping[str, Any]) -> list[str]:
    """The settings that the user has agreed to while the plan ran."""
    agreed = record.get("agreed_settings") or {}
    said = "; ".join(f"{settings_text(settings)} ({card})" for card, settings in agreed.items())
    return [f"- **Changed on the way, as you agreed:** {said}"] if said else []


def _gear_lines(record: Mapping[str, Any], gears: "Gears") -> list[str]:
    """The ``Gears`` section of a plan that had more than one."""
    ran_gears = record.get("gears") or ()
    if len(ran_gears) < 2:
        return []
    metric = record["header"]["headline"]["metric"]
    lines = [
        "",
        "## Gears",
        "",
        f"| Gear | Model | Ran | Why it ended | Best tuning {metric} by then | GPU-hours |",
        "|---|---|---|---|---|---|",
    ]
    for one in ran_gears:
        ran = how_many(one["rounds"], gears.of(one["gear"]).round_name)
        why = (one["stop"] or "still running").replace("_", " ")
        lines.append(
            f"| {one['gear']} | {one['model']} | {ran} | {why} | {fmt(one['score'])} "
            f"| {fmt(one['gpu_hours'])} |"
        )
    return lines


def _extra_step_lines(record: Mapping[str, Any]) -> list[str]:
    """The section on the steps of the site's own skills: what the user wants each one for, and what it gave
    each time."""
    steps = record.get("extra_steps") or ()
    if not steps:
        return []
    lines = ["", "## Steps that this site has added", ""]
    for step in steps:
        settings = {name: one for name, one in step["settings"].items() if not has_reference(one)}
        said = f" ({settings_text(settings)})" if settings else ""
        lines.append(f"- {step['uses']}{said}: {' '.join(step['purpose'].split())}")
        lines += [f"  - {one['round'] or one['gear']}: {gave_text(one['gave'])}" for one in step["results"]]
        if not step["results"]:
            lines.append("  - it has no result")
    return lines


def _outcome_lines(record: Mapping[str, Any]) -> list[str]:
    """The ``Outcome`` section of a plan that runs one workflow: the workflow, then what its evaluation
    scored, what its gap analysis found and what it mined (a final record also says when a step the
    workflow has delivered nothing)."""
    outcome = record.get("outcome")
    if not outcome:
        return []
    workflow, final = outcome["workflow"], record["header"]["record_state"] == FINAL
    lines = ["", "## Outcome", "", f"The plan ran {workflow['title']}: {' → '.join(workflow['steps'])}."]
    if outcome["evaluation"]:
        lines += _evaluation_lines(outcome["evaluation"], record)
    if outcome["gap_analysis"]:
        lines += _gap_lines(outcome["gap_analysis"], (record["final"] or {}).get("checkpoints") or {})
    elif final and "analyze" in workflow["steps"]:
        lines += ["", "### Gap analysis", "", "No gap report was delivered."]
    if outcome["mining"]:
        lines += _mining_lines(outcome["mining"])
    elif final and "mine" in workflow["steps"]:
        lines += ["", "### Mining", "", "Nothing was mined: the plan delivered no selection."]
    if outcome.get("generation"):  # none in a record older than v0.19
        lines += _generation_lines(outcome["generation"])
    elif final and MAKE_IMAGES in workflow["steps"]:
        lines += ["", "### Synthetic images", "", "No images were made."]
    return lines


def _evaluation_lines(evaluation: Mapping[str, Any], record: Mapping[str, Any]) -> list[str]:
    kpi, checkpoint = evaluation["kpi"], evaluation["checkpoint"]
    teachers = record.get("provenance", {}).get("teachers") or []
    if checkpoint == START:
        scored = f"the start checkpoint{f' of {teachers[-1]}' if teachers else ''}, as it is"
    else:
        scored = "the latest evaluation" if checkpoint is None else f"the checkpoint of round {checkpoint}"
    if kpi["met"] is None:
        verdict = "no target given"
    elif kpi["met"]:
        verdict = f"meets the target {_goal(kpi)}"
    else:
        short = f" by {fmt(abs(kpi['target'] - kpi['value']))}" if kpi["value"] is not None else ""
        verdict = f"short of the target {_goal(kpi)}{short}"
    rows = dict(evaluation["metrics"])  # the KPI first, with its judged value
    if kpi["value"] is not None:
        rows = {kpi["metric"]: kpi["value"], **{name: v for name, v in rows.items() if name != kpi["metric"]}}
    lines = [
        "",
        "### Evaluation",
        "",
        f"Scored {scored}, on the {evaluation['data_role']} set: "
        f"{kpi['metric']} {fmt(kpi['value'])}, {verdict}.",
    ]
    if rows:
        lines += ["", "| Metric | Value |", "|---|---|"]
        lines += [
            f"| {_cell(name)}{' (KPI)' if name == kpi['metric'] else ''} | {fmt(value)} |"
            for name, value in rows.items()
        ]
    return lines


def _gap_lines(gap: Mapping[str, Any], checkpoints: Mapping[str, Any]) -> list[str]:
    analyzer = " ".join(str(part) for part in (_short(gap["analyzer"]), gap["analyzer_version"]) if part)
    found = f"{fmt(gap['analyzed'])} {gap['data_role']}-set samples analysed"
    checkpoint = gap.get("checkpoint")
    if checkpoint is not None and checkpoints.get("delivered") != START:  # the plan has more than one
        whose = "the start checkpoint" if checkpoint == START else f"the checkpoint of round {checkpoint}"
        found += f", as scored with {whose}"
    if gap["failed"] is not None:
        found += f"; {fmt(gap['failed'])} have at least one failure ({_pct(gap['failed_share'])})"
    groups, kinds = gap["failure_groups"], len(gap["by_kind"])
    model = f" in the predictions of {gap['model']}" if gap["model"] else ""
    found_by = f"{analyzer or 'The analyzer'} found " + (
        f"{groups} failure groups of {kinds} kinds{model}; groups can overlap."
        if groups
        else f"no failure{model}."
    )
    lines = ["", "### Gap analysis", "", f"{found}. {found_by}"]
    if groups:
        lines += ["", "| Failure kind | Groups | Samples affected |", "|---|---|---|"]
        lines += [
            f"| {_cell(row['kind'])} | {row['groups']} "
            f"| {'≥ ' if row['at_least'] else ''}{fmt(row['affected'])} |"
            for row in gap["by_kind"]
        ]
        ranking = f" ({gap['ranking']})" if gap["ranking"] else ""
        shown = len(gap["top"])
        listed = f"The top {shown} of {groups} failure groups" if groups > shown else "The failure groups"
        lines += [
            "",
            f"{listed} by the analyzer's rank{ranking}:",
            "",
            "| Rank | Kind | Group | Affected | Priority | Examples |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {fmt(row['rank'])} | {_cell(row['kind'])} | {_cell(row['group'] or 'the whole kind')} "
            f"| {fmt(row['affected'])} of {fmt(row['of'])} ({_pct(row['share'])}) "
            f"| {fmt(row['priority'])} | {_cell(', '.join(row['examples']))} |"
            for row in gap["top"]
        ]
    if gap["limitations"]:
        lines += ["", "Limitations: " + " ".join(_sentence(text) for text in gap["limitations"])]
    if gap["file"]:
        lines += ["", f"The whole report: {gap['file']}."]
    return lines


def _mining_lines(mining: Mapping[str, Any]) -> list[str]:
    policy = ", ".join(f"{name} {fmt(value)}" for name, value in mining["policy"].items())
    text = f"{fmt(mining['mined'])} data-pool samples mined by {mining['method'] or 'the mining method'}"
    text += f" ({policy})" if policy else ""
    if mining["query_samples"] is not None:
        text += f", searching from {fmt(mining['query_samples'])} failed tuning-set samples"
    similarity = mining["similarity"]
    if similarity:
        text += f"; similarity {fmt(similarity['min'])} to {fmt(similarity['max'])}"
    lines = ["", "### Mining", "", text + "."]
    if mining["by_kind"]:
        lines += [
            "",
            "| Failure kind | Failures routed to mining | Tuning-set samples searched from |",
            "|---|---|---|",
        ]
        lines += [
            f"| {_cell(row.get('kind'))} | {fmt(row.get('failures'))} | {fmt(row.get('query_samples'))} |"
            for row in mining["by_kind"]
        ]
    files = mining["files"]
    if files.get("samples"):
        lines += ["", f"The mined pool samples: {files['samples']}."]
    if files.get("selection"):
        lines += ["", f"Their ids and the failures they were mined for: {files['selection']}."]
    return lines


def _cell(value: Any) -> str:
    """``value`` as a Markdown table cell: ``n/a`` for None, a ``|`` escaped."""
    return fmt(value).replace("|", "\\|")


def _short(name: Any) -> str | None:
    """A component's name without its module (``pkg.module:Class`` -> ``Class``)."""
    return None if not name else str(name).rsplit(":", 1)[-1]


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _generation_lines(made: Mapping[str, Any]) -> list[str]:
    """The images of a plan that only makes images: how many passed, for which groups, and where they are."""
    tried = f" of {fmt(made['tried'])} tried" if made["tried"] is not None else ""
    images, rows = fmt(made["images"]), fmt(made["rows"])
    text = f"{images} synthetic images{tried} passed every check: {rows} training rows."
    lines = ["", "### Synthetic images", "", text]
    if made.get("reason"):
        lines += ["", f"Why there are none: {made['reason']}."]
    if made["by_group"]:
        lines += ["", "| Group | Images tried | Images kept |", "|---|---|---|"]
        lines += [
            f"| {_cell(one['group'])} | {fmt(one['tried'])} | {fmt(one['images'])} |"
            for one in made["by_group"]
        ]
        if sum(one["images"] for one in made["by_group"]) > made["images"]:
            lines += ["", "One image can show several groups, so it can count in more than one line."]
    if made.get("folder"):
        folder, table = made["folder"], made["annotations"]
        lines += ["", f"The images are in {folder}/, and {table} has a row for each caption."]
    return lines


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
    made = final.get("generated")
    if made:
        lines.append(
            f"- **Synthetic images:** {fmt(made['images'])} images of {', '.join(made['groups'])}"
            + (f"; in {made['folder']}/" if made.get("folder") else "")
        )
    files = final.get("files") or {}
    if files:
        lines.append(f"- **Files delivered:** {', '.join(sorted(files.values()))}")
    return lines


def _model_text(final: Mapping[str, Any] | None, case: str) -> str:
    if final is None:
        return "not chosen yet: the plan is running" if case == "running" else "none: the plan delivered none"
    if final.get("generated"):
        return "none: the plan only makes images"
    model = final["model"]
    size = model.get("size_bytes")  # none in a record older than v0.10
    made_from = final["checkpoints"].get("made_from")  # none in a record older than v0.13
    shown = {
        "round": final["checkpoints"]["delivered"],
        "a small copy of": _whose(made_from) if made_from else None,
        "teacher": model["teacher"],
        "size": f"{model_size(size)} ({size:,} bytes)" if isinstance(size, int) else None,
        "sha256": model["sha256"],
    }
    details = ", ".join(f"{name} {value}" for name, value in shown.items() if value is not None)
    return f"{model['file'] or 'no local file'}" + (f" ({details})" if details else "")


def _whose(round: str) -> str:
    return "the start checkpoint" if round == START else f"the model of {round}"


def model_size(size_bytes: int) -> str:
    """A model file's size in words for the model card and the report: megabytes (10^6 bytes) with one
    decimal, such as ``"812.3 MB"``."""
    return f"{size_bytes / 1_000_000:,.1f} MB"


__all__ = [
    "FINAL",
    "PAGE_FILE",
    "RECORD_FILE",
    "REPORT_FILE",
    "ROUNDS_SUMMARY",
    "RUNNING",
    "SCHEMA_VERSION",
    "STEP_MODELS_COUNTED",
    "build",
    "changes",
    "check",
    "copies",
    "costs",
    "first_screen",
    "kpi_change",
    "model_size",
    "render",
    "rounds",
    "rounds_summary",
    "summary_table",
    "total_tokens",
    "settings_text",
    "stop_case",
    "test_set",
    "trials",
]
