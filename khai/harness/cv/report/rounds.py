# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rounds of a plan for its report: for each one its root causes, what was done about them, and what that
brought. A trial of a search for better training settings is a round too: it has the settings that it tried.
So is a small copy of the best model: it has its precision, and what was measured of its engine.

``round_record`` makes the record of a round from what its steps gave (``RoundParts``). ``RunRounds`` finds
these parts in a workflow run, by what the steps do (``khai.harness.cv.report.steps``).

Numbers are copied, counted or averaged, never judged. A record stays small: counts, the most frequent
confusions, and a few example queries for each failure group. A failure group (a failure with a ``slice``,
such as ``top outer type=shirt``) has the mean average precision of the queries that it failed, before and
after the round. The change of the score has a 95% range from a paired bootstrap over the queries, with a
fixed seed, so the same round always gives the same range.
"""

import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from khai.core.cv.vocab import ComponentId, Disposition, Operation, RoutingStatus
from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import RunState, StepState
from khai.harness.cv.formats import MODEL_USAGE
from khai.harness.cv.jobs import method_of
from khai.harness.cv.objects import row_count
from khai.harness.cv.plan.review import MAX_ROWS, REVIEW_NOTE, REVIEW_SKILL
from khai.harness.cv.report.steps import Tries, run_steps, settings_of, work_of
from khai.harness.cv.rules import (
    ACCUMULATE,
    JUDGE_PRECISION,
    KEEP_BEST,
    NEXT_PRECISION,
    OWN_STEP,
    PROPOSE,
    ROUTE,
)
from khai.harness.cv.targets import engine_numbers
from khai.harness.workflow.objects import ObjectStore, bare
from khai.harness.workflow.plans.earlier import taken_from
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR
from khai.harness.workflow.store import (
    FAILED_ROUND,
    FINAL,
    OPEN,
    RoundRecord,
    RunRecord,
    TryRecord,
    WorkflowStore,
)

TOP_CONFUSIONS = 5
EXAMPLES = 3  # example query ids of each failure group
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 1000, 0

ReadJson = Callable[[Mapping[str, str]], Any]


class Usage(Protocol):
    """What a plan has used of the planning model (``calls``, ``input_tokens``, ``output_tokens``): all of
    it, or with ``since`` and ``until`` (seconds since the epoch) only what it used in that window. Blocking.
    """

    def __call__(
        self, plan_id: str, *, since: float | None = None, until: float | None = None
    ) -> Mapping[str, int] | None: ...


@dataclass(frozen=True)
class RoundParts:
    """What the steps of one round gave. A part is empty, or None, when no step gave it.

    ``before``, ``after``: the evaluation of the model that the round started from, and of the one that it
    trained. ``gaps``: the gap analysis. ``choice``: how the round split its failures between mining and
    generating. ``selection``: the pool rows it mined. ``generated``: the rows it generated, and
    ``generation_seconds`` how long that took. ``own_groups``: the failure groups that a step of the site made
    rows for, and ``own_rows`` how many it made; None when it made none.
    ``training_rows``: the pool rows that were mined so far.
    ``trained_rows``, ``trained_synthetic``: the rows it trained on, and how many of them were generated.
    ``model``: the sha256 of the model that it trained, or of the small copy that it made.
    ``settings``: for a trial, the training settings that it tried by name; empty for those of the plan.
    ``copy``: for a small copy, its ``precision``, the model that it was ``made_from`` (sha256), what was
    ``measured`` of its engine and on which GPU (``measured_on``), and the targets that it ``misses``.
    ``kept``: whether its model is the best one so far. ``failed``: why it failed, when the work went on
    without it. ``check``: why the rounds ended with it (``cause``, ``reasons``). ``cost``: what it used.
    ``taken_from``: the earlier plans that had done all of its work, so that this plan did not do it again.
    ``review``: what an agent said before it mined: the most rows that it may take (``max_samples``; None: no
    limit), and why (``note``). None without such an agent.
    ``decisions``: those that an agent took in it.
    """

    number: int
    before: Mapping[str, Any] = field(default_factory=dict)
    after: Mapping[str, Any] = field(default_factory=dict)
    gaps: Mapping[str, Any] = field(default_factory=dict)
    choice: Mapping[str, Any] = field(default_factory=dict)
    selection: Mapping[str, Any] = field(default_factory=dict)
    generated: Mapping[str, Any] = field(default_factory=dict)
    generation_seconds: float | None = None
    own_groups: Sequence[str] = ()
    own_rows: int | None = None
    training_rows: int | None = None
    trained_rows: int | None = None
    trained_synthetic: int | None = None
    epochs: int | None = None
    settings: Mapping[str, Any] | None = None
    copy: Mapping[str, Any] | None = None
    model: str | None = None
    kept: bool | None = None
    failed: str | None = None
    check: Mapping[str, Any] = field(default_factory=dict)
    cost: Mapping[str, Any] = field(default_factory=dict)
    taken_from: Sequence[str] = ()
    review: Mapping[str, Any] | None = None
    decisions: Sequence[Mapping[str, Any]] = ()


# ---- one round ---------------------------------------------------------------------------------------------
def round_record(parts: RoundParts, read_json: ReadJson) -> dict[str, Any]:
    """The record of one round: ``root_causes``, ``action``, ``effect``, ``cost``, ``taken_from``, ``review``
    and ``decisions``. ``read_json`` reads a stored file, such as the results for each query."""
    before, after = _queries(parts.before, read_json), _queries(parts.after, read_json)
    failures = parts.gaps.get("failures", [])
    analysis = parts.gaps.get("gap_report") or {}
    provenance = parts.selection.get("provenance") or {}
    policy = provenance.get("policy") or {}
    seeds = provenance.get("query_sample_ids") or []
    similarities = _similarities(provenance.get("selection"), read_json)
    run = (parts.generated.get("provenance") or {}).get("run") or {}
    return {
        "iteration": parts.number,
        "root_causes": {
            "failures": [_failure(failure, before, after) for failure in failures],
            # With a threshold the analyzer counts other queries than those of its failure groups, which have
            # every query that failed.
            "failed_queries": analysis.get("bad_sample_count") if not analysis.get("threshold") else None,
            "analyzed_queries": parts.gaps.get("sample_count"),
            "failed_map": {"before": _mean_ap(seeds, before), "after": _mean_ap(seeds, after)},
            "grouped_queries": _grouped_count(failures),
            "top_confusions": _confusions(before),
        },
        "action": {
            "method": provenance.get("method"),
            "min_similarity": policy.get("min_similarity", policy.get("similarity_threshold")),
            "max_samples": policy.get("max_samples"),
            "top_k": policy.get("top_k"),
            "seeds": len(seeds),
            "selected": parts.selection.get("count"),
            "similarity": {"min": min(similarities), "max": max(similarities)} if similarities else None,
            "training_rows": parts.training_rows,
            "trained_rows": parts.trained_rows,
            "trained_synthetic": parts.trained_synthetic,
            "epochs": parts.epochs,
            "settings": None if parts.settings is None else dict(parts.settings),  # only of a trial
            # the steps that got failures (mine, generate, both or neither); None when the round had no choice
            "choice": parts.choice.get("actions"),
            "choice_share": parts.choice.get("share"),
            "choice_reason": parts.choice.get("reason"),
            "choice_causes": _generated_for(parts.choice.get("causes") or []),
            "generated": parts.generated.get("count"),
            # the failure groups that went to a step of the site, and the rows that it made for them
            "own_groups": list(parts.own_groups),
            "own_rows": parts.own_rows,
            # the generated images that the method's verifier judged, and the share that it confirmed
            "verifier_judged": run.get("verified"),
            "verifier_pass_rate": run.get("verifier_pass_rate"),
            "generation_seconds": parts.generation_seconds,
        },
        "effect": {
            "metric_before": dict(parts.before.get("metrics", {})),
            "metric_after": dict(parts.after.get("metrics", {})),
            "miss_at_1_before": _misses(before),
            "miss_at_1_after": _misses(after),
            "seeds_fixed": _fixed(seeds, after),
            "map_change": _map_change(before, after),
            "checkpoint": parts.model,
            "kept": parts.kept,
            "failed": parts.failed,
            "check": {"cause": parts.check.get("cause"), "reasons": parts.check.get("reasons", [])},
        },
        "copy": None if parts.copy is None else dict(parts.copy),  # only of a small copy
        "cost": dict(parts.cost),
        "taken_from": list(parts.taken_from),
        "review": None if parts.review is None else dict(parts.review),
        "decisions": [dict(decision) for decision in parts.decisions],
    }


def _failure(
    failure: Mapping[str, Any], before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """A failure of the gap analysis: its kind and counts. A group (``slice``) also has its id, its name, some
    example queries, and the mean AP of the queries that it failed, before and after the round."""
    entry = {"kind": failure["kind"], "failing": failure.get("affected_count"), "of": failure.get("support")}
    if failure.get("slice") is None:
        return entry
    ids = list(failure.get("sample_ids") or [])
    return {
        **entry,
        "id": failure.get("id"),
        "group": failure["slice"],
        "examples": ids[:EXAMPLES],
        "group_map": {"before": _mean_ap(ids, before), "after": _mean_ap(ids, after), "of": len(ids)},
    }


def _generated_for(causes: Sequence[Mapping[str, Any]]) -> list[str]:
    """The failure groups of the round that it generated for. A failure type that a vision model has named is
    one group, also when the images were made through several attribute groups
    (``cause_name`` has its name)."""
    return list(dict.fromkeys(cause.get("cause_name") or cause["name"] for cause in causes))


def _grouped_count(failures: Sequence[Mapping[str, Any]]) -> int | None:
    """How many queries are in a failure group, each counted once, when the groups tell."""
    groups = [failure for failure in failures if failure.get("slice") is not None]
    if len(groups) == 1:
        return groups[0]["affected_count"]
    grouped: set[str] = set()
    for group in groups:
        ids = set(group.get("sample_ids") or ())
        if len(ids) != group["affected_count"]:
            return None
        grouped.update(ids)
    return len(grouped)


def _queries(evaluation: Mapping[str, Any], read_json: ReadJson) -> list[dict[str, Any]] | None:
    """The results of an evaluation for each query; None when it has none, or they cannot be read."""
    reference = evaluation.get("predictions")
    if not reference:
        return None
    try:
        queries = read_json(reference)
    except (OSError, ValueError):
        return None
    return queries if isinstance(queries, list) else None


def _ap(queries: list[dict[str, Any]] | None) -> dict[str, float]:
    """The average precision by query id, of the queries that have one."""
    return {
        query["sample_id"]: float(query["average_precision"])
        for query in queries or ()
        if query.get("evaluable") and isinstance(query.get("average_precision"), (int, float))
    }


def _mean_ap(ids: Sequence[str], queries: list[dict[str, Any]] | None) -> float | None:
    by_id = _ap(queries)
    values = [by_id[one] for one in ids if one in by_id]
    return sum(values) / len(values) if values else None


def _map_change(
    before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    """The change of the mean AP over the queries that were scored both times, with half the width of its 95%
    range (a percentile bootstrap of the paired differences)."""
    first, second = _ap(before), _ap(after)
    differences = [second[one] - first[one] for one in first if one in second]
    if not differences:
        return None
    draw, count = random.Random(BOOTSTRAP_SEED), len(differences)
    means = sorted(sum(draw.choices(differences, k=count)) / count for _ in range(BOOTSTRAP_SAMPLES))
    low, high = means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    return {"change": sum(differences) / count, "ci95": (high - low) / 2, "of": count}


def _missed(query: Mapping[str, Any]) -> bool:
    return bool(query.get("evaluable")) and not query.get("recall_at_1")


def _misses(queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    if queries is None:
        return None
    evaluable = [query for query in queries if query.get("evaluable")]
    return {"missed": sum(map(_missed, evaluable)), "of": len(evaluable)}


def _confusions(queries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    pairs = Counter(
        (query.get("identity"), query.get("nearest_identity")) for query in queries or () if _missed(query)
    )
    return [
        {"identity": identity, "confused_with": nearest, "count": count}
        for (identity, nearest), count in pairs.most_common(TOP_CONFUSIONS)
    ]


def _fixed(seeds: Sequence[str], queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    if not seeds or queries is None:
        return None
    hit = {query["sample_id"] for query in queries if query.get("evaluable") and query.get("recall_at_1")}
    return {"fixed": sum(seed in hit for seed in seeds), "of": len(seeds)}


def _similarities(reference: Any, read_json: ReadJson) -> list[float]:
    if not reference:
        return []
    try:
        matches = read_json(reference).get("matches", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [match["similarity"] for match in matches if isinstance(match.get("similarity"), (int, float))]


def mined_by_kind(
    report: Mapping[str, Any] | None, routing: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """For each kind of failure that went to mining: how many failures, and from how many queries the search
    started. Empty without a gap analysis or a routing."""
    if not report or not routing:
        return []
    kinds = {failure["id"]: failure["kind"] for failure in report.get("failures", [])}
    counts: dict[str, dict[str, Any]] = {}
    for decision in routing.get("decisions", []):
        kind = kinds.get(decision["failure_id"])
        sent_to = (decision.get("component") or {}).get("component_id")
        if decision.get("disposition") != Disposition.PROPOSE or kind is None:
            continue
        if sent_to in (ComponentId.GENERATOR, OWN_STEP):
            continue
        entry = counts.setdefault(kind, {"failures": 0, "query_samples": set()})
        entry["failures"] += 1
        entry["query_samples"].update(decision.get("query_sample_ids", ()))
    return [
        {"kind": kind, "failures": entry["failures"], "query_samples": len(entry["query_samples"])}
        for kind, entry in sorted(counts.items())
    ]


# ---- the rounds of a workflow run --------------------------------------------------------------------------
class RunRounds:
    """The rounds of workflow runs, from what the engine has saved. ``objects``: where the files are.

    The record of a round that is over does not change any more, so it is made once and kept in memory: the
    bootstrap over many thousand queries takes a while."""

    def __init__(self, store: WorkflowStore, objects: ObjectStore, usage: Usage | None = None) -> None:
        self.store, self.objects, self.usage = store, objects, usage
        self._made: dict[tuple[str, int], dict[str, Any]] = {}

    def of(self, run: RunRecord) -> list[dict[str, Any]]:
        """One record for each round of the run that is over, in order. When the run stands still or has ended
        in the middle of a round, that round has a record too, with what was done in it. A round of a search
        that has trained nothing is no trial, and has none: there were no settings left to try, or the search
        ended first. A file without a loop has one round when it mines, trains or makes a small copy, and none
        when it only scores or analyses a model."""
        steps, tries = run_steps(self.store, run), self._tries(run)
        rounds, goes_on = self.store.rounds(run.run_id), run.state in (RunState.READY, RunState.RUNNING)
        if not rounds:
            whole = _Round(1, tries, steps, handed=run.handed)
            worked = any(map(whole.last, (Operation.MINE, Operation.TRAIN, Operation.QUANTIZE)))
            return [self._record(run, whole)] if worked else []
        records, searches = [], any(work_of(step) == PROPOSE for step in steps.values())
        for saved in rounds:
            its_tries = [one for one in tries if one.key.round == saved.round]
            found = _Round(saved.round, its_tries, steps, saved, run.handed)
            if searches and not found.has_trained:
                continue
            if saved.state != OPEN:
                key = (run.run_id, saved.round)
                if key not in self._made:
                    self._made[key] = self._record(run, found)
                records.append(self._made[key])
            elif not goes_on and any(one.outputs for one in its_tries):
                records.append(self._record(run, found))
        return records

    def methods(self, run: RunRecord) -> dict[str, dict[str, Any]]:
        """The methods that the Jobs of the run have used so far, by module, each with its settings."""
        steps, found = run_steps(self.store, run), {}
        for record in self._tries(run):
            job, given = steps[record.key.step].task.get("job") or {}, settings_of(record)
            if record.state in (StepState.WAITING, StepState.SKIPPED):
                continue
            for module in job.get("settings") or {}:
                name, names = method_of(job, module, given)
                params = {one: given[one] for one in names if given.get(one) is not None}
                found[module] = {"name": name, "params": params}
        return found

    def _tries(self, run: RunRecord) -> list[TryRecord]:
        """Every try but those of the test set."""
        return [one for one in self.store.tries(run.run_id) if one.part != FINAL]

    def _record(self, run: RunRecord, found: "_Round") -> dict[str, Any]:
        before = taken_from(self.store, run.plan_id, found.tries)
        parts = found.parts(self.objects)
        parts = replace(parts, taken_from=before, cost={**parts.cost, **self._spent(run.plan_id, found)})
        return round_record(parts, lambda one: self.objects.read_json(bare(one)))

    def _spent(self, plan_id: str, found: "_Round") -> dict[str, Any]:
        """The hours that the round took and what it used of the planning model: the calls tagged with the
        plan from the round's start to its end (None when nobody counts them). Both None while it goes on."""
        start, end = found.window
        ended = start is not None and end is not None
        return {
            "started_at": start,
            "ended_at": end,
            "wall_hours": (end - start) / SECONDS_PER_HOUR if ended else None,
            "planning_model": (
                dict(self.usage(plan_id, since=start, until=end) or {}) or None
                if ended and self.usage is not None
                else None
            ),
        }


class _Round(Tries):
    """The tries of one round. ``saved``: what the engine says of it; None in a file without a loop.
    ``handed``: what the gears before have handed on, by gear and name."""

    def __init__(
        self,
        number: int,
        tries: Sequence[TryRecord],
        steps: Mapping[str, LockedStep],
        saved: RoundRecord | None = None,
        handed: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__(tries, steps)
        self.number, self.handed = number, handed or {}
        self.stop = None if saved is None else (saved.stop or {}).get("reason")
        self.left_out = saved is not None and saved.state == FAILED_ROUND
        # when the round began and ended (None: not yet), in seconds since the epoch; without a loop, those of
        # its tries
        self.window = _window(tries) if saved is None else (saved.started_at, saved.ended_at)

    @property
    def has_trained(self) -> bool:
        """Whether a training of the round has at least begun."""
        return any(one.state is not StepState.WAITING for one in self.all(Operation.TRAIN))

    def parts(self, objects: ObjectStore) -> RoundParts:
        """What the steps of the round gave."""
        before, after = self._scores()
        trained, synthetic = self._trained(objects)
        train, generate = self.last(Operation.TRAIN), self.last(Operation.GENERATE)
        sent = (self.output(ROUTE, name) for name in ("to_mine", "to_generate", "to_own"))
        routing = next(filter(None, sent), {})
        if self.output(ROUTE, "status") == RoutingStatus.NEEDS_REVIEW:  # so the round has ended there
            routing = {}
        rows = self.output(ACCUMULATE, "rows") or {}
        # an analysis of the model that was trained at the end explains nothing of what the round did
        acts_on_gaps = any(work_of(one) in (ROUTE, Operation.MINE) for one in self._steps.values())
        return RoundParts(
            number=self.number,
            before=before,
            after=after,
            gaps=(self.output(Operation.ANALYZE, "gaps") or {}) if acts_on_gaps else {},
            choice=routing.get("choice") or {},
            selection=self._rows(Operation.MINE, "selection", "mined"),
            generated=self._rows(Operation.GENERATE, "rows", "generated"),
            generation_seconds=_seconds(generate),
            own_groups=self._own_groups(routing),
            own_rows=(self.given(ACCUMULATE, "own") or {}).get("count"),
            training_rows=(rows.get("selection") or {}).get("count"),
            trained_rows=trained,
            trained_synthetic=synthetic,
            epochs=settings_of(train).get("epochs"),
            settings=self._tried_settings(),
            copy=self._copy(),
            model=self._made().get("sha256"),
            kept=self.output(JUDGE_PRECISION, "fits")
            if self._copies()
            else self.output(KEEP_BEST, "accepted"),
            failed=self._failure(),
            check={"cause": self.stop, "reasons": self._to_review()},
            cost={
                "gpu_hours": self._gpu_seconds(before, after) / SECONDS_PER_HOUR,
                "step_model": self._step_model(),
            },
            review=self._review(),
        )

    def _own_groups(self, routing: Mapping[str, Any]) -> list[str]:
        """The failure groups that the router has sent to the step of the site."""
        sent = {
            one["failure_id"]
            for one in routing.get("decisions", ())
            if (one["component"] or {}).get("component_id") == OWN_STEP
        }
        failures = (self.output(Operation.ANALYZE, "gaps") or {}).get("failures", ())
        return [one["slice"] for one in failures if one["id"] in sent]

    def _review(self) -> dict[str, Any] | None:
        """What an agent said about the rows of the round, before it mined."""
        said = self.last(REVIEW_SKILL)
        return None if said is None else {name: said.outputs.get(name) for name in (MAX_ROWS, REVIEW_NOTE)}

    def _failure(self) -> str | None:
        """Why the work went on without the round, in the words of the steps that failed."""
        if not self.left_out:
            return None
        said = [one.error["message"] for one in self.tries if one.state is StepState.FAILED and one.error]
        return "; ".join(dict.fromkeys(said)) or "a step of it has failed"

    def _tried_settings(self) -> Mapping[str, Any] | None:
        """The training settings of a trial; None for a round that is none."""
        return (self.output(PROPOSE, "hyperparameters") or {}) if self.last(PROPOSE) else None

    def _made(self) -> Mapping[str, Any]:
        """The model that the round has trained, or the small copy that it has made; empty without one."""
        made = self.output(Operation.TRAIN, "checkpoint") or self.output(Operation.QUANTIZE, "checkpoint")
        return made or {}

    def _copies(self) -> bool:
        """Whether the round makes a small copy of a model."""
        return bool(self.all(Operation.QUANTIZE) or self.last(NEXT_PRECISION))

    def _copy(self) -> dict[str, Any] | None:
        """What the small copy of the round is; None for a round that makes none."""
        if not self._copies():
            return None
        made = next(reversed(self.all(Operation.QUANTIZE)), None)
        source = ((made.request or {}).get("inputs") or {}).get("checkpoint") if made else None
        measurement = self.output(Operation.MEASURE, "measurement") or {}
        judged = ((self.output(JUDGE_PRECISION, "tried") or {}).get("copies") or [None])[-1]
        return {
            "precision": self.output(NEXT_PRECISION, "precision") or settings_of(made).get("precision"),
            "made_from": None if source is None else source["sha256"],
            "measured": engine_numbers(measurement),
            "measured_on": (measurement.get("target") or {}).get("measured_on"),
            "misses": None if judged is None else list(judged["misses"]),
        }

    def _handed_scores(self) -> list[Mapping[str, Any]]:
        """The scores of the models that the gears before have handed on."""
        values = [value for gear in self.handed.values() for value in gear.values()]
        return [one for one in values if isinstance(one, Mapping) and one.keys() >= {"metrics", "checkpoint"}]

    def _scores(self) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """The evaluation of the model that the round started from (a trial: of the best model so far, a small
        copy: of the model that it was made from), and of the one that it made."""
        if self.last(KEEP_BEST) is not None:  # it has compared them, and they can even be the same model
            return self.given(KEEP_BEST, "best"), self.given(KEEP_BEST, "candidate")
        model, copy = self._made().get("sha256"), self._copy()
        scored = [(one.outputs or {}).get("evaluation") for one in self.all(Operation.EVALUATE)]
        read = [self.given(Operation.ANALYZE, "evaluation"), self.given(Operation.MINE, "best")]
        if copy is not None:
            read = [one for one in self._handed_scores() if one["checkpoint"]["sha256"] == copy["made_from"]]
        found = [one for one in (*read, *scored) if one]
        its_own = [one["checkpoint"]["sha256"] == model for one in found]
        before = next((one for one, own in zip(found, its_own) if not own), {})
        return before, next((one for one, own in zip(found, its_own) if own), {})

    def _trained(self, objects: ObjectStore) -> tuple[int | None, int | None]:
        """How many rows the round trained on, and how many of them were generated."""
        if self.last(Operation.TRAIN) is None:
            return None, None
        training = self.given(Operation.TRAIN, "training")
        if training is not None:
            return row_count(bare(training), objects), 0
        rows = self.given(Operation.TRAIN, "rows") or {}
        generated = sum(one["count"] for one in rows.get("generated") or ())
        return (rows.get("selection") or {}).get("count", 0) + generated, generated

    def _rows(self, work: str, output: str, added_as: str) -> Mapping[str, Any]:
        """The rows that the round added to its training, or else those that a step made. No rows when the
        step had nothing to do; empty when the round has no such step."""
        made = self.given(ACCUMULATE, added_as) or self.output(work, output)
        skipped = any(one.state is StepState.SKIPPED for one in self.all(work))
        return made or ({"count": 0} if skipped else {})

    def _to_review(self) -> list[str]:
        """The kinds of failure that the router had no rule for, in words."""
        if self.output(ROUTE, "status") != RoutingStatus.NEEDS_REVIEW:
            return []
        rules, report = settings_of(self.last(ROUTE)), self.given(ROUTE, "gaps")
        found = {failure["kind"] for failure in report["failures"]} - set(rules["kinds"])
        wanted = found if rules.get("only_kinds") is None else found & set(rules["only_kinds"])
        return [f"no rule for the failures of the kind {kind}" for kind in sorted(wanted)]

    def _step_model(self) -> dict[str, Any] | None:
        """What the steps of the round used of the models that they call themselves, such as the VLM of the
        gap analysis: their outputs in the format ``khai.model-usage`` added up, also for each failure group.
        A try that an earlier plan did costs nothing here. None when no step of the round says it."""
        said = [
            one.outputs[name]
            for one in self.tries
            if one.outputs and one.reused_from is None
            for name, rule in self._steps[one.key.step].outputs.items()
            if rule.get("format") == MODEL_USAGE and one.outputs.get(name)
        ]
        return added_usage(said) if said else None

    def _gpu_seconds(self, before: Mapping[str, Any], after: Mapping[str, Any]) -> float:
        """The GPU time of the round. The score of the model that it started from is no part of it."""
        scores_start = {
            one.key.step
            for one in self.all(Operation.EVALUATE)
            if before != after and before and (one.outputs or {}).get("evaluation") == before
        }
        return sum(one.gpu_seconds for one in self.tries if one.key.step not in scores_start)


USAGE_FIELDS = ("calls", "input_tokens", "output_tokens")


def added_usage(usages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Usages (``khai.model-usage``) added up, also for each failure group of any of them."""
    total: dict[str, Any] = dict.fromkeys(USAGE_FIELDS, 0)
    groups: dict[str, dict[str, int]] = {}
    for usage in usages:
        for name in USAGE_FIELDS:
            total[name] += usage.get(name) or 0
        for group, row in (usage.get("by_group") or {}).items():
            mine = groups.setdefault(group, dict.fromkeys(USAGE_FIELDS, 0))
            for name in USAGE_FIELDS:
                mine[name] += row.get(name) or 0
    return {**total, "by_group": dict(sorted(groups.items()))}


def _window(tries: Sequence[TryRecord]) -> tuple[float | None, float | None]:
    """When the first of ``tries`` began and the last ended; the end is None while one goes on."""
    began = [one.started_at for one in tries if one.started_at is not None]
    ended = [one.ended_at for one in tries if one.ended_at is not None]
    going = any(one.started_at is not None and one.ended_at is None for one in tries)
    return (min(began) if began else None, None if going or not ended else max(ended))


def _seconds(record: TryRecord | None) -> float | None:
    """How long a try took; None when it took over the result of an earlier one."""
    if record is None or record.reused_from or record.started_at is None or record.ended_at is None:
        return None
    return record.ended_at - record.started_at


__all__ = [
    "USAGE_FIELDS",
    "ReadJson",
    "RoundParts",
    "RunRounds",
    "Usage",
    "added_usage",
    "mined_by_kind",
    "round_record",
]
