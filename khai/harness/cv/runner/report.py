# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT loop's history, one record per iteration: root causes, the action taken, its effect.

Built from a finished run's step results (``Runner.result``) by step id: ``baseline``, and per
iteration ``N`` the steps ``i<N>_evaluate``, ``i<N>_gap``, ``i<N>_route`` (how the round split its
failures between mining and generating), ``i<N>_select``, ``i<N>_generate``, ``i<N>_train_accumulate``,
``i<N>_train``, ``i<N>_best`` and ``i<N>_check``. Numbers are copied, counted or averaged, never
judged; the records are bounded (counts, the top confusions, a few example query ids per failure group).
A round's training set is counted from its train result: ``trained_sample_ids`` (the pool rows and the
synthetic rows it trained on) and the synthetic sets its provenance lists (``generated``). What its generate
step's run did comes from that result's ``provenance.run`` (``zimage_t2i_v2``: the images its verifier judged
and the share it confirmed) and how long the step took from the caller (``generation``).

A failure group (a gap analysis failure with a ``slice``, e.g. Astra's ``top outer type=shirt``) carries
the mean average precision of the queries it failed, before and after the iteration, and the KPI change
carries a 95% range from a paired bootstrap over the evaluable queries (fixed seed, so it is reproducible).
"""

import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

TOP_CONFUSIONS = 5
EXAMPLES = 3  # example query ids per failure group
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 1000, 0
_ITERATION = re.compile(r"^i(\d+)_")

ReadJson = Callable[[Mapping[str, str]], Any]


def iteration_records(
    results: Mapping[str, Any],
    read_json: ReadJson,
    decisions: Sequence[Mapping[str, Any]] = (),
    usage: Mapping[str, float] | None = None,
    execution: Mapping[str, float | None] | None = None,
    generation: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """One record per iteration of the run: ``root_causes``, ``action``, ``effect``, ``cost`` (its steps'
    ``gpu_seconds``, wall time x GPUs, from ``usage`` by step id, and their ``execution_seconds``, the
    time their GPU Jobs ran as the plan's budget counts it, from ``execution`` by step id; see ``_cost``)
    and the gear ``decisions`` answered in it (matched by their step's ``i<N>_`` prefix); decisions
    outside an iteration (e.g. the baseline's) come first, as iteration 0. ``generation`` gives how long
    each iteration's generate step took, its wall seconds by ``i<N>_generate`` (the action's
    ``generation_seconds``).
    """
    iterations = sorted({int(m.group(1)) for key in results if (m := _ITERATION.match(key))})
    seconds = generation or {}
    records = [
        {
            **_record(n, results, read_json, decisions, seconds.get(f"i{n}_generate")),
            "cost": _cost(n, usage, execution),
        }
        for n in iterations
    ]
    outside = [dict(d) for d in decisions if not _ITERATION.match(str(d.get("step", "")))]
    return [{"iteration": 0, "decisions": outside}, *records] if outside else records


def _record(
    n: int,
    results: Mapping[str, Any],
    read_json: ReadJson,
    decisions: Sequence[Mapping[str, Any]],
    generation_seconds: float | None = None,
) -> dict[str, Any]:
    def step(name: str) -> Mapping[str, Any]:
        return results.get(f"i{n}_{name}") or {}

    if n == 1:
        before = results.get("baseline") or {}
    else:
        before = (results.get(f"i{n - 1}_best") or {}).get("evaluation") or {}
    after = step("evaluate")
    queries_before = _queries(before, read_json)
    queries_after = _queries(after, read_json)
    gap = step("gap")
    analysis = gap.get("gap_report") or {}
    failures = gap.get("failures", [])
    choice = step("route").get("choice") or {}
    provenance = step("select").get("provenance") or {}
    seeds = provenance.get("query_sample_ids") or []
    similarities = _similarities(provenance.get("selection"), read_json)
    train = step("train")
    trained = train.get("trained_sample_ids")
    synthetic = (train.get("provenance") or {}).get("generated") or ()
    made = step("generate")
    run = (made.get("provenance") or {}).get("run") or {}
    check = step("check")
    return {
        "iteration": n,
        "root_causes": {
            "failures": [_failure(f, queries_before, queries_after) for f in failures],
            # A nonzero hardness threshold counts a different population from the analyzer's
            # failure groups, which include every positive observation.
            "failed_queries": analysis.get("bad_sample_count") if not analysis.get("threshold") else None,
            "analyzed_queries": gap.get("sample_count"),
            "failed_map": {
                "before": _mean_ap(seeds, queries_before),
                "after": _mean_ap(seeds, queries_after),
            },
            "grouped_queries": _grouped_count(failures),
            "top_confusions": _confusions(queries_before),
        },
        "action": {
            "method": provenance.get("method"),
            "min_similarity": (provenance.get("policy") or {}).get("min_similarity"),
            "max_samples": (provenance.get("policy") or {}).get("max_samples"),
            "top_k": (provenance.get("policy") or {}).get("top_k"),
            "seeds": len(seeds),
            "selected": step("select").get("count"),
            "similarity": ({"min": min(similarities), "max": max(similarities)} if similarities else None),
            "training_rows": step("train_accumulate").get("count"),
            # what the train Job read: every pool row mined so far and every synthetic row generated so far
            "trained_rows": len(trained) if trained is not None else None,
            "trained_synthetic": sum(part.get("count") or 0 for part in synthetic) if train else None,
            "epochs": (train.get("provenance") or {}).get("epochs"),
            # the steps the round's router sent failures to (mine, generate, both or neither; a route result
            # from before they could both run named one ``action``); None without a router
            "choice": choice.get("actions", [choice["action"]] if "action" in choice else None),
            "choice_share": choice.get("share"),
            "choice_reason": choice.get("reason"),
            "choice_causes": [cause["name"] for cause in choice.get("causes") or []],
            "generated": made.get("count"),
            # the generated images the verifier judged and the share it confirmed (None: no run, or a method
            # without a verifier) and the generate step's wall seconds (None without a generate step)
            "verifier_judged": run.get("verified"),
            "verifier_pass_rate": run.get("verifier_pass_rate"),
            "generation_seconds": generation_seconds if made else None,
        },
        "effect": {
            "metric_before": dict(before.get("metrics", {})),
            "metric_after": dict(after.get("metrics", {})),
            "miss_at_1_before": _misses(queries_before),
            "miss_at_1_after": _misses(queries_after),
            "seeds_fixed": _fixed(seeds, queries_after),
            "map_change": _map_change(queries_before, queries_after),
            "kept": step("best").get("accepted"),
            "check": {"cause": check.get("cause"), "reasons": check.get("reasons", [])},
        },
        "decisions": [dict(d) for d in decisions if str(d.get("step", "")).startswith(f"i{n}_")],
    }


def _failure(
    failure: Mapping[str, Any], before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """A gap analysis failure: its kind and counts; a group's (``slice``) also its id, label, a few
    example query ids and the mean AP of the queries it failed, before and after the iteration."""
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


def _grouped_count(failures: Sequence[Mapping[str, Any]]) -> int | None:
    """Size of the union of failure groups, when their counts and IDs determine it."""
    groups = [f for f in failures if f.get("slice") is not None]
    if len(groups) == 1:
        return groups[0]["affected_count"]
    grouped = set()
    for group in groups:
        ids = set(group.get("sample_ids") or ())
        if len(ids) != group["affected_count"]:
            return None
        grouped.update(ids)
    return len(grouped)


def _ap(queries: list[dict[str, Any]] | None) -> dict[str, float]:
    """Average precision by query id, of the evaluable queries that report one."""
    return {
        q["sample_id"]: float(q["average_precision"])
        for q in queries or ()
        if q.get("evaluable") and isinstance(q.get("average_precision"), (int, float))
    }


def _mean_ap(ids: Sequence[str], queries: list[dict[str, Any]] | None) -> float | None:
    by_id = _ap(queries)
    values = [by_id[i] for i in ids if i in by_id]
    return sum(values) / len(values) if values else None


def _map_change(
    before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    """The mean AP change over the queries evaluated both times, with the half-width of its 95% range
    (percentile bootstrap of the paired differences)."""
    first, second = _ap(before), _ap(after)
    diffs = [second[i] - first[i] for i in first if i in second]
    if not diffs:
        return None
    draw = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(draw.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(BOOTSTRAP_SAMPLES))
    low, high = means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    return {"change": sum(diffs) / len(diffs), "ci95": (high - low) / 2, "of": len(diffs)}


def _cost(
    n: int, usage: Mapping[str, float] | None, execution: Mapping[str, float | None] | None
) -> dict[str, float | None]:
    """Iteration ``n``'s GPU-seconds and execution seconds, each the sum over its ``i<n>_`` steps; None
    without its mapping, or when one of its steps is unknown (None)."""
    return {"gpu_seconds": _steps_total(n, usage), "execution_seconds": _steps_total(n, execution)}


def _steps_total(n: int, by_step: Mapping[str, float | None] | None) -> float | None:
    if by_step is None:
        return None
    seconds = [value for step, value in by_step.items() if step.startswith(f"i{n}_")]
    return None if any(value is None for value in seconds) else sum(seconds)


def _queries(evaluation: Mapping[str, Any], read_json: ReadJson) -> list[dict[str, Any]] | None:
    """The evaluation's per-query list, or None when it has none or it cannot be read."""
    reference = evaluation.get("predictions")
    if not reference:
        return None
    try:
        queries = read_json(reference)
    except (OSError, ValueError):
        return None
    return queries if isinstance(queries, list) else None


def _missed(query: Mapping[str, Any]) -> bool:
    return bool(query.get("evaluable")) and not query.get("recall_at_1")


def _misses(queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    if queries is None:
        return None
    evaluable = [q for q in queries if q.get("evaluable")]
    return {"missed": sum(map(_missed, evaluable)), "of": len(evaluable)}


def _confusions(queries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    pairs = Counter((q.get("identity"), q.get("nearest_identity")) for q in queries or () if _missed(q))
    return [
        {"identity": identity, "confused_with": nearest, "count": count}
        for (identity, nearest), count in pairs.most_common(TOP_CONFUSIONS)
    ]


def _fixed(seeds: Sequence[str], queries: list[dict[str, Any]] | None) -> dict[str, int] | None:
    if not seeds or queries is None:
        return None
    hit = {q["sample_id"] for q in queries if q.get("evaluable") and q.get("recall_at_1")}
    return {"fixed": sum(seed in hit for seed in seeds), "of": len(seeds)}


def _similarities(reference: Any, read_json: ReadJson) -> list[float]:
    if not reference:
        return []
    try:
        matches = read_json(reference).get("matches", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [m["similarity"] for m in matches if isinstance(m.get("similarity"), (int, float))]
