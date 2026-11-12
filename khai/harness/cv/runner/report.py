# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DEFT loop's history, one record per iteration: root causes, the action taken, its effect.

Built from a finished run's step results (``Runner.result``) by step id: ``baseline``, and per
iteration ``N`` the steps ``i<N>_evaluate``, ``i<N>_gap``, ``i<N>_select``, ``i<N>_train_accumulate``,
``i<N>_train``, ``i<N>_best`` and ``i<N>_check``. Numbers are copied or counted, never judged; the
records are bounded (counts and the top confusions, no sample id lists).
"""

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

TOP_CONFUSIONS = 5
_ITERATION = re.compile(r"^i(\d+)_")

ReadJson = Callable[[Mapping[str, str]], Any]


def iteration_records(
    results: Mapping[str, Any], read_json: ReadJson, decisions: Sequence[Mapping[str, Any]] = ()
) -> list[dict[str, Any]]:
    """One record per iteration of the run: ``root_causes``, ``action``, ``effect`` and the gear
    ``decisions`` answered in it (matched by their step's ``i<N>_`` prefix); decisions outside an
    iteration (e.g. the baseline's) come first, as iteration 0.
    """
    iterations = sorted({int(m.group(1)) for key in results if (m := _ITERATION.match(key))})
    records = [_record(n, results, read_json, decisions) for n in iterations]
    outside = [dict(d) for d in decisions if not _ITERATION.match(str(d.get("step", "")))]
    return [{"iteration": 0, "decisions": outside}, *records] if outside else records


def _record(
    n: int, results: Mapping[str, Any], read_json: ReadJson, decisions: Sequence[Mapping[str, Any]]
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
    provenance = step("select").get("provenance") or {}
    seeds = provenance.get("query_sample_ids") or []
    similarities = _similarities(provenance.get("selection"), read_json)
    check = step("check")
    return {
        "iteration": n,
        "root_causes": {
            "failures": [
                {"kind": f["kind"], "failing": f.get("affected_count"), "of": f.get("support")}
                for f in step("gap").get("failures", [])
                if f.get("slice") is None
            ],
            "top_confusions": _confusions(queries_before),
        },
        "action": {
            "method": provenance.get("method"),
            "min_similarity": (provenance.get("policy") or {}).get("min_similarity"),
            "max_samples": (provenance.get("policy") or {}).get("max_samples"),
            "seeds": len(seeds),
            "selected": step("select").get("count"),
            "similarity": (
                {"min": min(similarities), "max": max(similarities)} if similarities else None
            ),
            "training_rows": step("train_accumulate").get("count"),
            "epochs": (step("train").get("provenance") or {}).get("epochs"),
        },
        "effect": {
            "metric_before": dict(before.get("metrics", {})),
            "metric_after": dict(after.get("metrics", {})),
            "miss_at_1_before": _misses(queries_before),
            "miss_at_1_after": _misses(queries_after),
            "seeds_fixed": _fixed(seeds, queries_after),
            "kept": step("best").get("accepted"),
            "check": {"cause": check.get("cause"), "reasons": check.get("reasons", [])},
        },
        "decisions": [dict(d) for d in decisions if str(d.get("step", "")).startswith(f"i{n}_")],
    }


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


def round_table(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """The records as Markdown table lines: Root causes -> Actions -> Metric."""
    lines = [
        "| Iteration | Root causes | Actions | Metric (before -> after) | Kept |",
        "|---|---|---|---|---|",
    ]
    for record in records:
        if "root_causes" not in record:
            continue
        causes, action, effect = record["root_causes"], record["action"], record["effect"]
        failing = "; ".join(f"{f['kind']} {f['failing']}/{f['of']}" for f in causes["failures"])
        confused = ", ".join(
            f"{c['identity']} -> {c['confused_with']} x{c['count']}" for c in causes["top_confusions"]
        )
        similarity = action["similarity"]
        acted = (
            f"{action['method']}: {action['seeds']} seeds, {action['selected']} selected"
            f" (min_similarity {action['min_similarity']}, max {action['max_samples']}"
            + (f", similarity {similarity['min']:.3f}..{similarity['max']:.3f}" if similarity else "")
            + f"), {action['training_rows']} training rows, {action['epochs']} epochs"
        )
        metrics = ", ".join(
            f"{name} {value:.4f} -> {effect['metric_after'].get(name, float('nan')):.4f}"
            for name, value in sorted(effect["metric_before"].items())
        )
        miss_b, miss_a, fixed = (
            effect["miss_at_1_before"],
            effect["miss_at_1_after"],
            effect["seeds_fixed"],
        )
        if miss_b and miss_a:
            metrics += f"; miss@1 {miss_b['missed']}/{miss_b['of']} -> {miss_a['missed']}/{miss_a['of']}"
        if fixed:
            metrics += f"; seeds fixed {fixed['fixed']}/{fixed['of']}"
        cause = " ".join(filter(None, [failing, f"(top confusions: {confused})" if confused else ""]))
        lines.append(
            f"| {record['iteration']} | {cause or '-'} | {acted} | {metrics or '-'} | {effect['kept']} |"
        )
    return lines
