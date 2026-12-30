#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The failures of a DEFT round in numbers, for whoever decides how many rows the round may mine.

    python3 failures.py GAPS ROUTING [BEST] [--objects FOLDER]

Each argument is a JSON file: GAPS the gap analysis, ROUTING what the router sends to mining, and BEST the
evaluation of the best model (or a result of keep-best). They name more files, each with the path where it is.
With --objects these are looked up in FOLDER instead, by their SHA-256: the folder cas/ of deft.py, say.

Prints one JSON object. SKILL.md says what its fields mean. A field is null when the files do not tell it.
Needs nothing but Python.
"""

import argparse
import json
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

ROWS_PER_QUERY = (4, 8, 12)  # what the table in SKILL.md chooses from
LEAST, MOST = 500, 20_000  # the limits of max_samples on the step card
LARGEST = 3  # how many groups are named


def summary(
    gaps: Mapping[str, Any], routing: Mapping[str, Any], best: Mapping[str, Any], objects: Path | None = None
) -> dict[str, Any]:
    """The numbers of one round. ``objects``: see ``--objects``."""
    names = {one["id"]: one.get("slice") or one["kind"] for one in gaps.get("failures", ())}
    groups = {
        one["failure_id"]: set(one["query_sample_ids"])
        for one in routing.get("decisions", ())
        if str((one.get("component") or {}).get("component_id")).startswith("mine.")
    }
    to_mine = set().union(*groups.values())
    largest = sorted(groups.items(), key=lambda one: len(one[1]), reverse=True)[:LARGEST]
    ledger = named_file((gaps.get("provenance") or {}).get("ledger"), objects) or {}
    limits = {str(rows): limit(rows * len(to_mine)) for rows in ROWS_PER_QUERY}
    return {
        "queries": gaps.get("sample_count"),
        "failed": (gaps.get("gap_report") or {}).get("bad_sample_count"),
        "to_mine": len(to_mine),
        "groups": len(groups),
        "largest_groups": [
            {"name": names.get(id, id), "failed": len(queries), "share": share(queries, to_mine)}
            for id, queries in largest
        ],
        "largest_share": share(set().union(*(queries for _, queries in largest)), to_mine),
        "near_misses": near_misses(to_mine, named_file(best.get("predictions"), objects)),
        "rounds": [
            {"round": one["round"], "failed": one.get("failed_queries"), "pool_used": one.get("pool_used")}
            for one in ledger.get("rounds", ())
        ],
        "max_samples": limits if to_mine else None,
    }


def named_file(reference: Any, objects: Path | None) -> Any:
    """The JSON value in a file that an input names; None when it names none, or none that can be read."""
    if not isinstance(reference, Mapping):
        return None
    place = Path(str(reference["uri"]).removeprefix("file://"))
    try:
        return json.loads((objects / reference["sha256"] if objects else place).read_bytes())
    except (OSError, ValueError):
        return None


def share(some: Collection[str], every: Collection[str]) -> float | None:
    """What part ``some`` are of ``every`` one."""
    return round(len(some) / len(every), 2) if every else None


def near_misses(queries: Collection[str], predictions: Any) -> float | None:
    """The part of the failed ``queries`` with a right answer among their first five."""
    if not isinstance(predictions, list):
        return None
    judged = [one for one in predictions if one["sample_id"] in queries and "recall_at_5" in one]
    return share([one for one in judged if one["recall_at_5"]], judged)


def limit(rows: int) -> int:
    """A number of rows to the nearest hundred, within the limits of the step."""
    return min(max(round(rows, -2), LEAST), MOST)


def main(arguments: Sequence[str]) -> int:
    """Print the numbers of the round whose files the ``arguments`` name."""
    parser = argparse.ArgumentParser(description="The failures of a DEFT round in numbers")
    parser.add_argument("gaps", type=Path, help="the gap analysis")
    parser.add_argument("routing", type=Path, help="what the router sends to mining")
    parser.add_argument("best", type=Path, nargs="?", help="the evaluation of the best model")
    parser.add_argument("--objects", type=Path, help="the folder with the named files, by their SHA-256")
    given = parser.parse_args(arguments)
    gaps, routing = json.loads(given.gaps.read_bytes()), json.loads(given.routing.read_bytes())
    best = json.loads(given.best.read_bytes()) if given.best else {}
    found = summary(gaps, routing, best.get("evaluation", best), given.objects)
    print(json.dumps(found, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
