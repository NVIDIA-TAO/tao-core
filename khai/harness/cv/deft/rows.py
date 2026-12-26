# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows that a DEFT round trains on: every row mined or generated so far, not only this round's.

A round mines only rows that no earlier round took, so each round's selection holds new rows of the pool. The
joined selection has the rows of all rounds in order. It is a khai ``Selection`` of the same pool, so the
training checks it like a mined one: every row must be an unchanged row of the pool.
"""

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import ArtifactSchema
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.workflow.objects import ObjectStore

MANIFEST_NAME = "training-samples.jsonl"


def joined_selection(
    previous: Mapping[str, Any] | None, current: Mapping[str, Any], store: ObjectStore, folder: Path
) -> dict[str, Any]:
    """The rows of ``previous`` (the joined selection of the rounds before, None in the first) and then those
    of ``current``. ``folder``: for the file with the rows, before it is stored. ``ValueError`` when the two
    name different pools or share a row, which mining never lets happen."""
    if previous is None or not previous["count"]:
        return {**current, "provenance": {**current["provenance"], "iterations": 1}}
    if previous["pool"]["sha256"] != current["pool"]["sha256"]:
        raise ValueError("Accumulated selections must come from one mining pool")
    ids = list(previous["sample_ids"]) + list(current["sample_ids"])
    if len(set(ids)) != len(ids):
        raise ValueError("This iteration's selection repeats a sample already selected")
    manifest = folder / MANIFEST_NAME
    with manifest.open("w") as output:
        for part in (previous, current):
            text = store.path(part["training_manifest"]).read_text()
            output.write(text if not text or text.endswith("\n") else text + "\n")
    return {
        "schema_version": current["schema_version"],
        "count": len(ids),
        "sample_ids": ids,
        "pool": current["pool"],
        "training_manifest": store.put_file(manifest, ArtifactSchema.TRAINING_SAMPLES),
        "provenance": {
            **current["provenance"],
            "iterations": previous["provenance"].get("iterations", 1) + 1,
            "previous_count": previous["count"],
        },
    }


def empty_selection(pool: Mapping[str, Any], store: ObjectStore) -> dict[str, Any]:
    """No row of ``pool``: a training on generated rows alone needs one, because its request always names the
    pool and a selection."""
    return {
        "schema_version": SCHEMA_VERSION,
        "count": 0,
        "sample_ids": [],
        "pool": dict(pool),
        "training_manifest": store.put_stream(BytesIO(b""), ArtifactSchema.TRAINING_SAMPLES),
        "provenance": {"reason": "no round has mined a row"},
    }


def row_count(dataset: Mapping[str, Any], store: ObjectStore) -> int:
    """How many rows a frozen data set has."""
    bundle = store.read_json(dataset)
    with store.path(bundle["files"][bundle["manifest"]]).open() as rows:
        return sum(1 for row in rows if row.strip())


__all__ = ["empty_selection", "joined_selection", "row_count"]
