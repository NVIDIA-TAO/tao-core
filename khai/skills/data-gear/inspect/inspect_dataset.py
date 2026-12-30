# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Return structural evidence for the operator's choice of sample and group."""

import json
import re
from pathlib import PurePosixPath


def _fields(rows):
    if not rows:
        return {}, []
    fields = set(rows[0])
    for row in rows:
        fields.intersection_update(row)
    scalar, labels = {}, []
    for key in sorted(fields):
        if key in {"file_name", "sample_id", "image_id", "id", "right_file_name", "parent"}:
            continue
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", key):
            continue
        values = [r[key] for r in rows]
        if all(type(v) in (str, int) and str(v).strip() and len(str(v)) <= 512 for v in values):
            size = len(set(map(str, values)))
            if 1 < size < len(rows):
                scalar[key] = size
        elif (
            all(
                isinstance(v, list)
                and all(type(t) in (str, int) and str(t).strip() and len(str(t)) <= 512 for t in v)
                for v in values
            )
            and any(values)
            and key
            not in {
                "identity",
                "subject_id",
                "patient_id",
                "scene_id",
                "sequence_id",
                "video_id",
                "group_id",
            }
            and sum(map(len, values)) <= 2_000_000
            and len({str(t) for v in values for t in v}) <= 100_000
        ):
            labels.append(key)
    return scalar, labels


def inspect_dataset(archive, members, dataset, source, output):
    """Summarize structure without echoing filenames, identifiers, labels or captions."""
    fields, labels = _fields(dataset.rows)
    # A stereo partner or a raster companion cannot create a group of its own.
    primary = dataset.images
    if dataset.rows:
        primary = [r["file_name"] for r in dataset.rows]
        primary = [n if dataset.layout == "coco" and n in members else "images/" + n for n in primary]
    parents = {PurePosixPath(n).parent for n in primary}
    if len(parents) > 1 and all(p.parts for p in parents):
        fields["parent"] = len(parents)
    report = {
        "schema": "khai.dataset-inspection.v1",
        "dataset_sha256": source,
        "layout": dataset.layout,
        "next": dataset.route,
        "files": len(members),
        "images": len(dataset.images),
        "samples": len(primary),
        "rows": len(dataset.rows),
        "group_candidates": fields,
        "multilabel_candidates": labels if dataset.layout != "coco" else [],
        **dataset.statistics,
    }
    (output / "inspection.json").write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    # The live preview is limited to 4096 characters. Keep the full schema in the private artifact.
    report["group_candidates"] = dict(list(fields.items())[:12])
    report["multilabel_candidates"] = report["multilabel_candidates"][:12]
    report["more_fields"] = len(fields) > 12 or len(labels) > 12
    return report


if __name__ == "__main__":
    run(inspect_dataset)  # noqa: F821 - supplied by the card's reviewed dataset.py prelude
