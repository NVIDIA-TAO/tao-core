#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make new training images for the failures that ``route`` has sent to this step.

The step card (``skill.yaml``) starts this program in the image of the step. It needs only Python and what
``edit`` needs, and nothing of KHAI: KHAI gives it files, and reads the files that it writes.
"""

import argparse
import json
from pathlib import Path

OWN = "site.own"  # the name of the third path in the routing
MADE_WITH = "the stand-in of the example, which only copies an image and adds a mark to its file"


def edit(image: bytes, group: str, number: int) -> bytes:
    """A new image for ``group``, made from ``image``. PUT YOUR METHOD HERE, and its name in ``MADE_WITH``."""
    return image + f"\nedited for {group}, number {number}".encode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Make new training images for some groups of failures.")
    for name in ("routing", "gaps", "pool", "files", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    given = parser.parse_args()

    # 1. Which groups of failures are ours?
    decisions = json.loads(given.routing.read_text())["decisions"]
    ours = {one["failure_id"] for one in decisions if (one["component"] or {}).get("component_id") == OWN}
    failures = json.loads(given.gaps.read_text())["failures"]
    groups = [one["slice"] for one in failures if one["id"] in ours]

    # 2. The images of the pool. Never start from an image of the proxy set: it would leak into the training.
    pool = json.loads(given.pool.read_text())
    lines = (given.files / pool["files"][pool["manifest"]]["sha256"]).read_text().splitlines()
    sources = [json.loads(line) for line in lines if line.strip()]

    # 3. Make the images, and one row for each.
    (given.out / "images").mkdir(parents=True, exist_ok=True)
    rows, made = [], {}
    for place, group in enumerate(groups):
        for number in range(min(given.count, len(sources))):
            source, name = sources[number], f"edit-r{given.round}-g{place}-{number}"
            image = given.files / pool["files"][f"images/{source['file_name']}"]["sha256"]
            ending = Path(source["file_name"]).suffix
            (given.out / "images" / f"{name}{ending}").write_bytes(edit(image.read_bytes(), group, number))
            rows.append({**source, "sample_id": name, "file_name": f"{name}{ending}"})
            made[group] = made.get(group, 0) + 1
    (given.out / "annotations.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in rows))

    # 4. A data set in KHAI's form. KHAI stores each file that is named by its path.
    names = ["annotations.jsonl", *(f"images/{row['file_name']}" for row in rows)]
    files = {name: {"path": name, "schema": "dataset-file"} for name in names}
    dataset = {"schema_version": 1, "role": "training", "format": pool["format"]}
    dataset |= {"manifest": "annotations.jsonl", "files": files}
    (given.out / "dataset.json").write_text(json.dumps(dataset))
    result = {
        "schema_version": 1,
        "count": len(rows),
        "sample_ids": [row["sample_id"] for row in rows],
        "dataset": {"path": "dataset.json", "schema": "khai.dataset.v1"} if rows else None,
        "provenance": {"made_with": MADE_WITH, "groups": groups},
    }
    (given.out / "rows.json").write_text(json.dumps(result))
    (given.out / "report.json").write_text(json.dumps({"images": made, "made_with": MADE_WITH}))
    print(f"Made {len(rows)} images for {len(groups)} groups")


if __name__ == "__main__":
    main()
