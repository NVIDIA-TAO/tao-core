#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Take the rows out of a selection whose caption does not fit the image.

The step card (``skill.yaml``) starts this program in the image of the step. It needs only Python and what
``score`` needs, and nothing of KHAI: KHAI gives it files, and reads the files that it writes.
"""

import argparse
import json
from pathlib import Path

SCORED_WITH = "the stand-in of the example, which only counts the words of the caption"


def score(image: Path, caption: str) -> float:
    """How well ``caption`` fits ``image``, from 0 to 1.

    PUT YOUR MODEL HERE, and its name in ``SCORED_WITH``. A real check compares the two, for example with an
    image-text model such as CLIP. This stand-in never looks at the image. It only says that a caption with
    eight words is as good as it gets, so that the example runs without a model.
    """
    return min(len(caption.split()) / 8, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Take the rows out whose caption does not fit the image.")
    parser.add_argument("--rows", type=Path, required=True, help="the mined rows (JSON)")
    parser.add_argument("--pool", type=Path, required=True, help="the data set that they are from (JSON)")
    parser.add_argument(
        "--files", type=Path, required=True, help="the folder with every file that the two name, by SHA-256"
    )
    parser.add_argument("--min-score", type=float, required=True, help="the lowest score of a row that stays")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the results")
    given = parser.parse_args()

    selection = json.loads(given.rows.read_text(encoding="utf-8"))
    images = json.loads(given.pool.read_text(encoding="utf-8"))["files"]

    looked_at, kept = 0, []
    with (given.files / selection["training_manifest"]["sha256"]).open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            image = given.files / images[f"images/{row['file_name']}"]["sha256"]
            looked_at += 1
            if score(image, row.get("caption") or "") >= given.min_score:
                kept.append((row["sample_id"], line.rstrip("\n")))

    # A row that stays keeps its line as it was: training takes only rows that are in the pool like this.
    with (given.out / "rows.jsonl").open("w", encoding="utf-8") as rows:
        rows.writelines(f"{line}\n" for _, line in kept)
    removed = looked_at - len(kept)
    selection["count"] = len(kept)
    selection["sample_ids"] = [sample_id for sample_id, _ in kept]
    # KHAI stores a file that this program has written when the result names it by its path.
    selection["training_manifest"] = {
        "path": "rows.jsonl",
        "schema": selection["training_manifest"]["schema"],
    }
    selection["provenance"]["label_check"] = {"min_score": given.min_score, "removed": removed}
    report = {"rows": looked_at, "removed": removed, "scored_with": SCORED_WITH}
    (given.out / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    (given.out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    print(f"Removed {removed} of {looked_at} rows")


if __name__ == "__main__":
    main()
