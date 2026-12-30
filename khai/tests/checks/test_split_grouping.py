# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check user-selected grouping constraints on the reviewed split program."""

import json

import pytest

from khai.tests.checks.test_data_gear import bundle, execute, launch, pixel
from khai.tests.checks.test_data_gear import program as program


def _dataset(tmp_path, rows, *, coco=False):
    files = {}
    for i, row in enumerate(rows):
        row["id" if coco else "sample_id"] = i
        row["file_name"] = f"{i}.ppm"
        files[f"images/{i}.ppm"] = pixel(3 if i == 4 else i)
    if coco:
        files["instances.json"] = json.dumps({"images": rows, "annotations": [], "categories": []}).encode()
    else:
        files["annotations.jsonl"] = b"\n".join(json.dumps(r).encode() for r in rows)
    return bundle(tmp_path / "dataset.tar", files.items())


@pytest.mark.parametrize("coco", [False, True])
def test_multiple_constraints_join_transitively_with_metadata_and_duplicates(tmp_path, program, coco):
    rows = [{"site": i, "capture": i, "scene_id": i} for i in range(8)]
    rows[1]["site"] = 0
    rows[2]["capture"] = 1
    rows[3]["scene_id"] = 2
    # Files 3 and 4 are byte-identical. 5's capture matches 0's site only, a different field.
    rows[5]["capture"] = 0
    rows[0]["capture"] = 8
    source = _dataset(tmp_path, rows, coco=coco)
    a, _ = execute(program, source, tmp_path / "a", "--group-by", "site", "--group-by", "capture")
    b, _ = execute(program, source, tmp_path / "b", "--group-by", "capture", "--group-by", "site")
    assert a == b
    assert a["group_fields"] == ["capture", "scene_id", "site"]
    assert a["groups"] == 4
    grouped = {int(r["id"]): (r["group"], r["role"]) for r in a["assignments"]}
    assert len({grouped[i] for i in range(5)}) == 1


@pytest.mark.parametrize("value", [None, [], {}, False, "", "   "])
def test_each_selected_field_requires_a_valid_id_on_every_sample(tmp_path, program, value):
    rows = [{"site": i, "capture": i} for i in range(8)]
    rows[-1]["capture"] = value
    source = _dataset(tmp_path, rows)
    out = tmp_path / "out"
    result = launch(program, source, out, "--group-by", "site", "--group-by", "capture")
    assert result.returncode and "capture" in result.stderr
    assert not (out / "split.json").exists()


@pytest.mark.parametrize(
    "fields", [["site", "site"], ["site", ""], ["site", "../"], [f"f{i}" for i in range(9)]]
)
def test_invalid_or_duplicate_constraints_refused(tmp_path, program, fields):
    rows = [{f: i for f in fields} for i in range(8)]
    args = [arg for f in fields for arg in ("--group-by", f)]
    out = tmp_path / "out"
    result = launch(program, _dataset(tmp_path, rows), out, *args)
    assert result.returncode and "grouping fields" in result.stderr
    assert not (out / "split.json").exists()


def test_combined_constraints_cannot_be_relaxed_to_fill_all_roles(tmp_path, program):
    # Each field allows a split alone. The transitive union connects every row.
    rows = [{"site": i // 2, "capture": (i + 1) // 2} for i in range(8)]
    source = _dataset(tmp_path, rows)
    for field in ("site", "capture"):
        execute(program, source, tmp_path / field, "--group-by", field)
    out = tmp_path / "out"
    result = launch(program, source, out, "--group-by", "site", "--group-by", "capture")
    assert result.returncode and "independent" in result.stderr
    assert not (out / "split.json").exists()
