# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise optional multilabel stratification in the approved Data Gear split driver."""

import hashlib
import json
import runpy

import pytest

from khai.tests.checks.test_data_gear import DRIVER, bundle, canonical, execute, launch, pixel
from khai.tests.checks.test_data_gear import program as program


def _dataset(path, rows):
    files = {f"images/{i}.ppm": pixel(i) for i in range(len(rows))}
    for i, row in enumerate(rows):
        row.update(sample_id=str(i), file_name=f"{i}.ppm")
    files["annotations.jsonl"] = "".join(map(canonical, rows)).encode()
    return bundle(path, files.items())


def test_multilabel_balance_is_optional_reproducible_and_group_safe(tmp_path, program):
    rows = [
        {"session": i // 2, "tags": ["foreground", i % 2, str(i % 2)], "label": "legacy"} for i in range(80)
    ]
    # Each of these labels has exactly three independent sessions. Both frames
    # per session contribute, but repeated label IDs within one frame count once.
    for i, row in enumerate(rows[:12]):
        row["tags"].append(f"scarce{i // 6}")
    src = _dataset(tmp_path / "dataset.tar", rows)
    args = ("--group-by", "session", "--stratify-by", "tags")
    result, _ = execute(program, src, tmp_path / "first", *args)
    rerun, _ = execute(program, src, tmp_path / "again", *args)
    assert result == rerun
    assert result["counts"] == {"train": 64, "val": 8, "test": 8}
    assert result["stratify_by"] == "tags"
    assert result["coverage"] == {"labels": 5, "all": 5, "rare": 0, "train": 5, "val": 5, "test": 5}
    assert not result["warnings"]
    assert result["groups"] == 40
    roles = {int(r["id"]): r["role"] for r in result["assignments"]}
    assert all(roles[i] == roles[i ^ 1] for i in roles)
    for role, n in result["counts"].items():
        assert result["partitions"][role]["classes"] == {
            "foreground": n,
            "0": n // 2,
            "1": n // 2,
            "scarce0": 2,
            "scarce1": 2,
        }
        data = "".join(canonical(rows[i]) for i in sorted(roles, key=str) if roles[i] == role)
        assert hashlib.sha256(data.encode()).hexdigest() == result["annotation_sha256"][role]
    for row in rows:
        row["tags"].reverse()
    reordered, _ = execute(program, _dataset(tmp_path / "reordered.tar", rows), tmp_path / "new", *args)
    assert reordered["assignments"] == result["assignments"]
    original, _ = execute(program, src, tmp_path / "legacy", "--group-by", "session")
    assert "coverage" not in original and "stratify_by" not in original
    for role, n in original["counts"].items():
        assert original["partitions"][role]["classes"] == {"legacy": n}


def test_rare_labels_count_independent_groups_and_report_only_aggregates(tmp_path, program):
    rows = [{"sequence_id": i // 3, "topics": ["private-label"]} for i in range(30)]
    for row in rows[:6]:
        row["topics"].extend(["private-rare", "private-rare"])
    rows[9]["topics"] = []
    src = _dataset(tmp_path / "dataset.tar", rows)
    result = launch(program, src, tmp_path / "out", "--stratify-by", "topics")
    assert result.returncode == 0, result.stderr
    assert "private" not in result.stdout
    summary = json.loads(result.stdout)
    assert summary["groups"] == 10 and summary["samples"] == 30
    coverage = summary["coverage"]
    assert coverage["all"] == coverage["rare"] == 1 and coverage["labels"] == 2
    assert sorted(coverage[k] for k in ("train", "val", "test")) == [1, 2, 2]
    assert summary["warnings"] == [
        "Some class labels are absent from one or more splits.",
        "Some labels occur in fewer than three independent groups.",
    ]
    report = json.loads((tmp_path / "out/split.json").read_text())
    assert sum(p["classes"]["private-label"] for p in report["partitions"].values()) == 29


@pytest.mark.parametrize(
    "value",
    [None, True, 1, "private", ["  "], [{}], [["nested"]], [False], [None], [3.5], ["v" * 513]],
)
def test_invalid_labels_refused_without_dropping_rows(tmp_path, program, value):
    rows = [{"topics": [1]}, {"topics": [2]}, {"topics": value}]
    source = _dataset(tmp_path / "dataset.tar", rows)
    result = launch(program, source, tmp_path / "out", "--stratify-by", "topics")
    assert result.returncode and "stratification" in result.stderr
    assert not result.stdout and not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize("field", ["topics", "missing", "a.b", "scene_id"])
def test_unusable_stratification_field_stops(tmp_path, program, field):
    rows = [{"topics": [], "scene_id": i} for i in range(10)]
    source = _dataset(tmp_path / "dataset.tar", rows)
    result = launch(program, source, tmp_path / "out", "--stratify-by", field)
    assert result.returncode and not result.stdout and not list((tmp_path / "out").iterdir())


def test_stratification_needs_khai_annotations(tmp_path, program):
    source = bundle(tmp_path / "data.tar", [(f"{i}.ppm", pixel(i)) for i in range(5)])
    result = launch(program, source, tmp_path / "out", "--stratify-by", "topics")
    assert result.returncode and "KHAI annotation field" in result.stderr
    assert not list((tmp_path / "out").iterdir())


def test_stratification_bounds_occurrences_and_distinct_labels():
    driver = runpy.run_path(str(DRIVER))
    for labels in ([1] * 2_000_001, list(range(100_001))):
        sample = driver["Sample"]("a", ("a.ppm",), row={"tags": labels})
        with pytest.raises(driver["Invalid"], match="Too many"):
            driver["_Strata"]([[sample]], "tags")
