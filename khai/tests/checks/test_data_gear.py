# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the exact approved split program with plain tars in a temporary worker directory."""

import hashlib
import io
import json
import runpy
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from khai.harness.skill_workflows import compile_workflows
from khai.harness.skills import load_skills

ROLES = ("train", "val", "test")
DRIVER = Path(__file__).resolve().parents[2] / "skills/data-gear/split/split.py"


@pytest.fixture(scope="module")
def program():
    workflow = compile_workflows(load_skills(names=("data-gear",)))["data-gear"]
    artifact = "9" * 64
    command = workflow.command(
        {
            "target": "cpu",
            "environment": "export",
            "inputs": {"dataset": artifact},
            "completed": [],
        }
    )
    assert command["interpreter"] == "python" and command["script"] == DRIVER.read_text()
    assert command["inputs"] == {"dataset.tar": artifact}
    assert command["artifacts"] == ["split.json"]
    return command["script"]


def pixel(i):
    return b"P6\n1 1\n255\n" + i.to_bytes(3, "big")


def bundle(path, members):
    with tarfile.open(path, "w") as archive:
        for name, content in members:
            if isinstance(content, tarfile.TarInfo):
                archive.addfile(content)
                continue
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    return path


def launch(program, source, output, *args):
    return subprocess.run(
        [sys.executable, "-I", "-B", "-", "--input", source, "--output", output, *args],
        input=program,
        text=True,
        capture_output=True,
        timeout=15,
    )


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"


def execute(program, source, output, *args):
    before = source.read_bytes()
    result = launch(program, source, output, *args)
    assert result.returncode == 0, result.stderr
    assert before == source.read_bytes()
    path = output / "split.json"
    assert list(output.iterdir()) == [path]
    assert path.stat().st_mode & 0o777 == 0o600
    report = json.loads(path.read_bytes())
    assert path.read_bytes() == canonical(report).encode()
    assert report["schema"] == "khai.data-split.v1"
    assert report["dataset_sha256"] == hashlib.sha256(before).hexdigest()
    assert len(result.stdout.encode()) < 4096
    assert json.loads(result.stdout) == {
        key: value
        for key, value in report.items()
        if key not in {"assignments", "partitions", "manifest", "annotation_sha256"}
    }
    with tarfile.open(source, "r:") as archive:
        data = {item.name: archive.extractfile(item).read() for item in archive if item.isfile()}
    manifest = report["manifest"]
    if manifest is None:
        assert report["annotation_sha256"] == {}
    else:
        assert manifest in data and set(report["annotation_sha256"]) == set(ROLES)
    assignments = report["assignments"]
    assert len({r["id"] for r in assignments}) == report["samples"] == len(assignments)
    seen, assets, sets = {}, {}, {}
    for role in ROLES:
        members = [r for r in assignments if r["role"] == role]
        assert report["counts"][role] == len(members) > 0
        assert members == sorted(members, key=lambda r: r["id"])
        sets[role] = set()
        for row in members:
            assert row.keys() == {"id", "role", "group", "images", "companions", "sha256"}
            for name in row["images"] + row["companions"]:
                assert assets.setdefault(name, role) == role
                sets[role].add(name)
            for name, digest in zip(row["images"], row["sha256"], strict=True):
                assert hashlib.sha256(data[name]).hexdigest() == digest
                assert seen.setdefault(digest, role) == role
    assert assets.keys() == data.keys() - {manifest, "label_map.json"}
    return report, sets


def test_default_image_classes_are_balanced_and_reproducible(tmp_path, program):
    files = {
        f"{label}/image{i}.ppm": pixel(i + offset)
        for label, offset in (("apple", 0), ("pear", 100))
        for i in range(20)
    }
    source = bundle(tmp_path / "dataset.tar", files.items())
    report, parts = execute(program, source, tmp_path / "a")
    assert report["seed"] == 42 and report["ratios"] == [80, 10, 10]
    assert report["counts"] == {"train": 32, "val": 4, "test": 4}
    assert report["warnings"] == []
    assert report["manifest"] is None
    assert set.union(*parts.values()) == files.keys()
    assert all(row["companions"] == [] for row in report["assignments"])
    for role, expected in zip(ROLES, (16, 2, 2), strict=True):
        assert report["partitions"][role]["classes"] == {"apple": expected, "pear": expected}

    execute(program, source, tmp_path / "b")
    assert (tmp_path / "a/split.json").read_bytes() == (tmp_path / "b/split.json").read_bytes()
    reversed_tar = bundle(tmp_path / "reverse.tar", reversed(files.items()))
    reversed_report, _ = execute(program, reversed_tar, tmp_path / "c")
    assert reversed_report["assignments"] == report["assignments"]
    other, _ = execute(program, source, tmp_path / "d", "--ratios", "70", "15", "15", "--seed", "18")
    assert other["counts"] == {"train": 28, "val": 6, "test": 6}
    assert launch(program, source, tmp_path / "a").returncode != 0
    assert report == json.loads((tmp_path / "a/split.json").read_text())


def test_report_size_limit_includes_utf8_and_final_newline(tmp_path, monkeypatch):
    driver = runpy.run_path(str(DRIVER))
    assert driver["MAX_REPORT"] == 128 * 1024**2
    source = bundle(tmp_path / "dataset.tar", [(f"{i}.ppm", pixel(i)) for i in range(3)])
    main = driver["main"]
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["split.py", "--input", str(source), "--output", str(output)])
    monkeypatch.setitem(main.__globals__, "MAX_REPORT", 1)
    with pytest.raises(driver["Invalid"], match="128 MiB"):
        main()
    assert not list(output.iterdir())
    payload = {"label": "猫"}
    expected = canonical(payload).encode()
    monkeypatch.setitem(main.__globals__, "MAX_REPORT", len(expected))
    driver["_write_report"](tmp_path / "ok", payload)
    assert (tmp_path / "ok").read_bytes() == expected
    monkeypatch.setitem(main.__globals__, "MAX_REPORT", len(expected) - 1)
    with pytest.raises(driver["Invalid"], match="128 MiB"):
        driver["_write_report"](tmp_path / "over", payload)


def test_seed_changes_membership_without_changing_counts(tmp_path, program):
    source = bundle(tmp_path / "dataset.tar", [(f"{i}.ppm", pixel(i)) for i in range(31)])
    first, _ = execute(program, source, tmp_path / "a")
    second, _ = execute(program, source, tmp_path / "b", "--seed", "7")
    assert first["counts"] == second["counts"] == {"train": 25, "val": 3, "test": 3}
    assert first["assignments"] != second["assignments"]


@pytest.mark.parametrize("side,extension", [("masks", "png"), ("labels", "txt")])
def test_sidecars_stay_with_images_even_with_matching_stems_in_subfolders(tmp_path, program, side, extension):
    files = {}
    for i in range(10):
        stem = f"cam{i // 5}/{i % 5}"
        files[f"images/{stem}.ppm"] = pixel(i)
        files[f"{side}/{stem}.{extension}"] = b"same label"
    source = bundle(tmp_path / "dataset.tar", files.items())
    report, parts = execute(program, source, tmp_path / "out")
    assert report["groups"] == 10
    assert report["manifest"] is None
    for role, names in parts.items():
        assert len(names) == report["counts"][role] * 2
    for row in report["assignments"]:
        assert row["images"] == [row["id"]]
        assert row["companions"] == [f"{side}/{row['id'][7:-4]}.{extension}"]


def test_annotations_stereo_embeddings_masks_and_transitive_grouping(tmp_path, program):
    files = {"label_map.json": b'["cat"]'}
    rows = []
    for i in range(12):
        row = {
            "sample_id": str(i),
            "file_name": f"{i}.ppm",
            "right_file_name": f"right{i}.ppm",
            "scene_id": i // 2,
            "label": "猫",
            "mask": {"path": f"mask{i}.png"},
            "embedding": {"path": f"features/{i}.npy"},
        }
        files[f"images/{i}.ppm"] = pixel(i)
        files[f"images/right{i}.ppm"] = pixel(2 if i == 1 else i + 100)
        files[f"images/mask{i}.png"] = b"mask"
        files[f"features/{i}.npy"] = b"feature"
        rows.append(row)
    files["annotations.jsonl"] = b"\n".join(json.dumps(row).encode() for row in rows)
    source = bundle(tmp_path / "dataset.tar", files.items())
    report, parts = execute(program, source, tmp_path / "out")
    assert report["groups"] == 5 and report["group_fields"] == ["scene_id"]
    assert report["warnings"] and sorted(report["counts"].values()) == [2, 2, 8]
    membership = {row["id"]: row["role"] for row in report["assignments"]}
    assert len({membership[str(i)] for i in range(4)}) == 1
    assert report["manifest"] == "annotations.jsonl"
    for row in report["assignments"]:
        i = row["id"]
        assert row["images"] == [f"images/{i}.ppm", f"images/right{i}.ppm"]
        assert row["companions"] == [f"features/{i}.npy", f"images/mask{i}.png"]
    for role, part in parts.items():
        expected = [rows[int(key)] for key in sorted(membership) if membership[key] == role]
        content = "".join(map(canonical, expected)).encode()
        assert report["annotation_sha256"][role] == hashlib.sha256(content).hexdigest()
        assert len(expected) == report["counts"][role]
        assert len(part) == 4 * len(expected)
        for row in expected:
            i = int(row["sample_id"])
            assert rows[i] == row and membership[str(i)] == role
            for name in (
                f"images/{i}.ppm",
                f"images/right{i}.ppm",
                f"images/mask{i}.png",
                f"features/{i}.npy",
            ):
                assert name in part


def test_coco_preserves_ids_categories_and_unannotated_images(tmp_path, program):
    files = {f"images/{i}.ppm": pixel(i) for i in range(12)}
    coco = {
        "images": [{"id": i, "file_name": f"{i}.ppm", "capture_id": i // 2} for i in range(12)],
        "annotations": [{"id": i, "image_id": i // 2, "category_id": 7} for i in range(22)],
        "categories": [{"id": 7, "name": "猫"}],
        "info": {"version": "1.0"},
        "licenses": [],
    }
    files["annotations/instances.json"] = json.dumps(coco).encode()
    source = bundle(tmp_path / "dataset.tar", files.items())
    report, parts = execute(program, source, tmp_path / "out", "--group-by", "capture_id")
    assert report["groups"] == 6 and report["group_fields"] == ["capture_id"]
    assert report["manifest"] == "annotations/instances.json"
    for role, data in parts.items():
        ids = {int(r["id"]) for r in report["assignments"] if r["role"] == role}
        merged = {
            **coco,
            "images": [coco["images"][i] for i in sorted(ids, key=str)],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
        }
        assert report["annotation_sha256"][role] == hashlib.sha256(canonical(merged).encode()).hexdigest()
        assert len(ids) == report["counts"][role]
        assert all(i ^ 1 in ids for i in ids)
        assert {f"images/{i}.ppm" for i in ids} == data


def test_parent_groups_and_minimum_nonempty_roles(tmp_path, program):
    files = [(f"scene{i // 2}/{i}.ppm", pixel(i)) for i in range(6)]
    report, _ = execute(
        program, bundle(tmp_path / "source.tar", files), tmp_path / "out", "--group-by", "parent"
    )
    assert report["groups"] == 3 and set(report["counts"].values()) == {2}
    assert all(item["groups"] == 1 for item in report["partitions"].values())


@pytest.mark.parametrize(
    "extra",
    [
        [("file.txt", b"ignored")],
        [("train/a.ppm", pixel(8))],
        [("images/test/a.ppm", pixel(8))],
        [("1.ppm", pixel(9))],
        [("../leak.ppm", pixel(9))],
        [("/absolute.ppm", pixel(9))],
        [("a\\b.ppm", pixel(9))],
        [(".hidden.ppm", pixel(9))],
        [("images/1.ppm", b"")],
        [("annotations.jsonl", b'{"sample_id":"1","file_name":"missing.png"}')],
        [("labels/1.txt", b"orphan")],
        [("other.json", b"not-json")],
        [("label_map.json", b"binary")],
        [("label_map.json", b"false")],
    ],
)
def test_bad_inputs_fail_without_partial_results(tmp_path, program, extra):
    source = bundle(tmp_path / "data.tar", [(f"{i}.ppm", pixel(i)) for i in range(10)] + extra)
    result = launch(program, source, tmp_path / "out")
    assert result.returncode != 0 and not result.stdout and not list((tmp_path / "out").iterdir())
    assert not (tmp_path / "leak.ppm").exists()


@pytest.mark.parametrize("typecode", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE])
def test_links_and_special_files_rejected(tmp_path, program, typecode):
    member = tarfile.TarInfo("link.ppm")
    member.type = typecode
    member.linkname = "0.ppm"
    files = [(f"{i}.ppm", pixel(i)) for i in range(4)] + [("link", member)]
    result = launch(program, bundle(tmp_path / "data.tar", files), tmp_path / "out")
    assert result.returncode != 0 and not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ("--ratios", "0", "1", "2"),
        ("--ratios", "1", "-1", "1"),
        ("--seed", "-1"),
        ("--group-by", "missing"),
        ("--group-by", "parent"),
    ],
)
def test_invalid_protocol_is_never_relaxed(tmp_path, program, args):
    source = bundle(tmp_path / "data.tar", [(f"{i}.ppm", pixel(i)) for i in range(5)])
    assert launch(program, source, tmp_path / "out", *args).returncode != 0


def test_insufficient_distinct_images_cannot_fill_all_roles(tmp_path, program):
    files = [(f"{i}.ppm", pixel(i % 2)) for i in range(50)]
    result = launch(program, bundle(tmp_path / "data.tar", files), tmp_path / "out")
    assert result.returncode != 0 and "independent" in result.stderr
    assert not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize(
    "field,args",
    [
        ("scene_id", ()),
        ("patient_id", ()),
        ("capture_id", ("--group-by", "capture_id")),
    ],
)
def test_incomplete_grouping_fails_before_writing(tmp_path, program, field, args):
    files = {f"images/{i}.ppm": pixel(i) for i in range(24)}
    rows = [{"image_id": i, "file_name": f"{i}.ppm", field: i // 3} for i in range(24)]
    del rows[0][field]
    files["annotations.jsonl"] = b"\n".join(json.dumps(row).encode() for row in rows)
    result = launch(program, bundle(tmp_path / "data.tar", files.items()), tmp_path / "out", *args)
    assert result.returncode != 0 and field in result.stderr
    assert not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"sample_id": "1"},
        {"split": "test"},
        {"group_id": "wrong"},
        {"right_file_name": "absent.ppm"},
    ],
)
def test_invalid_or_preassigned_khai_rows_stop(tmp_path, program, change):
    files = {f"images/{i}.ppm": pixel(i) for i in range(5)}
    rows = [
        {"sample_id": str(i), "file_name": f"{i}.ppm", "group_id": hashlib.sha256(pixel(i)).hexdigest()}
        for i in range(5)
    ]
    rows[0].update(change)
    files["annotations.jsonl"] = b"\n".join(json.dumps(row).encode() for row in rows)
    result = launch(program, bundle(tmp_path / "data.tar", files.items()), tmp_path / "out")
    assert result.returncode != 0 and not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize("image_id,category_id", [(12, 1), (1, "1"), (False, 1), (1, 3)])
def test_coco_invalid_references_stop(tmp_path, program, image_id, category_id):
    files = {f"images/{i}.ppm": pixel(i) for i in range(8)}
    files["instances.json"] = json.dumps(
        {
            "images": [{"id": i, "file_name": f"{i}.ppm"} for i in range(8)],
            "annotations": [{"id": 1, "image_id": image_id, "category_id": category_id}],
            "categories": [{"id": 1, "name": "cat"}],
        }
    ).encode()
    result = launch(program, bundle(tmp_path / "data.tar", files.items()), tmp_path / "out")
    assert result.returncode != 0 and not list((tmp_path / "out").iterdir())
