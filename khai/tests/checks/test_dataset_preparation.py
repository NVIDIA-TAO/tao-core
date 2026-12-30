# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests of the same preparation programs that enter operator review."""

import hashlib
import json
import tarfile

import pytest

from khai.harness.skill_workflows import compile_workflows
from khai.harness.skills import load_skills
from khai.tests.checks.test_data_gear import bundle, canonical, execute, launch, pixel


@pytest.fixture(scope="module")
def commands():
    workflows = compile_workflows(load_skills(names=("data-gear",)))
    return {
        name: flow.command(
            {
                "inputs": {"dataset": "a" * 64},
                "target": "cpu",
                "environment": "tools",
                "completed": [],
            }
        )["script"]
        for name, flow in workflows.items()
    }


def _run(commands, operation, src, output):
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    result = launch(commands["data-gear/" + operation], src, output)
    assert result.returncode == 0, result.stderr
    assert len(result.stdout) < 4096
    preview = json.loads(result.stdout)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == preview["dataset_sha256"] == digest
    assert all(item.stat().st_mode & 0o777 == 0o600 for item in output.iterdir())
    if operation == "inspect":
        assert set(item.name for item in output.iterdir()) == {"inspection.json"}
    else:
        assert set(item.name for item in output.iterdir()) == {"conversion.json", "normalized.tar"}
        assert (
            hashlib.sha256((output / "normalized.tar").read_bytes()).hexdigest()
            == preview["normalized_sha256"]
        )
    return preview


def _read(path):
    with tarfile.open(path, "r:") as archive:
        contents = {m.name: archive.extractfile(m).read() for m in archive}
    rows = [json.loads(line) for line in contents.pop("annotations.jsonl").splitlines()]
    return rows, contents


@pytest.mark.parametrize("suffix", ["json", "jsonl", "csv", "tsv"])
def test_convert_classification_and_inspect_candidates(tmp_path, commands, suffix):
    rows = [
        {"image_path": f"frame{i}.ppm", "capture": str(i // 2), "label": "class," + str(i % 2)}
        for i in range(24)
    ]
    if suffix == "json":
        blob = canonical(rows)
    elif suffix == "jsonl":
        blob = "".join(map(canonical, rows))
    else:
        delimiter = "," if suffix == "csv" else "\t"
        blob = delimiter.join(rows[0]) + "\n"
        blob += "".join(delimiter.join(f'"{v}"' for v in row.values()) + "\n" for row in rows)
    files = {r["image_path"]: pixel(i) for i, r in enumerate(rows)}
    src = bundle(tmp_path / "source.tar", [*files.items(), ("table." + suffix, blob.encode())])
    scan = _run(commands, "inspect", src, tmp_path / "scan")
    assert scan["next"] == "convert" and scan["group_candidates"]["capture"] == 12
    assert scan["layout"] == "records" and scan["rows"] == 24 and "class," not in str(scan)
    _run(commands, "convert", src, tmp_path / "converted")
    normalized = tmp_path / "converted/normalized.tar"
    records, assets = _read(normalized)
    assert sorted(records, key=lambda r: r["file_name"]) == sorted(
        [dict(r, sample_id=r["image_path"], file_name=r["image_path"]) for r in rows],
        key=lambda r: r["file_name"],
    )
    assert assets == {"images/" + name: data for name, data in files.items()}
    native = _run(commands, "inspect", normalized, tmp_path / "native")
    assert native["next"] == "split" and native["layout"] == "khai"
    report, _ = execute(commands["data-gear"], normalized, tmp_path / "split", "--group-by", "capture")
    assert report["groups"] == 12


def test_retrieval_index_keeps_order_multiple_aliases_and_private_crosswalk(tmp_path, commands):
    files = {f"00000000-0000-0000-0000-{i // 2:012x}_{i}.ppm": pixel(i) for i in range(18)}
    files["unknown.ppm"] = pixel(99)
    names = list(files)
    aliases = [name.removesuffix(".ppm") for name in names]
    data = {
        "topic": {
            "private": {
                "image_ids": [aliases[2], names[2], *aliases[:15]],
                "captions": ["private"],
                "count": 88,
            },
            "common": {"image_ids": names[2:18], "count": 16},
            "third": {"image_ids": aliases[1:4]},
        },
        "external_key": {names[0]: 31, "unmatched": 32},
    }
    pairs = [*files.items(), ("index.json", canonical(data).encode())]
    src = bundle(tmp_path / "one.tar", pairs)
    scan = _run(commands, "inspect", src, tmp_path / "scan")
    assert scan["layout"] == "reverse-index" and scan["multilabel_candidates"] == ["labels"]
    assert scan["group_candidates"] == {"uuid_prefix": 10}
    assert scan["unknown_uuid_prefix"] == 1 and scan["references"] == 36 and scan["unlabeled"] == 1
    assert "private" not in str(scan) and names[0] not in str(scan)
    preview = _run(commands, "convert", src, tmp_path / "first")
    reverse = bundle(tmp_path / "two.tar", reversed(pairs))
    rerun = _run(commands, "convert", reverse, tmp_path / "second")
    assert preview["normalized_sha256"] == rerun["normalized_sha256"]
    assert preview["stale_counts"] == preview["unmatched_attributes"] == 1
    detail = json.loads((tmp_path / "first/conversion.json").read_bytes())
    assert detail["exceptions"] == {
        "unmatched_attributes": {"external_key": {"unmatched": 32}},
        "counted_labels": ["0", "1"],
        "stale_counts": [["1", 88, 17]],
    }
    normalized = tmp_path / "first/normalized.tar"
    rows, contents = _read(normalized)
    labels = json.loads(contents.pop("label_map.json"))
    assert labels["1"] == {"category": "topic", "label": "private", "captions": ["private"]}
    assert all("image_ids" not in label for label in labels.values())
    assert contents == {"images/" + name: content for name, content in files.items()}
    rebuilt = {k: [None] * len(v["image_ids"]) for k, v in data["topic"].items()}
    for row in rows:
        name = row["file_name"]
        if name == names[0]:
            assert row["attributes"] == {"external_key": [name, 31]}
        else:
            assert "attributes" not in row
        assert row["labels"] == sorted({r[0] for r in row["label_refs"]})
        for token, pos, source in row["label_refs"]:
            assert source in (name, name.removesuffix(".ppm"))
            rebuilt[labels[token]["label"]][pos] = source
    assert rebuilt == {k: v["image_ids"] for k, v in data["topic"].items()}
    report, _ = execute(
        commands["data-gear"],
        normalized,
        tmp_path / "split",
        "--group-by",
        "uuid_prefix",
        "--stratify-by",
        "labels",
    )
    assert report["groups"] == 10 and report["coverage"]["labels"] == 3


@pytest.mark.parametrize("layout", ["images", "class-folders", "labels", "masks", "khai", "coco", "unknown"])
def test_inspection_does_not_rewrite_native_data(tmp_path, commands, layout):
    files = {}
    rows = []
    for i in range(6):
        name = f"{i}.ppm"
        prefix = "item/" if layout == "class-folders" else "images/"
        files[prefix + name] = pixel(i)
        if layout in ("labels", "masks"):
            files[f"{layout}/{i}." + ("txt" if layout == "labels" else "png")] = b"label"
        rows.append({"file_name": name, "sample_id": i, "subject_id": i // 2})
    if layout == "khai":
        files["annotations.jsonl"] = "".join(map(canonical, rows)).encode()
    if layout == "coco":
        files["coco.json"] = canonical(
            {"images": [dict(r, id=i) for i, r in enumerate(rows)], "annotations": [], "categories": []}
        ).encode()
    if layout == "unknown":
        files["labels.xml"] = b"<unknown/>"
    src = bundle(tmp_path / "dataset.tar", files.items())
    scan = _run(commands, "inspect", src, tmp_path / "scan")
    assert scan["layout"] == layout
    assert scan["next"] == ("custom" if layout == "unknown" else "split")
    if layout in ("coco", "khai"):
        assert scan["group_candidates"]["subject_id"] == 3
    result = launch(commands["data-gear/convert"], src, tmp_path / "out")
    assert result.returncode and not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate-key",
        "duplicate-path",
        "orphan",
        "unknown-field",
        "extra-file",
        "role",
        "folder",
        "escaping",
        "link",
        "duplicate-sample",
        "missing-row",
        "ambiguous",
        "duplicate-column",
        "conflicting-maps",
        "non-finite",
    ],
)
def test_invalid_conversion_leaves_no_usable_outputs(tmp_path, commands, bad):
    files = [(f"{i}.ppm", pixel(i)) for i in range(5)]
    name = "metadata.json"
    rows = [{"filename": n} for n, _ in files]
    data = {"topic": {"private": {"image_ids": ["0", "1"]}}}
    if bad == "orphan":
        data["topic"]["private"]["image_ids"].append("private")
    elif bad == "unknown-field":
        data["topic"]["private"]["unsupported"] = "private"
    elif bad == "conflicting-maps":
        files.append(("label_map.json", b"{}"))
    elif bad == "extra-file":
        files.append(("unknown.dat", b"private"))
    elif bad == "role":
        rows[2]["Fold"] = "test"
    elif bad == "folder":
        files.append(("training/1.ppm", pixel(6)))
    elif bad == "escaping":
        files.append(("../private.ppm", pixel(6)))
    elif bad == "link":
        link = tarfile.TarInfo("other.ppm")
        link.type = tarfile.SYMTYPE
        link.linkname = "0.ppm"
        files.append(("other.ppm", link))
    elif bad == "duplicate-path":
        files.append(files[0])
    elif bad == "duplicate-sample":
        rows[0]["sample_id"] = rows[1]["sample_id"] = 1
    elif bad == "missing-row":
        rows.pop()
    elif bad == "ambiguous":
        files.append(("sub/0.ppm", pixel(8)))
    elif bad == "non-finite":
        rows[0]["score"] = float("nan")
    blob = canonical(rows if bad in ("role", "duplicate-sample", "missing-row", "non-finite") else data)
    if bad == "duplicate-column":
        name, blob = "table.csv", "filename,filename\n0.ppm,0.ppm"
    if bad == "duplicate-key":
        blob = '{"private":1,"private":2}'
    src = bundle(tmp_path / "input.tar", [*files, (name, blob.encode())])
    result = launch(commands["data-gear/convert"], src, tmp_path / "out")
    assert result.returncode and "private" not in result.stderr
    assert not list((tmp_path / "out").glob("*")) and not (tmp_path / "private.ppm").exists()


@pytest.mark.parametrize("key", ["split", "Partition", "subset", "fold", " SPLITS ", "folds", "subject_id"])
def test_reverse_index_cannot_mask_holdouts_or_partial_subjects(tmp_path, commands, key):
    data = {"topic": {"a": {"image_ids": ["0", "1"]}}, key: {"0": "test", "1": "train"}}
    src = bundle(
        tmp_path / "raw.tar",
        [*((f"{i}.ppm", pixel(i)) for i in range(6)), ("labels.json", canonical(data).encode())],
    )
    for op in ("inspect", "convert"):
        result = launch(commands["data-gear/" + op], src, tmp_path / op)
        assert result.returncode and not list((tmp_path / op).glob("*"))


def test_reverse_index_crosswalks_enable_automatic_and_selected_groups(tmp_path, commands):
    data = {
        "topic": {"a": {"image_ids": ["0", "1"]}, "b": {"image_ids": []}},
        "subject_id": {str(i): i // 2 for i in range(24)},
        "camera": {str(i): i // 3 for i in range(24)},
    }
    src = bundle(
        tmp_path / "raw.tar",
        [*((f"{i}.ppm", pixel(i)) for i in range(24)), ("labels.json", canonical(data).encode())],
    )
    report = _run(commands, "inspect", src, tmp_path / "scan")
    assert report["group_candidates"] == {"subject_id": 12, "camera": 8}
    assert report["empty_labels"] == 1
    _run(commands, "convert", src, tmp_path / "convert")
    result, _ = execute(
        commands["data-gear"], tmp_path / "convert/normalized.tar", tmp_path / "out", "--group-by", "camera"
    )
    assert result["groups"] == 4 and result["group_fields"] == ["camera", "subject_id"]


def test_normalized_paths_cannot_turn_a_file_into_a_directory(tmp_path, commands):
    files = [("a.ppm", pixel(0)), ("images/a.ppm/b.ppm", pixel(1))]
    rows = [{"filename": name} for name, _ in files]
    src = bundle(tmp_path / "raw.tar", [*files, ("rows.json", canonical(rows).encode())])
    for op in ("inspect", "convert"):
        result = launch(commands["data-gear/" + op], src, tmp_path / op)
        assert result.returncode and not list((tmp_path / op).glob("*"))


def test_json_lines_preserve_unicode_separators_in_captions(tmp_path, commands):
    caption = "first\u2028second\u2029third\x85fourth"
    row = {"filename": "a.ppm", "caption": caption}
    blob = json.dumps(row, ensure_ascii=False).encode() + b"\r\n"
    src = bundle(tmp_path / "raw.tar", [("a.ppm", pixel(0)), ("rows.jsonl", blob)])
    _run(commands, "convert", src, tmp_path / "out")
    rows, _ = _read(tmp_path / "out/normalized.tar")
    assert rows[0]["caption"] == caption


@pytest.mark.parametrize(
    "label_map",
    [
        {"attributes": {"a": {"image_ids": ["0"]}}},
        {"metadata": [{" Split ": {"0.ppm": "train", "1.ppm": "test"}}]},
        {"Folds": [["0.ppm"], ["1.ppm"]]},
    ],
)
def test_membership_map_cannot_be_copied_across_roles(tmp_path, commands, label_map):
    src = bundle(
        tmp_path / "raw.tar",
        [
            *((f"{i}.ppm", pixel(i)) for i in range(6)),
            ("label_map.json", canonical(label_map).encode()),
        ],
    )
    for i, command in enumerate(commands.values()):
        result = launch(command, src, tmp_path / str(i))
        assert result.returncode and not list((tmp_path / str(i)).glob("*"))


def test_inspect_primary_groups_only_and_preserve_unsupported_sidecars(tmp_path, commands):
    files = {f"images/{side}/{i}.ppm": pixel(i) for side in ("left", "right", "depth") for i in range(6)}
    rows = [
        {
            "sample_id": i,
            "file_name": f"left/{i}.ppm",
            "right_file_name": f"right/{i}.ppm",
            "depth": {"path": f"depth/{i}.ppm"},
        }
        for i in range(6)
    ]
    files["annotations.jsonl"] = "".join(map(canonical, rows)).encode()
    raw = bundle(tmp_path / "stereo.tar", files.items())
    report = _run(commands, "inspect", raw, tmp_path / "primary")
    assert report["samples"] == 6 and report["images"] == 18 and "parent" not in report["group_candidates"]
    other = bundle(tmp_path / "other.tar", [("images/0.ppm", pixel(0)), ("labels/0.xml", b"<xml/>")])
    assert _run(commands, "inspect", other, tmp_path / "other")["next"] == "custom"
