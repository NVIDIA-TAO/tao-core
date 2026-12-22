# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a real Data Gear result as atomic, owner-scoped CV role directories."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

from khai.core.cv.schema.request import canonical_role
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.storage.dataset_splits import publish_split
from khai.integrations.storage.local_datasets import DirectoryRef, directory
from khai.integrations.storage.target_store import TargetStore

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux directory descriptors")
DRIVER = Path(__file__).resolve().parents[2] / "skills/data-gear/split/split.py"


def _archive(path, files):
    with tarfile.open(path, "w") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))


@pytest.fixture
def split(tmp_path):
    files = {"label_map.json": b'["a", "b"]'}
    rows = []
    for i in range(20):
        files[f"images/{i}.ppm"] = b"P6\n1 1\n255\n" + i.to_bytes(3, "big")
        files[f"images/masks/{i}.png"] = bytes([i])
        rows.append({"sample_id": str(i), "file_name": f"{i}.ppm", "mask": {"path": f"masks/{i}.png"}})
    files["annotations.jsonl"] = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    return _prepare(tmp_path, files)


def _prepare(tmp_path, files):
    source = tmp_path / "dataset.tar"
    _archive(source, files)
    subprocess.run(
        [sys.executable, "-I", "-B", DRIVER, "--input", source, "--output", tmp_path / "worker"],
        check=True, capture_output=True, timeout=10,
    )
    report = tmp_path / "worker/split.json"
    root = tmp_path / "datasets"
    root.mkdir()
    with directory(root) as fd:
        store = DirectoryRef.of(root, fd)
    ledger = TargetStore(tmp_path / "ledger")
    return {
        "artifacts": ledger, "owner": "alice", "store": store, "name": "experiment",
        "dataset_id": ledger.publish("alice", {"dataset.tar": source})[0]["artifact_id"],
        "report_id": ledger.publish("alice", {"split.json": report})[0]["artifact_id"],
        "cancelled": threading.Event(),
    }


def test_paths_are_ready_for_cv_and_keep_the_manifest_and_assets_together(split, tmp_path):
    result = publish_split(**split)
    root = tmp_path / "datasets/experiment"
    assert result["data_root"] == str(root)
    assert result["warnings"] == []
    assert result["counts"] == {"train": 16, "val": 2, "test": 2}
    assert set(result["split_paths"]) == set(result["counts"])
    assert not list(root.rglob("*.tar"))
    seen = set()
    with tarfile.open(tmp_path / "dataset.tar", "r:") as archive:
        for role, path in result["split_paths"].items():
            folder = root / canonical_role(role)
            assert str(folder) == path
            rows = [json.loads(line) for line in (folder / "annotations.jsonl").read_bytes().splitlines()]
            assert len(rows) == result["counts"][role]
            expected = {"annotations.jsonl", "label_map.json"}
            for row in rows:
                assert row["sample_id"] not in seen
                seen.add(row["sample_id"])
                expected.update({"images/" + row["file_name"], "images/" + row["mask"]["path"]})
            assert {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} == expected
            for name in expected - {"annotations.jsonl"}:
                assert (folder / name).read_bytes() == archive.extractfile(name).read()
    assert seen == {str(i) for i in range(20)}


@pytest.mark.parametrize("options", [{"seed": 7}, {"group_by": "scene_id"}, {"ratios": (6, 2, 2)}])
def test_report_must_match_the_reviewed_split_settings(split, options):
    with pytest.raises(ValidationError):
        publish_split(**split, **options)
    assert not list(Path(split["store"].path).iterdir())


def _replace(split, key, path):
    split[key] = split["artifacts"].publish("alice", {path.name: path})[0]["artifact_id"]


@pytest.mark.parametrize("attack", [
    "dataset", "image-digest", "same-image", "same-bytes", "same-group", "same-id", "shared-mask", "missing",
    "counts", "manifest-path", "image-path", "wrong-role-rows", "swap", "orphan", "mask-path",
])
def test_corrupt_or_leaking_report_is_never_published(split, tmp_path, attack):
    path = tmp_path / "worker/split.json"
    data = json.loads(path.read_bytes())
    rows = data["assignments"]
    train = next(s for s in rows if s["role"] == "train")
    test = next(s for s in rows if s["role"] == "test")
    if attack == "dataset":
        data["dataset_sha256"] = "0" * 64
    elif attack == "image-digest":
        test["sha256"] = ["0" * 64]
    elif attack == "same-image":
        test["images"], test["sha256"] = train["images"], train["sha256"]
    elif attack == "same-bytes":
        source = tmp_path / "dataset.tar"
        with tarfile.open(source, "r:") as archive:
            files = {item.name: archive.extractfile(item).read() for item in archive}
        files[test["images"][0]] = files[train["images"][0]]
        _archive(source, files)
        _replace(split, "dataset_id", source)
        data["dataset_sha256"] = split["dataset_id"]
        test["sha256"] = train["sha256"]
    elif attack == "same-group":
        test["group"] = train["group"]
    elif attack == "same-id":
        test["id"] = train["id"]
    elif attack == "shared-mask":
        test["companions"].extend(train["companions"])
    elif attack == "swap":
        test["companions"], train["companions"] = train["companions"], test["companions"]
    elif attack == "orphan":
        test["companions"].clear()
    elif attack == "mask-path":
        test["companions"] = ["../other/invalid.png"]
    elif attack == "missing":
        rows.pop()
    elif attack == "counts":
        data["counts"]["val"] += 1
    elif attack == "manifest-path":
        data["manifest"] = "../escape"
    elif attack == "image-path":
        test["images"] = ["../../escape"]
    elif attack == "wrong-role-rows":
        data["annotation_sha256"]["val"] = data["annotation_sha256"]["test"]
    path.write_text(json.dumps(data))
    _replace(split, "report_id", path)
    with pytest.raises(ValidationError):
        publish_split(**split)
    assert not list((tmp_path / "datasets").iterdir())
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("name,kind", [
    ("../escape", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE), ("images/0.ppm", tarfile.REGTYPE),
    ("link", tarfile.SYMTYPE), ("extra.ppm", tarfile.REGTYPE),
])
def test_untrusted_members_cannot_escape_or_be_silently_dropped(split, tmp_path, name, kind):
    source = tmp_path / "dataset.tar"
    with tarfile.open(source, "a") as archive:
        extra = tarfile.TarInfo(name)
        extra.type = kind
        if kind == tarfile.SYMTYPE:
            extra.linkname = "../escape"
        archive.addfile(extra)
    _replace(split, "dataset_id", source)
    report = tmp_path / "worker/split.json"
    data = json.loads(report.read_bytes())
    data["dataset_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    report.write_text(json.dumps(data))
    _replace(split, "report_id", report)
    with pytest.raises(ValidationError):
        publish_split(**split)
    assert not list((tmp_path / "datasets").iterdir())
    assert not (tmp_path / "escape").exists()


def test_owner_destination_and_store_identity_are_checked(split, tmp_path):
    root = tmp_path / "datasets"
    for override in ({"owner": "bob"}, {"name": "../escape"}):
        with pytest.raises(KhaiError):
            publish_split(**{**split, **override})
    assert not (tmp_path / "escape").exists()
    root.rename(tmp_path / "old")
    root.mkdir()
    with pytest.raises(KhaiError):
        publish_split(**split)
    assert not list(root.iterdir()) and not list((tmp_path / "old").iterdir())


def test_cancellation_and_collision_leave_no_partial_outputs(split, tmp_path):
    root = tmp_path / "datasets"
    split["cancelled"].set()
    with pytest.raises(ProviderError):
        publish_split(**split)
    assert not list(root.iterdir())
    split["cancelled"].clear()
    existing = root / "experiment"
    existing.mkdir()
    with pytest.raises(ConflictError):
        publish_split(**split)
    assert list(root.iterdir()) == [existing] and not list(existing.iterdir())


def test_coco_preserves_metadata_and_filters_by_image_id(tmp_path):
    files = {f"images/{i}.ppm": b"P6\n1 1\n255\n" + i.to_bytes(3, "big") for i in range(20)}
    manifest = "annotations/instances.json"
    coco = {
        "images": [{"id": i, "file_name": f"{i}.ppm"} for i in range(20)],
        "annotations": [{"id": i, "image_id": i // 2, "category_id": 4} for i in range(38)],
        "categories": [{"id": 4, "name": "tree"}],
        "licenses": [{"id": 1, "name": "local"}],
        "info": {"version": "1"},
    }
    files[manifest] = json.dumps(coco).encode()
    result = publish_split(**_prepare(tmp_path, files))
    seen = set()
    for role, path in result["split_paths"].items():
        folder = Path(path)
        part = json.loads((folder / manifest).read_bytes())
        ids = {image["id"] for image in part["images"]}
        assert len(ids) == result["counts"][role] and ids.isdisjoint(seen)
        seen.update(ids)
        expected = [img for img in coco["images"] if img["id"] in ids]
        assert part == {
            **coco,
            "images": sorted(expected, key=lambda img: str(img["id"])),
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
        }
        assert {p.name for p in (folder / "images").iterdir()} == {f"{i}.ppm" for i in ids}
    assert seen == set(range(20))


@pytest.mark.parametrize("side,extension", [("labels", "txt"), ("masks", "png")])
def test_parallel_label_files_match_original_stems_and_cannot_be_swapped(tmp_path, side, extension):
    files = {}
    for i in range(10):
        files[f"images/camera/{i}.ppm"] = b"P6\n1 1\n255\n" + i.to_bytes(3, "big")
        files[f"{side}/camera/{i}.{extension}"] = f"label-{i}".encode()
    split = _prepare(tmp_path, files)
    result = publish_split(**split)
    for path in result["split_paths"].values():
        root = Path(path)
        for image in (root / "images/camera").iterdir():
            pair = f"{side}/camera/{image.stem}.{extension}"
            assert (root / pair).read_bytes() == files[pair]
    report = tmp_path / "worker/split.json"
    data = json.loads(report.read_bytes())
    train = next(row for row in data["assignments"] if row["role"] == "train")
    test = next(row for row in data["assignments"] if row["role"] == "test")
    test["companions"], train["companions"] = train["companions"], test["companions"]
    report.write_text(json.dumps(data))
    _replace(split, "report_id", report)
    with pytest.raises(ValidationError):
        publish_split(**{**split, "name": "bad"})
    assert not (tmp_path / "datasets/bad").exists()
