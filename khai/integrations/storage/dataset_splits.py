# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize a reviewed split from original dataset bytes in a pinned local store."""

import hashlib
import io
import json
import os
import re
import tarfile
import threading
from collections import Counter
from contextlib import ExitStack
from itertools import count
from pathlib import Path

from khai.core.contracts.targets import MAX_FILE_BYTES, valid_path
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.integrations.storage.local_datasets import DirectoryRef, _child, new_dataset
from khai.integrations.storage.target_store import TargetStore

_ROLES = {"train": "training", "val": "proxy", "test": "benchmark"}
_MISSING = "Some class labels are absent from one or more splits."
_RARE = "Some labels occur in fewer than three independent groups."
_WARNINGS = (
    "Group boundaries changed the requested counts.",
    _MISSING,
    _RARE,
)
_LIMIT = 100_000
_LABELS = "label_map.json"
_ROLE_KEYS = {"split", "splits", "partition", "partitions", "subset", "subsets", "fold", "folds"}
_GROUPS = {"identity", "subject_id", "patient_id", "scene_id", "sequence_id", "video_id", "group_id"}
_FIELD = re.compile("[A-Za-z_][A-Za-z0-9_]{0,63}")
_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm"}
_PARTITIONS = {
    "train", "training", "val", "valid", "validation", "test", "testing",
    "proxy", "benchmark", "mining_pool", "calibration", "holdout",
}


def _check(ok: object) -> None:
    if not ok:
        raise ValidationError("invalid_dataset_split", "Invalid or overlapping dataset split records")


def split_group_fields(group_by: str | list[str] | None, stratify_by: str | None) -> list[str]:
    """Validate the same selected fields before operator review and at publication."""
    fields = [group_by] if isinstance(group_by, str) else group_by
    if fields is None:
        fields = []
    else:
        _check(isinstance(fields, list) and 1 <= len(fields) <= 8)
        _check(all(isinstance(f, str) and _FIELD.fullmatch(f) for f in fields))
        _check(len(set(fields)) == len(fields))
    if stratify_by is not None:
        _check(isinstance(stratify_by, str) and _FIELD.fullmatch(stratify_by))
        if stratify_by in fields or stratify_by in _GROUPS:
            raise ValidationError("invalid_dataset_split", "Select a label list separate from group fields")
    return fields.copy()


def _check_fields(report: dict, requested: list[str], stratify_by: str | None) -> None:
    """A worker may add automatic grouping constraints but cannot omit a reviewed field."""
    fields = report["group_fields"]
    _check(isinstance(fields, list) and len(fields) <= len(_GROUPS) + len(requested))
    _check(all(isinstance(f, str) for f in fields) and len(fields) == len(set(fields)))
    _check(set(requested) <= set(fields) <= _GROUPS.union(requested))
    if report["manifest"] is None:
        _check(set(fields) <= {"parent"})
    if stratify_by is None:
        _check("stratify_by" not in report and "coverage" not in report and _RARE not in report["warnings"])
    else:
        _check(report["stratify_by"] == stratify_by and report["manifest"] == "annotations.jsonl")


class _Source(io.BufferedReader):
    """Bound extended-header reads before tarfile can allocate a source-sized PAX record."""

    def read(self, size=-1):
        _check(0 <= size <= 64 * 1024**2)
        return super().read(size)


def _unique(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs))
    return result


def _shared_map(pairs):
    """Reject reverse membership lists before copying a label map across roles."""
    value = _unique(pairs)
    for key, child in value.items():
        if isinstance(child, (dict, list)):
            _check(key.strip().lower() not in _ROLE_KEYS | {"image_ids"})
    return value


def _cancelled(event: threading.Event) -> None:
    if event.is_set():
        raise ProviderError("storage_cancelled", "Dataset publication cancelled")


def _pair(layout, key, images, companions):
    """A folder split may move a companion only with its matching image."""
    _check(images == [key])
    if layout in ("labels", "masks"):
        _check(key.startswith("images/") and len(companions) == 1)
        side = Path(companions[0])
        suffixes = {".txt"} if layout == "labels" else {".png", ".tif", ".tiff"}
        _check(side.suffix.lower() in suffixes)
        _check(side.with_suffix("") == (Path(layout) / key[7:]).with_suffix(""))
    else:
        _check(layout in ("images", "class-folders") and not companions)


def _index(report: dict, dataset_id: str):
    """Bind each source path, sample group and primary/stereo digest to just one role."""
    _check(report["schema"] == "khai.data-split.v1" and report["dataset_sha256"] == dataset_id)
    records = report["assignments"]
    _check(type(report["samples"]) is int and type(report["groups"]) is int)
    _check(isinstance(records, list) and 3 <= len(records) == report["samples"] <= _LIMIT)
    _check(isinstance(report["warnings"], list) and len(report["warnings"]) <= len(_WARNINGS))
    _check(all(w in _WARNINGS for w in report["warnings"]))
    _check(len(set(report["warnings"])) == len(report["warnings"]))
    rows, groups, roles, hashes = {}, {}, {}, {}
    counts = Counter()
    for row in records:
        key, role, group = row["id"], row["role"], row["group"]
        _check(isinstance(key, str) and key.strip() and key not in rows and role in _ROLES)
        _check(type(group) is int and 0 <= group < len(records) and groups.setdefault(group, role) == role)
        rows[key] = row
        counts[role] += 1
        images, companions, sha = row["images"], row["companions"], row["sha256"]
        _check(all(isinstance(v, list) for v in (images, companions, sha)) and 1 <= len(images) <= 2)
        if report["manifest"] is None:
            _pair(report["layout"], key, images, companions)
        for path, digest in zip(images, sha, strict=True):
            _check(Path(path).suffix.lower() in _IMAGES)
            _check(re.fullmatch("[0-9a-f]{64}", digest))
            _check(hashes.setdefault(path, digest) == digest)
        for path in images + companions:
            _check(valid_path(path) and path not in (_LABELS, report["manifest"]))
            _check(roles.setdefault(path, role) == role and len(roles) <= _LIMIT)
    _check(len(groups) == report["groups"] and set(groups) == set(range(len(groups))))
    _check(counts.keys() == _ROLES.keys() and dict(counts) == report["counts"])
    _check(all(type(c) is int for c in report["counts"].values()))
    return rows, roles, hashes, dict(counts)


def _encode(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _rasters(value):
    if isinstance(value, list):
        for child in value:
            yield from _rasters(child)
    elif isinstance(value, dict):
        if value.keys() == {"path"}:
            yield "images/" + value["path"]
        else:
            for child in value.values():
                yield from _rasters(child)


def _check_groups(report: dict, indexed: dict, rows: dict) -> None:
    """Verify the exact connected components so invented group merges cannot alter rarity."""
    parents = {key: key for key in rows}
    first = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def link(key, field, value):
        other = first.setdefault((field, value), key)
        _check(rows[key]["group"] == rows[other]["group"])
        parents[root(key)] = root(other)

    fields = set(report["group_fields"])
    for key, assignment in rows.items():
        for digest in assignment["sha256"]:
            link(key, "image-bytes", digest)
        for path in assignment["images"] + assignment["companions"]:
            link(key, "shared-asset", path)
        row = indexed.get(key, {})
        _check(_GROUPS.intersection(row) <= fields)
        for field in fields:
            if field == "parent":
                parent = Path(assignment["images"][0]).parent
                _check(parent.parts)
                link(key, field, parent)
                continue
            value = row[field]
            _check(type(value) in (str, int) and 0 < len(str(value).strip()) <= 512)
            if report["layout"] == "khai" and field == "group_id":
                _check(str(value) == assignment["sha256"][0])
            link(key, field, str(value))
    _check(len({root(key) for key in rows}) == report["groups"])


def _check_coverage(report: dict, indexed: dict, rows: dict) -> None:
    """Recount sample-level labels from reviewed input bytes before exposing aggregate coverage."""
    classes = {role: Counter() for role in _ROLES}
    support: dict[str, set[int]] = {}
    total = 0
    for key, row in indexed.items():
        values = row[report["stratify_by"]]
        _check(isinstance(values, list))
        total += len(values)
        _check(total <= 2_000_000)
        labels = set()
        for value in values:
            _check(type(value) in (int, str))
            label = str(value)
            _check(len(label) <= 512 and label.strip())
            labels.add(label)
            # Three independent groups suffice for this statistic. Bound the per-label memory.
            groups = support.setdefault(label, set())
            _check(len(support) <= _LIMIT)
            if len(groups) < len(_ROLES):
                groups.add(rows[key]["group"])
        classes[rows[key]["role"]].update(labels)
    _check(support)
    for role, counts in classes.items():
        reported = report["partitions"][role]["classes"]
        _check(dict(counts) == reported and all(type(v) is int for v in reported.values()))
    coverage = {
        "labels": len(support),
        "rare": sum(len(groups) < len(_ROLES) for groups in support.values()),
        **{role: len(counts) for role, counts in classes.items()},
        "all": len(set.intersection(*(set(counts) for counts in classes.values()))),
    }
    _check(report["coverage"] == coverage and all(type(v) is int for v in report["coverage"].values()))
    _check((_MISSING in report["warnings"]) == (coverage["all"] < coverage["labels"]))
    _check((_RARE in report["warnings"]) == (coverage["rare"] > 0))


def _annotations(raw: bytes, report: dict, rows: dict):
    """Authenticate the worker's filtered manifests against the original annotations and assignments."""
    khai = report["manifest"] == "annotations.jsonl"
    if khai:
        _check(report["layout"] == "khai")
        records = [json.loads(line.decode(), object_pairs_hook=_unique) for line in raw.splitlines()]
    else:
        _check(report["layout"] == "coco")
        coco = json.loads(raw.decode(), object_pairs_hook=_unique)
        records = coco["images"]
    indexed = {}
    for row in records:
        _check(not _ROLE_KEYS.intersection(k.strip().lower() for k in row))
        key = str(row.get("sample_id", row.get("image_id")) if khai else row["id"])
        images = rows[key]["images"]
        path = row["file_name"]
        if khai:
            expected = ["images/" + row[k] for k in ("file_name", "right_file_name") if k in row]
            assets = set(_rasters({k: v for k, v in row.items() if k != "embedding"}))
            embedding = row.get("embedding")
            if isinstance(embedding, dict) and "path" in embedding:
                assets.add(embedding["path"])
            _check(images == expected and rows[key]["companions"] == sorted(assets))
        else:
            _check(images in ([path], ["images/" + path]) and not rows[key]["companions"])
        _check(key not in indexed)
        indexed[key] = row
    _check(rows.keys() == indexed.keys())
    _check_groups(report, indexed, rows)
    if "stratify_by" in report:
        _check_coverage(report, indexed, rows)
    for role in _ROLES:
        selected = [indexed[k] for k in sorted(rows) if rows[k]["role"] == role]
        if khai:
            text = "".join(_encode(row) + "\n" for row in selected)
        else:
            ids = {r["id"] for r in selected}
            annotations = [a for a in coco["annotations"] if a["image_id"] in ids]
            text = _encode({**coco, "images": selected, "annotations": annotations}) + "\n"
        content = text.encode()
        _check(report["annotation_sha256"][role] == hashlib.sha256(content).hexdigest())
        yield role, content


def _write(target, path, reader, cancelled, limit):
    """Create a private regular file. All components are relative to pinned directories."""
    checksum = hashlib.sha256()
    with ExitStack() as stack:
        *parents, leaf = path.split("/")
        for part in parents:
            try:
                os.mkdir(part, mode=0o700, dir_fd=target)
                _check(next(limit) < _LIMIT)
            except FileExistsError:
                pass
            target = stack.enter_context(_child(target, part))
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_EXCL
        with os.fdopen(os.open(leaf, flags, 0o600, dir_fd=target), "wb") as output:
            while chunk := reader.read(1024**2):
                _cancelled(cancelled)
                output.write(chunk)
                checksum.update(chunk)
    return checksum.hexdigest()


def _populate(target, archive, report, dataset_id, cancelled):
    rows, roles, hashes, counts = _index(report, dataset_id)
    manifest = report["manifest"]
    if manifest is not None:
        _check(valid_path(manifest) and manifest != _LABELS)
        _check(manifest == "annotations.jsonl" or manifest.endswith(".json"))
        _check(report["annotation_sha256"].keys() == _ROLES.keys())
    else:
        _check(report["annotation_sha256"] == {})
        _check_groups(report, {}, rows)
    names, size, directories = set(), 0, count()
    for member in archive:
        _cancelled(cancelled)
        name = member.name
        _check(valid_path(name) and name.count("/") <= 64 and name not in names and len(names) < _LIMIT)
        folders = name.split("/") if member.isdir() else name.split("/")[:-1]
        _check(not _PARTITIONS.intersection(part.lower() for part in folders))
        names.add(name)
        if member.isdir():
            _check(member.size == 0)
            continue
        _check(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None)
        size += member.size
        _check(0 <= member.size and size <= MAX_FILE_BYTES)
        with archive.extractfile(member) as reader:
            if name == manifest:
                _check(member.size <= 64 * 1024**2)
                for role, text in _annotations(reader.read(), report, rows):
                    _write(target, f"{_ROLES[role]}/{name}", io.BytesIO(text), cancelled, directories)
                manifest = None
            elif name == _LABELS:
                _check(member.size <= 4 * 1024**2)
                data = reader.read()
                _check(isinstance(json.loads(data.decode(), object_pairs_hook=_shared_map), (dict, list)))
                for folder in _ROLES.values():
                    _write(target, f"{folder}/{name}", io.BytesIO(data), cancelled, directories)
            else:
                role = roles.pop(name)
                actual = _write(target, f"{_ROLES[role]}/{name}", reader, cancelled, directories)
                if name in hashes:
                    _check(member.size and actual == hashes[name])
    _check(not roles and manifest is None)
    return counts


def publish_split(
    artifacts: TargetStore, owner: str, dataset_id: str, report_id: str,
    store: DirectoryRef, name: str, cancelled: threading.Event,
    *, ratios: tuple[int, ...] = (80, 10, 10), seed: int = 42,
    group_by: str | list[str] | None = None, stratify_by: str | None = None,
) -> dict:
    """Resolve only the session's verified input and report. Commit the three roles together."""
    _cancelled(cancelled)
    _check(valid_path(name) and "/" not in name)
    root = Path(store.path) / name
    try:
        report_path = artifacts.resolve(owner, report_id)
        _check(report_path.stat().st_size <= 128 * 1024**2)
        report = json.loads(report_path.read_bytes().decode(), object_pairs_hook=_unique)
        _check(report["ratios"] == list(ratios) and report["seed"] == seed)
        _check_fields(report, split_group_fields(group_by, stratify_by), stratify_by)
        _cancelled(cancelled)
        source = artifacts.resolve(owner, dataset_id)
        _check(source.stat().st_size <= MAX_FILE_BYTES)
        with (
            new_dataset(store, name, cancelled) as target,
            _Source(io.FileIO(source, "rb")) as reader,
            tarfile.open(fileobj=reader, mode="r:") as archive,
        ):
            counts = _populate(target, archive, report, dataset_id, cancelled)
    except KhaiError:
        raise
    except (
        OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
        RecursionError, tarfile.TarError,
    ):
        raise ValidationError("invalid_dataset_split", "Invalid source archive or split report") from None
    return {
        "data_root": str(root),
        "split_paths": {role: str(root / folder) for role, folder in _ROLES.items()},
        "counts": counts,
        "warnings": report["warnings"],
        **({"coverage": report["coverage"]} if stratify_by is not None else {}),
    }
