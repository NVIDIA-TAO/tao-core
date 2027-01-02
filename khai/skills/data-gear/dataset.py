# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect, normalize or split a mounted dataset inside the existing script sandbox."""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MAX_BYTES = 4 * 1024**3
MAX_METADATA = 64 * 1024**2
MAX_ENTRIES = 100_000
IMAGES = {".jpg", ".jpeg", ".bmp", ".ppm", ".webp", ".png", ".tif", ".tiff"}
PARTITIONS = {
    "train",
    "training",
    "val",
    "valid",
    "validation",
    "test",
    "testing",
    "proxy",
    "benchmark",
    "mining_pool",
    "calibration",
    "holdout",
}
ROLE_KEYS = {"split", "splits", "partition", "partitions", "subset", "subsets", "fold", "folds"}
AUTO_GROUPS = {"identity", "subject_id", "patient_id", "scene_id", "sequence_id", "video_id", "group_id"}
UUID = re.compile(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")


class Invalid(ValueError):
    """A safe diagnostic that never echoes an annotation or member name."""


def check(condition: object, message: str) -> None:
    """Stop before producing output on incomplete or ambiguous input."""
    if not condition:
        raise Invalid(message)


def encoded(value: object) -> bytes:
    """Reject non-finite numbers and serialize deterministically."""
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def unique(pairs: list) -> dict:
    """Do not silently discard repeated keys in a manifest."""
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate metadata key.")
    return result


def shared_map(value: object) -> bool:
    """A map copied to every role must not contain a reverse membership index."""
    if isinstance(value, list):
        return all(map(shared_map, value))
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (dict, list)) and key.strip().lower() in ROLE_KEYS | {"image_ids"}:
                return False
            if not shared_map(child):
                return False
    return True


def checksum(stream, target=None) -> str:
    """Hash a stream in bounded chunks."""
    result = hashlib.sha256()
    while chunk := stream.read(1024**2):
        result.update(chunk)
        if target is not None:
            target.write(chunk)
    return result.hexdigest()


def regular_name(name: str) -> bool:
    """Match the portable relative paths accepted by the split driver."""
    return (
        0 < len(name) <= 512
        and name.count("/") <= 64
        and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,254}", part) for part in name.split("/"))
    )


@dataclass(frozen=True)
class Asset:
    """A source file whose contents must still match when copied or parsed."""

    path: Path
    size: int
    digest: str

    def read(self) -> bytes:
        """Read previously bounded metadata, rejecting a changed file."""
        with _open_file(self.path, self.size) as stream:
            data = stream.read(self.size + 1)
        check(hashlib.sha256(data).hexdigest() == self.digest, "Metadata changed during preparation.")
        return data

    def copy(self, destination: Path) -> None:
        """Copy a regular file into the private staging tree and verify its contents."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _open_file(self.path, self.size) as source, destination.open("xb") as target:
            check(checksum(source, target) == self.digest, "Data changed during preparation.")


def _open_file(path: Path, size: int):
    # Do not follow a link or block opening a special file substituted after inspection.
    def opener(name, flags):
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            os.close(fd)
            raise Invalid("Expected a single regular file of the original size.")
        return fd

    return open(path, "rb", opener=opener)


def inventory(root: Path) -> dict[str, Asset]:
    """Read a bounded mounted tree. Never follow links or skip unreadable children."""
    members, pending = {}, [root]
    total = count = 0
    while pending:
        folder = pending.pop()
        check(stat.S_ISDIR(folder.lstat().st_mode), "Expected a mounted dataset folder.")
        for path in folder.iterdir():
            name = path.relative_to(root).as_posix()
            count += 1
            check(regular_name(name) and count <= MAX_ENTRIES, "Unsafe path or too many entries.")
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                check(path.name.lower() not in PARTITIONS, "Preserve existing partition folders.")
                pending.append(path)
                continue
            check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Only regular files are allowed.")
            total += info.st_size
            check(total <= MAX_BYTES, "Dataset exceeds the input limit.")
            with _open_file(path, info.st_size) as stream:
                members[name] = Asset(path, info.st_size, checksum(stream))
    check(members, "Empty dataset.")
    return members


def fingerprint(members: dict[str, Asset]) -> str:
    """Identify a folder by the sorted relative paths and SHA-256 of its files."""
    digest = hashlib.sha256()
    for name, asset in sorted(members.items()):
        digest.update(encoded([name, asset.digest]) + b"\n")
    return digest.hexdigest()


def check_paths(names: Collection[str]) -> None:
    """Reject file/directory collisions both before and after remapping paths."""
    for name in names:
        check(not any(str(p) in names for p in PurePosixPath(name).parents), "File and directory collision.")


def read_index(member: Asset) -> object:
    """Read a bounded JSON, JSON Lines, CSV or TSV annotation file."""
    check(0 < member.size <= MAX_METADATA, "Empty annotation file or larger than 64 MiB.")
    text = member.read().decode("utf-8-sig")
    suffix = member.path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        rows = csv.reader(
            io.StringIO(text, newline=""), delimiter="," if suffix == ".csv" else "\t", strict=True
        )
        header = next(rows, [])
        check(header and all(header) and len(header) == len(set(header)), "Invalid table header.")
        result = []
        for row in rows:
            check(len(result) < MAX_ENTRIES and len(row) == len(header), "Invalid table length or row width.")
            result.append(dict(zip(header, row)))
        return result
    if suffix == ".jsonl":
        # Unicode line and paragraph separators can be part of a JSON string.
        lines = io.StringIO(text, newline=None).readlines()
        check(len(lines) <= MAX_ENTRIES, "Too many annotation rows.")
        return [json.loads(line, object_pairs_hook=unique) for line in lines]
    return json.loads(text, object_pairs_hook=unique)


@dataclass
class Dataset:
    """The structural inspection and the exact material needed for normalization."""

    layout: str
    images: list[str]
    rows: list[dict] = field(default_factory=list)
    label_map: dict | list | None = None
    exceptions: dict = field(default_factory=dict)
    statistics: dict = field(default_factory=dict)
    coco: dict | None = None
    manifest: str | None = None
    companions: dict[str, str] = field(default_factory=dict)

    @property
    def group_fields(self) -> set[str]:
        """Carry each recognized identity field through to split assignment."""
        return {key for row in self.rows for key in row if key in AUTO_GROUPS}

    @property
    def route(self) -> str:
        """Tell Intake when a separate conversion is necessary."""
        if self.layout in ("records", "reverse-index"):
            return "convert"
        return "custom" if self.layout == "unknown" else "split"


def relative(name: str) -> str:
    """Place all converted images under one images directory."""
    return name.removeprefix("images/")


def aliases(images: list[str]) -> dict:
    """Only unique full paths, relative paths and stems are valid references."""
    names = {}
    for name in images:
        for alias in (name, relative(name), PurePosixPath(name).stem):
            if names.setdefault(alias, name) != name:
                names[alias] = None
    return names


def check_partitions(row: dict) -> None:
    """Leave preassigned examples in their original roles."""
    check(not ROLE_KEYS.intersection(k.strip().lower() for k in row), "Preserve preassigned roles.")


def records(images: list[str], items: list, label_map) -> Dataset:
    """Convert unambiguous one-row-per-image tables, preserving every original column."""
    check(len(items) == len(images), "Expected one record per image.")
    names, ids, used, rows = aliases(images), set(), set(), []
    for item in items:
        check(isinstance(item, dict), "Expected object rows.")
        check_partitions(item)
        keys = item.keys() & {"file_name", "filename", "image", "image_path", "path"}
        check(len(keys) == 1, "Expected one image reference column.")
        key = keys.pop()
        name = names.get(item[key])
        check(name and name not in used, "Missing, ambiguous or repeated image reference.")
        used.add(name)
        sample = item.get("sample_id", item.get("image_id", relative(name)))
        check(
            type(sample) in (str, int) and 0 < len(str(sample).strip()) <= 512 and str(sample) not in ids,
            "Invalid or duplicate sample ID.",
        )
        ids.add(str(sample))
        check(not {"right_file_name", "embedding"}.intersection(item), "Use a paired or custom converter.")
        row = dict(item, file_name=relative(name), sample_id=sample)
        if key == "file_name" and item[key] != row[key]:
            check("original_file_name" not in item, "Reserved original file name column.")
            row["original_file_name"] = item[key]
        rows.append(row)
    return Dataset("records", images, rows, label_map)


def reverse_index(images: list[str], data: dict) -> Dataset:
    """Invert grouped label-to-image lists without losing repeated references or their order."""
    names = aliases(images)
    result = Dataset("reverse-index", images, label_map={})
    refs, attributes = defaultdict(list), defaultdict(dict)
    stale, unmatched, counted = [], {}, []
    scalar_fields = set()
    check_partitions(data)
    total = 0
    for category, entries in sorted(data.items()):
        check(isinstance(entries, dict) and entries, "Unsupported label collection.")
        if all(type(value) in (str, int) for value in entries.values()):
            # Crosswalks belong to the individual row, never to a shared label map.
            matched = 0
            for alias, value in entries.items():
                check(alias not in names or names[alias] is not None, "Ambiguous image attribute key.")
                name = names.get(alias)
                if name is None:
                    unmatched.setdefault(category, {})[alias] = value
                    continue
                check(category not in attributes[name], "Duplicate attribute for an image.")
                attributes[name][category] = [alias, value]
                matched += 1
            check(matched, "Unrecognized index section.")
            if category in AUTO_GROUPS:
                check(matched == len(images), "Incomplete automatic grouping field.")
            if matched == len(images) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", category):
                scalar_fields.add(category)
            continue
        for label, entry in sorted(entries.items()):
            check(
                isinstance(entry, dict)
                and "image_ids" in entry
                and entry.keys() <= {"image_ids", "captions", "count"},
                "Unsupported label fields.",
            )
            ids = entry["image_ids"]
            check(
                isinstance(ids, list)
                and isinstance(entry.get("captions", []), list)
                and all(isinstance(c, str) for c in entry.get("captions", [])),
                "Invalid membership list.",
            )
            check(type(entry.get("count", 0)) is int, "Invalid count.")
            token = str(len(result.label_map))
            result.label_map[token] = {
                "category": category,
                "label": label,
                **{k: v for k, v in entry.items() if k == "captions"},
            }
            if "count" in entry:
                counted.append(token)
                if entry["count"] != len(ids):
                    stale.append([token, entry["count"], len(ids)])
            for pos, alias in enumerate(ids):
                name = names.get(str(alias))
                check(type(alias) in (str, int) and name, "Missing or ambiguous label reference.")
                refs[name].append([token, pos, alias])
                total += 1
                check(total <= 2_000_000, "Too many label references.")
    check(result.label_map and total, "No label memberships.")
    for name in images:
        row = {
            "file_name": relative(name),
            "sample_id": relative(name),
            "label_refs": refs[name],
            "labels": sorted({ref[0] for ref in refs[name]}),
        }
        if name in attributes:
            row["attributes"] = attributes[name]
            # Only complete crosswalks can identify groups. Never override a KHAI row field.
            for key in (
                scalar_fields
                - row.keys()
                - {"embedding", "right_file_name", "parent", "label", "category_id"}
            ):
                row[key] = attributes[name][key][1]
        result.rows.append(row)
    result.exceptions = {"stale_counts": stale, "unmatched_attributes": unmatched, "counted_labels": counted}
    result.statistics = {
        "references": total,
        "labels": len(result.label_map),
        "empty_labels": len(result.label_map)
        - len({token for row in result.rows for token in row["labels"]}),
        "unlabeled": sum(not r["labels"] for r in result.rows),
        "stale_counts": len(stale),
        "unmatched_attributes": sum(map(len, unmatched.values())),
    }
    return result


def describe(members: dict[str, Asset]) -> Dataset:
    """Classify common layouts. Final native validation remains with the split driver."""
    label_map = None
    if "label_map.json" in members:
        check(members["label_map.json"].size <= 4 * 1024**2, "Label map exceeds 4 MiB.")
        label_map = read_index(members["label_map.json"])
        check(isinstance(label_map, (list, dict)), "Invalid label map.")
        check(shared_map(label_map), "Use a dedicated annotation file for image memberships.")
    names = set(members) - {"label_map.json"}
    manifests = [n for n in names if PurePosixPath(n).suffix.lower() in (".json", ".jsonl", ".csv", ".tsv")]
    images = sorted(
        n for n in names if PurePosixPath(n).suffix.lower() in IMAGES and not n.startswith("masks/")
    )
    check(images and all(members[n].size for n in images), "Missing or empty image files.")
    if not manifests:
        for side in ("labels", "masks"):
            if any(n.startswith(side + "/") for n in names):
                extensions = {".txt"} if side == "labels" else {".png", ".tif", ".tiff"}
                if any(
                    PurePosixPath(n).suffix.lower() not in extensions
                    for n in names
                    if n.startswith(side + "/")
                ):
                    return Dataset("unknown", images)
                pairs = {PurePosixPath(relative(n)).with_suffix(""): n for n in images}
                companions = {
                    PurePosixPath(n).relative_to(side).with_suffix(""): n
                    for n in names
                    if n.startswith(side + "/")
                }
                check(
                    all(n.startswith("images/") for n in images)
                    and pairs.keys() == companions.keys()
                    and len(pairs) == len(images)
                    and len(names) == 2 * len(images),
                    "Invalid image pairs.",
                )
                return Dataset(
                    side, images, companions={name: companions[key] for key, name in pairs.items()}
                )
        depths = {relative(n).count("/") for n in images}
        if len({n.startswith("images/") for n in images}) != 1:
            return Dataset("unknown", images)
        if len(images) == len(names) and depths in ({0}, {1}):
            return Dataset("images" if depths == {0} else "class-folders", images)
        return Dataset("unknown", images)
    if len(manifests) != 1:
        return Dataset("unknown", images)
    manifest = manifests[0]
    data = read_index(members[manifest])
    if isinstance(data, dict) and {"images", "categories", "annotations"} <= data.keys():
        for row in data["images"]:
            check_partitions(row)
        return Dataset("coco", images, data["images"], label_map, coco=data, manifest=manifest)
    if (
        manifest == "annotations.jsonl"
        and data
        and all(
            isinstance(row, dict)
            and "file_name" in row
            and ("image_id" in row or "sample_id" in row)
            and "images/" + str(row["file_name"]) in members
            for row in data
        )
    ):
        for row in data:
            check_partitions(row)
        return Dataset("khai", images, data, label_map, manifest=manifest)
    if len(images) + 1 != len(names):
        return Dataset("unknown", images)
    if isinstance(data, list):
        dataset = records(images, data, label_map)
    elif isinstance(data, dict) and any(
        isinstance(v, dict) and any(isinstance(e, dict) and "image_ids" in e for e in v.values())
        for v in data.values()
    ):
        check(label_map is None, "Cannot merge label maps.")
        check(not PARTITIONS.intersection(k.strip().lower() for k in data), "Preserve partitioned indexes.")
        dataset = reverse_index(images, data)
    else:
        return Dataset("unknown", images)
    destinations = {relative(n) for n in images}
    check(len(destinations) == len(images), "Conflicting destination names.")
    check_paths(destinations)
    # Offer filename-derived grouping only when explicitly selected after review.
    prefixes = [PurePosixPath(n).stem.split("_", 1)[0] for n in images]
    if any(UUID.fullmatch(p) for p in prefixes) and not any("uuid_prefix" in row for row in dataset.rows):
        for row in dataset.rows:
            prefix = PurePosixPath(row["file_name"]).stem.split("_", 1)[0]
            row["uuid_prefix"] = prefix.lower() if UUID.fullmatch(prefix) else "unknown"
        dataset.statistics["unknown_uuid_prefix"] = sum(r["uuid_prefix"] == "unknown" for r in dataset.rows)
    return dataset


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
            and key not in AUTO_GROUPS
            and sum(map(len, values)) <= 2_000_000
            and len({str(t) for v in values for t in v}) <= 100_000
        ):
            labels.append(key)
    return scalar, labels


def inspect_dataset(members: dict[str, Asset], dataset: Dataset, source: str, output: Path) -> dict:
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
        "schema": "khai.dataset-inspection.v2",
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
    # The live preview is limited to 4096 characters. Keep the full schema in the private report.
    report["group_candidates"] = dict(list(fields.items())[:12])
    report["multilabel_candidates"] = report["multilabel_candidates"][:12]
    report["more_fields"] = len(fields) > 12 or len(labels) > 12
    return report


def convert(members: dict[str, Asset], dataset: Dataset, source: str, output: Path) -> dict:
    """Write a complete normalized folder and keep exceptions outside it."""
    check(dataset.route == "convert", "Use inspection to choose the correct layout.")
    normalized = output / "normalized"
    normalized.mkdir()
    rows = sorted(dataset.rows, key=lambda row: row["file_name"])
    with (normalized / "annotations.jsonl").open("xb") as manifest:
        for row in rows:
            manifest.write(encoded(row) + b"\n")
            check(manifest.tell() <= MAX_METADATA, "Annotation file too large.")
    if dataset.label_map is not None:
        mapping = encoded(dataset.label_map) + b"\n"
        check(len(mapping) <= 4 * 1024**2, "Label map too large.")
        (normalized / "label_map.json").write_bytes(mapping)
    for name in dataset.images:
        members[name].copy(normalized / "images" / relative(name))
    summary = {
        "schema": "khai.dataset-conversion.v2",
        "dataset_sha256": source,
        "layout": dataset.layout,
        "normalized_sha256": fingerprint(inventory(normalized)),
        "images": len(dataset.images),
        "rows": len(rows),
        **dataset.statistics,
    }
    (output / "conversion.json").write_bytes(encoded({**summary, "exceptions": dataset.exceptions}) + b"\n")
    return summary


def _publish(stage: Path, output: Path) -> None:
    # On Linux RENAME_NOREPLACE prevents even a concurrently created empty folder being replaced.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        raise OSError(ctypes.get_errno(), "Cannot publish the prepared folder.")


def main() -> None:
    """Read an existing mount and publish one new folder below a writable sandbox path."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("inspect", "convert", "split"):
        step = actions.add_parser(action, allow_abbrev=False)
        step.add_argument("--input", type=Path, required=True)
        step.add_argument("--output", type=Path, required=True)
        if action == "split":
            step.add_argument(
                "--ratios", type=int, nargs=3, default=[80, 10, 10], metavar=("TRAIN", "VAL", "TEST")
            )
            step.add_argument("--seed", type=int, default=42)
            step.add_argument(
                "--group-by", action="append", help="Repeat for independent grouping constraints."
            )
            step.add_argument(
                "--stratify-by", help="KHAI row field containing a list of label IDs to balance."
            )
    args = parser.parse_args()
    os.umask(0o077)
    check(not os.path.lexists(args.output), "Choose an unused output folder.")
    root = args.input.resolve(strict=True)
    output = args.output.parent.resolve(strict=True) / args.output.name
    check(root == args.input.absolute(), "Use a direct path without links.")
    check(not output.is_relative_to(root), "Choose a destination outside the source folder.")
    members = inventory(root)
    source = fingerprint(members)
    dataset = describe(members)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        if args.action == "inspect":
            summary = inspect_dataset(members, dataset, source, stage)
        elif args.action == "convert":
            summary = convert(members, dataset, source, stage)
            summary["data_root"] = str(output / "normalized")
        else:
            from split.split import Invalid as InvalidSplit
            from split.split import partition

            check(dataset.route == "split", "Check the layout and convert non-native data before splitting.")
            try:
                summary = partition(members, dataset, source, stage, args)
            except InvalidSplit as error:
                raise Invalid(str(error)) from None
            summary["data_root"] = str(output)
            summary["split_paths"] = {role: str(output / name) for role, name in summary.pop("roles").items()}
        _publish(stage, output)
    print(encoded(summary).decode())


if __name__ == "__main__":
    try:
        main()
    except Invalid as error:
        sys.exit(str(error))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        csv.Error,
    ):
        sys.exit("Check annotation schema, mounted dataset and writable output storage.")
