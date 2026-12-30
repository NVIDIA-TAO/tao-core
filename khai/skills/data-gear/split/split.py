# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assign a read-only dataset tar to partitions and emit a private manifest for publication."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

ROLES = ("train", "val", "test")
IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm"}
GROUPS = ("identity", "subject_id", "patient_id", "scene_id", "sequence_id", "video_id", "group_id")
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
MAX_BYTES = 4 * 1024**3
MAX_METADATA = 64 * 1024**2
MAX_REPORT = 128 * 1024**2
JSON = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Invalid(ValueError):
    """A validation error safe to print without disclosing data from the input."""


def require(condition: object, reason: str) -> None:
    """Reject unsupported inputs before reporting a successful split."""
    if not condition:
        raise Invalid(reason)


def encode(value: object) -> bytes:
    """Emit stable JSON with the original values and no non-finite numbers."""
    return JSON.encode(value).encode("utf-8")


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key.")
    return result


def _decode(raw: bytes) -> object:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    encode(value)
    return value


def _name(path: str) -> str:
    require(
        isinstance(path, str)
        and 0 < len(path) <= 512
        and path.count("/") <= 64
        and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,254}", part) for part in path.split("/")),
        "Unsafe or unsupported relative path.",
    )
    return path


def _id(value: object) -> str:
    require(type(value) in (int, str) and 0 < len(str(value).strip()) <= 512, "Invalid or missing sample ID.")
    return str(value)


def _hash(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    while data := stream.read(1024**2):
        digest.update(data)
    return digest.hexdigest()


def _index(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    entries = {}
    names = set()
    total = 0
    for item in archive:
        name = _name(item.name)
        require(name not in names and len(names) < 100_000, "Duplicate archive member or too many entries.")
        names.add(name)
        parts = name.split("/") if item.isdir() else name.split("/")[:-1]
        require(not any(p.lower() in PARTITIONS for p in parts), "Existing partition detected. Preserve it.")
        if item.isdir():
            continue
        require(
            item.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and item.sparse is None,
            "Only regular dataset files are supported.",
        )
        total += item.size
        require(item.size >= 0 and total <= MAX_BYTES, "Dataset exceeds the input limit.")
        entries[name] = item
    require(entries, "Empty input dataset.")
    for name in entries:
        require(not any(str(p) in entries for p in PurePosixPath(name).parents), "File/directory collision.")
    return entries


@dataclass
class Sample:
    """One indivisible example with all of its required files."""

    key: str
    images: tuple[str, ...]
    companions: tuple[str, ...] = ()
    label: str | None = None
    row: dict | None = None


def _folders(names: set[str]) -> tuple[str, list[Sample]]:
    sides = [side for side in ("labels", "masks") if any(n.startswith(side + "/") for n in names)]
    require(len(sides) <= 1, "Ambiguous companion layout.")
    images = sorted(n for n in names if n.startswith("images/"))
    if sides:
        side = sides[0]
        pairs = {}
        for path in sorted(n for n in names if n.startswith(side + "/")):
            relative = PurePosixPath(path.split("/", 1)[1])
            suffixes = {".txt"} if side == "labels" else {".png", ".tif", ".tiff"}
            stem = relative.with_suffix("")
            require(
                relative.suffix.lower() in suffixes and stem not in pairs, "Invalid or duplicate companion."
            )
            pairs[stem] = path
        samples = []
        for image in images:
            relative = PurePosixPath(image.split("/", 1)[1])
            companion = pairs.pop(relative.with_suffix(""), None)
            require(companion and relative.suffix.lower() in IMAGE, "Missing or ambiguous image/label pair.")
            samples.append(Sample(image, (image,), (companion,)))
        require(not pairs and samples, "Orphan labels or masks.")
        return side, samples

    images = images or sorted(names)
    prefix = "images/" if all(n.startswith("images/") for n in images) else ""
    levels = {n.removeprefix(prefix).count("/") for n in images}
    require(levels in ({0}, {1}), "Ambiguous folder structure. Supply an annotated dataset.")
    samples = []
    for image in images:
        require(
            PurePosixPath(image).suffix.lower() in IMAGE, "Unsupported data. Check the layout and labels."
        )
        label = image.removeprefix(prefix).split("/")[0] if levels == {1} else None
        samples.append(Sample(image, (image,), label=label))
    return "class-folders" if levels == {1} else "images", samples


def _raster_files(value: object):
    if isinstance(value, dict):
        if value.keys() == {"path"}:
            yield "images/" + _name(value["path"])
        else:
            for item in value.values():
                yield from _raster_files(item)
    elif isinstance(value, list):
        for item in value:
            yield from _raster_files(item)


def _khai(raw: bytes) -> list[Sample]:
    samples = []
    for line in raw.splitlines():
        row = _decode(line)
        require(isinstance(row, dict), "Expected one KHAI object per line.")
        key = _id(row.get("sample_id", row.get("image_id")))
        images = ["images/" + _name(row.get("file_name"))]
        if "right_file_name" in row:
            images.append("images/" + _name(row["right_file_name"]))
        companions = set(_raster_files({k: v for k, v in row.items() if k != "embedding"}))
        embedding = row.get("embedding")
        if isinstance(embedding, dict) and "path" in embedding:
            companions.add(_name(embedding["path"]))
        label = row.get("label", row.get("category_id"))
        samples.append(
            Sample(
                key,
                tuple(images),
                tuple(sorted(companions)),
                str(label) if type(label) in (str, int) else None,
                row,
            )
        )
    return samples


def _coco(data: dict, names: set[str]) -> list[Sample]:
    require(
        isinstance(data, dict)
        and all(
            isinstance(data.get(k), list)
            for k in (
                "images",
                "annotations",
                "categories",
            )
        ),
        "Expected COCO images, annotations and categories.",
    )
    require(
        data.keys() <= {"images", "annotations", "categories", "info", "licenses"},
        "Unsupported COCO metadata. Use the instances format.",
    )
    samples = []
    for row in data["images"]:
        path = _name(row["file_name"])
        matches = {path, "images/" + path} & names
        require(len(matches) == 1, "Missing or ambiguous COCO image.")
        samples.append(Sample(_id(row["id"]), tuple(matches), row=row))
    image_ids = {s.row["id"] for s in samples}
    category_ids = {row["id"] for row in data["categories"]}
    for category in category_ids:
        _id(category)
    require(len(category_ids) == len(data["categories"]), "Duplicate category IDs.")
    seen = set()
    for row in data["annotations"]:
        key = _id(row["id"])
        _id(row["image_id"])
        _id(row["category_id"])
        require(
            key not in seen and row["image_id"] in image_ids and row["category_id"] in category_ids,
            "Duplicate or orphan COCO annotation.",
        )
        seen.add(key)
    return samples


def _shared_map(value):
    """Reject per-image membership lists in definitions copied into every role."""
    if isinstance(value, list):
        return all(map(_shared_map, value))
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (dict, list)) and key.strip().lower() in ROLE_KEYS | {"image_ids"}:
                return False
            if not _shared_map(child):
                return False
    return True


def _samples(archive, entries):
    if "label_map.json" in entries:
        label_map = entries["label_map.json"]
        require(label_map.size <= 4 * 1024**2, "Label map exceeds 4 MiB.")
        with archive.extractfile(label_map) as stream:
            definitions = _decode(stream.read())
            require(
                isinstance(definitions, (list, dict)) and _shared_map(definitions),
                "Invalid label map. Keep image memberships in annotations.",
            )
    names = set(entries) - {"label_map.json"}
    manifests = sorted(n for n in names if n.lower().endswith((".json", ".jsonl")))
    require(len(manifests) <= 1, "Ambiguous annotations or existing splits.")
    manifest, coco = None, None
    if manifests:
        manifest = manifests[0]
        require(entries[manifest].size <= MAX_METADATA, "Annotation file exceeds 64 MiB.")
        with archive.extractfile(entries[manifest]) as stream:
            raw = stream.read()
        if manifest == "annotations.jsonl":
            layout, samples = "khai", _khai(raw)
        else:
            require(manifest.endswith(".json"), "Use annotations.jsonl for KHAI rows.")
            coco = _decode(raw)
            layout, samples = "coco", _coco(coco, names)
        names.remove(manifest)
    else:
        layout, samples = _folders(names)
    require(
        samples and len(samples) <= 100_000 and len({s.key for s in samples}) == len(samples),
        "Missing samples, duplicate sample IDs or too many samples.",
    )
    claimed = {name for sample in samples for name in (*sample.images, *sample.companions)}
    require(claimed == names, "Unreferenced assets or missing files. Check the dataset layout.")
    require(
        all(
            entries[name].size and PurePosixPath(name).suffix.lower() in IMAGE
            for s in samples
            for name in s.images
        ),
        "Empty image or unsupported image extension.",
    )
    for sample in samples:
        require(
            not ROLE_KEYS.intersection(k.strip().lower() for k in (sample.row or {})),
            "Preassigned samples must keep their existing roles.",
        )
    return layout, sorted(samples, key=lambda s: s.key), manifest, coco


def _group_fields(group_by: str | list[str] | None) -> list[str]:
    """Normalize a single field or a bounded list of independent grouping constraints."""
    if group_by is None:
        return []
    fields = [group_by] if isinstance(group_by, str) else group_by
    require(
        isinstance(fields, list)
        and 1 <= len(fields) <= 8
        and all(isinstance(f, str) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", f) for f in fields)
        and len(set(fields)) == len(fields),
        "Specify one to eight distinct grouping fields.",
    )
    return fields


def _cohorts(archive, entries, samples, group_by, layout):
    """Join exact primary/stereo duplicates and all user or metadata constraints transitively."""
    parents = list(range(len(samples)))
    seen, hashes = {}, {}
    fields = {field for field in GROUPS if any(field in (s.row or {}) for s in samples)}
    fields.update(_group_fields(group_by))
    fields = sorted(fields)

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def link(i, field, value):
        other = seen.setdefault((field, value), i)
        parents[find(i)] = find(other)

    for i, sample in enumerate(samples):
        for name in sample.images:
            if name not in hashes:
                with archive.extractfile(entries[name]) as stream:
                    hashes[name] = _hash(stream)
            link(i, "image-bytes", hashes[name])
        for name in (*sample.images, *sample.companions):
            link(i, "shared-asset", name)
        row = sample.row or {}
        for field in fields:
            if field == "parent":
                parent = PurePosixPath(sample.images[0]).parent
                require(parent.parts, "No parent group for a flat image.")
                link(i, field, str(parent))
                continue
            try:
                value = _id(row.get(field))
            except Invalid:
                raise Invalid(f"Missing or invalid grouping field '{field}'. Check every sample.") from None
            if layout == "khai" and field == "group_id":
                require(
                    value == hashes[sample.images[0]], "KHAI group_id must match the primary image SHA-256."
                )
            link(i, field, value)
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[find(i)].append(sample)
    require(len(groups) >= 3, "At least three independent sample groups are required.")
    return list(groups.values()), hashes, fields


def _quotas(count, ratios):
    """Largest remainders with one sample reserved for every requested role."""
    total = sum(ratios)
    sizes = [count * weight // total for weight in ratios]
    order = sorted(range(3), key=lambda i: -(count * ratios[i] % total))
    for i in order[: count - sum(sizes)]:
        sizes[i] += 1
    for i in range(3):
        if sizes[i] == 0:
            sizes[sizes.index(max(sizes))] -= 1
            sizes[i] = 1
    return sizes


class _Strata:
    """Per-group label histograms. One sample contributes at most once per label."""

    def __init__(self, groups: list[list[Sample]], field: str) -> None:
        self.counts = {}
        self.totals = Counter()
        self.support = Counter()
        entries = 0
        for group in groups:
            counts = Counter()
            for sample in group:
                values = sample.row.get(field)
                require(isinstance(values, list), "Every row needs a list in the stratification field.")
                entries += len(values)
                require(entries <= 2_000_000, "Too many stratification entries.")
                labels = set()
                for value in values:
                    require(
                        type(value) in (str, int) and str(value).strip() and len(str(value)) <= 512,
                        "Invalid stratification label. Use string or integer IDs.",
                    )
                    label = str(value)
                    if label not in labels:
                        labels.add(label)
                        self.totals[label] += 1
                        require(len(self.totals) <= 100_000, "Too many distinct stratification labels.")
                counts.update(sorted(labels))
            self.counts[group[0].key] = counts
            self.support.update(counts.keys())
        require(self.support, "No labels found for stratification.")

    def coverage(self, classes: list[Counter]) -> dict[str, int]:
        """Summarize label coverage without exposing label names or sample IDs."""
        return {
            "labels": len(self.support),
            "rare": sum(n < len(ROLES) for n in self.support.values()),
            "all": len(set.intersection(*map(set, classes))),
            **{role: len(c) for role, c in zip(ROLES, classes)},
        }


def _assign(groups, samples, ratios, seed, strata=None):
    """Keep groups whole. Prefer class balance within available global capacity."""
    goals = _quotas(len(samples), ratios)
    if strata:
        # Process scarce labels first. Once even the smallest role expects two
        # groups per label, prioritize large groups to avoid stranding capacity.
        cutoff = (2 * len(samples) + min(goals) - 1) // min(goals)
        left = strata.support.copy()

    def rank(group):
        tie = hashlib.sha256(encode([seed, group[0].key])).digest()
        if strata:
            labels = strata.counts[group[0].key]
            rarest = min((left[k] for k in labels if left[k] >= 3), default=len(groups) + 1)
            return min(rarest, cutoff), -len(group), rarest, -len(labels), tie
        return -len(group), tie

    ordered = sorted(groups, key=rank)
    remaining = goals.copy()
    partitions = [[] for _ in ROLES]
    classes = [Counter() for _ in ROLES]
    totals = strata.totals if strata else Counter(s.label for s in samples if s.label is not None)
    # With independent images, cover each sufficiently large class when capacity permits.
    singletons = len(groups) == len(samples)
    if not strata and singletons and totals and min(goals) >= len(totals):
        rest = []
        for group in ordered:
            label = group[0].label
            if label is not None and totals[label] >= 3 and any(c[label] == 0 for c in classes):
                dest = next(i for i in range(3) if not classes[i][label])
                partitions[dest].extend(group)
                classes[dest][label] += 1
                remaining[dest] -= 1
            else:
                rest.append(group)
        ordered = rest

    for j, group in enumerate(ordered):
        if strata:
            labels = strata.counts[group[0].key]
            # A label is urgent when each remaining group must fill a different missing role.
            urgent = [
                k for k in labels if strata.support[k] >= 3 and left[k] <= sum(k not in c for c in classes)
            ]
            rare = [k for k in labels if strata.support[k] < 3]
            left.subtract(labels.keys())
        else:
            labels = Counter(s.label for s in group if s.label is not None)
        empty = [i for i in range(3) if not partitions[i]]
        choices = empty if len(ordered) - j == len(empty) else range(3)

        def priority(i):
            capacity = min(remaining[i] - len(group), 0)
            if strata:
                # Minimize the change in squared error divided by expected label
                # count. Omit terms common to every candidate role.
                cost = (
                    math.fsum(n * (2 * classes[i][k] + n) / totals[k] for k, n in labels.items()) / goals[i]
                )
                return (
                    capacity,
                    sum(k not in classes[i] for k in urgent),
                    sum(k not in classes[i] for k in rare),
                    -cost,
                    remaining[i],
                )
            deficit = sum(
                n * (goals[i] * totals[label] - classes[i][label] * len(samples))
                for label, n in labels.items()
            )
            return capacity, deficit, remaining[i]

        dest = max(choices, key=priority)
        partitions[dest].extend(group)
        classes[dest].update(labels)
        remaining[dest] -= len(group)

    assignments = {s.key: i for i, part in enumerate(partitions) for s in part}
    require(
        all(partitions)
        and len(assignments) == sum(map(len, partitions)) == len(samples)
        and all(len({assignments[s.key] for s in group}) == 1 for group in groups),
        "Coverage or group integrity check failed.",
    )
    return goals, partitions, classes


def _manifest(part, coco) -> str:
    if coco is None:
        return "".join(JSON.encode(s.row) + "\n" for s in part)
    images = [s.row for s in part]
    ids = {img["id"] for img in images}
    annotations = [a for a in coco["annotations"] if a["image_id"] in ids]
    return JSON.encode({**coco, "images": images, "annotations": annotations}) + "\n"


def _write_report(path: Path, report: dict) -> None:
    """Bound the UTF-8 representation, including the final newline, before publication."""
    remaining = MAX_REPORT - 1
    with path.open("xb") as stream:
        path.chmod(0o600)
        for text in JSON.iterencode(report):
            chunk = text.encode("utf-8")
            remaining -= len(chunk)
            require(remaining >= 0, "Split report exceeds 128 MiB.")
            stream.write(chunk)
        stream.write(b"\n")


def _partition(source, report, ratios, seed, group_by, stratify_by=None):
    require(source.is_file() and source.stat().st_size <= MAX_BYTES, "Use a plain dataset tar up to 4 GiB.")
    with source.open("rb") as stream:
        source_hash = _hash(stream)
    with tarfile.open(source, "r:") as archive:
        entries = _index(archive)
        layout, samples, manifest, coco = _samples(archive, entries)
        groups, hashes, fields = _cohorts(archive, entries, samples, group_by, layout)
        strata = None
        if stratify_by is not None:
            require(
                layout == "khai"
                and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", stratify_by)
                and stratify_by not in fields,
                "Stratification needs a separate KHAI annotation field.",
            )
            strata = _Strata(groups, stratify_by)
        goals, parts, classes = _assign(groups, samples, ratios, seed, strata)
        cohort = {s.key: k for k, group in enumerate(groups) for s in group}
        records = []
        summaries = {}
        annotations = {}
        for i, (role, part) in enumerate(zip(ROLES, parts)):
            part.sort(key=lambda s: s.key)
            if manifest:
                annotations[role] = hashlib.sha256(_manifest(part, coco).encode()).hexdigest()
            summaries[role] = {
                "samples": len(part),
                "groups": len({cohort[s.key] for s in part}),
                "target": goals[i],
                "fraction": len(part) / len(samples),
                "classes": classes[i],
            }
            records.extend(
                {
                    "id": s.key,
                    "role": role,
                    "group": cohort[s.key],
                    "images": list(s.images),
                    "companions": list(s.companions),
                    "sha256": [hashes[path] for path in s.images],
                }
                for s in part
            )
        warnings = []
        if list(map(len, parts)) != goals:
            warnings.append("Group boundaries changed the requested counts.")
        if any(set(c) != set(classes[0]) for c in classes[1:]):
            warnings.append("Some class labels are absent from one or more splits.")
        summary = {
            "schema": "khai.data-split.v1",
            "layout": layout,
            "dataset_sha256": source_hash,
            "ratios": ratios,
            "seed": seed,
            "samples": len(samples),
            "groups": len(groups),
            "group_fields": fields,
            "counts": dict(zip(ROLES, map(len, parts))),
            "warnings": warnings,
        }
        if strata:
            coverage = strata.coverage(classes)
            summary.update(stratify_by=stratify_by, coverage=coverage)
            if coverage["rare"]:
                warnings.append("Some labels occur in fewer than three independent groups.")
        _write_report(
            report,
            {
                **summary,
                "partitions": summaries,
                "assignments": records,
                "manifest": manifest,
                "annotation_sha256": annotations,
            },
        )
        return summary


def main() -> None:
    """Run as the installed default workflow or as a reviewed driver with explicit options."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--input", type=Path, default=Path("/inputs/dataset.tar"))
    parser.add_argument("--output", type=Path, default=Path("/work"))
    parser.add_argument("--ratios", type=int, nargs=3, default=[80, 10, 10], metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-by", action="append", help="Keep matching values together. Repeat for independent fields."
    )
    parser.add_argument("--stratify-by", help="KHAI row field containing a list of labels to balance.")
    args = parser.parse_args()
    require(all(1 <= n <= 1_000_000 for n in args.ratios), "Specify three positive integer weights.")
    require(0 <= args.seed < 2**64, "Specify an unsigned 64-bit seed.")
    args.output.mkdir(exist_ok=True)
    destination = args.output / "split.json"
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        report = Path(folder) / destination.name
        summary = _partition(args.input, report, args.ratios, args.seed, args.group_by, args.stratify_by)
        require(not os.path.lexists(destination), "Refusing to overwrite results.")
        report.rename(destination)
    print(encode(summary).decode())


if __name__ == "__main__":
    try:
        main()
    except Invalid as exc:
        sys.exit(str(exc))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        tarfile.TarError,
    ):
        sys.exit("Cannot split dataset. Check the archive, annotation schema and output storage.")
