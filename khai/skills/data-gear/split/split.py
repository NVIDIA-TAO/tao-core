# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Group and balance the validated files of a mounted image dataset before publication."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROLES = {"train": "training", "val": "proxy", "test": "benchmark"}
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


def _id(value: object) -> str:
    require(type(value) in (int, str) and 0 < len(str(value).strip()) <= 512, "Invalid or missing sample ID.")
    return str(value)


@dataclass
class Sample:
    """One indivisible example with all of its required files."""

    key: str
    images: tuple[str, ...]
    companions: tuple[str, ...] = ()
    label: str | None = None
    row: dict | None = None


def _raster_files(value: object):
    if isinstance(value, dict):
        if value.keys() == {"path"}:
            yield "images/" + value["path"]
        else:
            for item in value.values():
                yield from _raster_files(item)
    elif isinstance(value, list):
        for item in value:
            yield from _raster_files(item)


def _khai(rows: list[dict]) -> list[Sample]:
    samples = []
    for row in rows:
        require(isinstance(row, dict), "Expected one KHAI object per line.")
        key = _id(row.get("sample_id", row.get("image_id")))
        images = ["images/" + row["file_name"]]
        if "right_file_name" in row:
            images.append("images/" + row["right_file_name"])
        companions = set(_raster_files({k: v for k, v in row.items() if k != "embedding"}))
        embedding = row.get("embedding")
        if isinstance(embedding, dict) and "path" in embedding:
            companions.add(embedding["path"])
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
        path = row["file_name"]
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


def _samples(entries, dataset):
    names = set(entries) - {"label_map.json"}
    if dataset.layout == "khai":
        samples = _khai(dataset.rows)
    elif dataset.layout == "coco":
        samples = _coco(dataset.coco, names)
    else:
        samples = [
            Sample(
                name,
                (name,),
                (dataset.companions[name],) if name in dataset.companions else (),
                PurePosixPath(name).parent.name if dataset.layout == "class-folders" else None,
            )
            for name in dataset.images
        ]
    # Every reference must exactly match a safe, validated path from the source inventory.
    names.discard(dataset.manifest)
    require(
        samples and len(samples) <= 100_000 and len({s.key for s in samples}) == len(samples),
        "Missing samples, duplicate sample IDs or too many samples.",
    )
    claimed = {name for sample in samples for name in (*sample.images, *sample.companions)}
    require(claimed == names, "Unreferenced assets or missing files. Check the dataset layout.")
    require(
        {n for sample in samples for n in sample.images} <= set(dataset.images),
        "Unsupported image reference.",
    )
    return sorted(samples, key=lambda s: s.key)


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


def _cohorts(entries, samples, group_by, dataset):
    """Join exact primary/stereo duplicates and all user or metadata constraints transitively."""
    parents = list(range(len(samples)))
    seen, hashes = {}, {}
    fields = sorted(dataset.group_fields.union(_group_fields(group_by)))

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
            hashes[name] = entries[name].digest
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
            if dataset.layout == "khai" and field == "group_id":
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


def partition(members: dict, dataset, source_hash: str, output: Path, args) -> dict:
    """Copy each assigned asset once and write only the rows of its own partition."""
    ratios, seed, stratify_by = args.ratios, args.seed, args.stratify_by
    require(all(1 <= n <= 1_000_000 for n in ratios), "Specify three positive integer weights.")
    require(0 <= seed < 2**64, "Specify an unsigned 64-bit seed.")
    layout, manifest, coco = dataset.layout, dataset.manifest, dataset.coco
    samples = _samples(members, dataset)
    groups, hashes, fields = _cohorts(members, samples, args.group_by, dataset)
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
        folder = output / ROLES[role]
        folder.mkdir()
        for name in sorted({name for sample in part for name in (*sample.images, *sample.companions)}):
            members[name].copy(folder / name)
        if "label_map.json" in members:
            members["label_map.json"].copy(folder / "label_map.json")
        if manifest:
            content = _manifest(part, coco).encode()
            target = folder / manifest
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            annotations[role] = hashlib.sha256(content).hexdigest()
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
        "schema": "khai.data-split.v2",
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
        output / "split.json",
        {
            **summary,
            "partitions": summaries,
            "assignments": records,
            "manifest": manifest,
            "annotation_sha256": annotations,
        },
    )
    return {**summary, "roles": ROLES}
