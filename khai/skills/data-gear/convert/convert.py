# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize approved image tables and reverse indexes without extracting the input archive."""

import hashlib
import io
import json
import tarfile


def _encode(value):
    return (
        json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _add(archive, name, stream, size):
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o600
    archive.addfile(info, stream)


def convert(archive, members, dataset, source, output):
    """Emit an internal split input and retain exceptions in a separate private report."""
    if dataset.route != "convert":
        raise ValueError("Use inspection to choose the correct route")
    images = {name.removeprefix("images/"): name for name in dataset.images}
    if len(images) + 2 > 100_000 or any(len(name) + 7 > 512 or name.count("/") >= 64 for name in images):
        raise ValueError("Too many images or invalid output names")
    rows = sorted(dataset.rows, key=lambda row: row["file_name"])
    if len(rows) != len(images) or set(images) != {row["file_name"] for row in rows}:
        raise ValueError("Incorrect image coverage")
    manifest = io.BytesIO()
    for row in rows:
        manifest.write(_encode(row))
        if manifest.tell() > 64 * 1024**2:
            raise ValueError("Annotation file too large")
    label_map = b"" if dataset.label_map is None else _encode(dataset.label_map)
    if len(label_map) > 4 * 1024**2:
        raise ValueError("Label map too large")

    normalized = output / "normalized.tar"
    with tarfile.open(normalized, "x:") as target:
        size = manifest.tell()
        manifest.seek(0)
        _add(target, "annotations.jsonl", manifest, size)
        if label_map:
            _add(target, "label_map.json", io.BytesIO(label_map), len(label_map))
        for name, original in sorted(images.items()):
            item = members[original]
            with archive.extractfile(item) as stream:
                _add(target, "images/" + name, stream, item.size)
    if normalized.stat().st_size > 4 * 1024**3:
        raise ValueError("Converted archive too large")
    digest = hashlib.sha256()
    with normalized.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
    summary = {
        "schema": "khai.dataset-conversion.v1",
        "dataset_sha256": source,
        "layout": dataset.layout,
        "normalized_sha256": digest.hexdigest(),
        "images": len(images),
        "rows": len(rows),
        **dataset.statistics,
    }
    (output / "conversion.json").write_bytes(_encode({**summary, "exceptions": dataset.exceptions}))
    return summary


if __name__ == "__main__":
    run(convert)  # noqa: F821 - supplied by the card's reviewed dataset.py prelude
