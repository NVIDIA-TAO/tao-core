# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check data role folders before a DEFT request: the layout, unique sample ids and no overlap between roles.

Usage:
    python3 check_dataset_layout.py proxy=/data/pas/proxy mining_pool=/data/pas/pool benchmark=/data/pas/bench

Each role folder must hold ``annotations.jsonl`` (one JSON object per line) and ``images/``. The script
checks, per role, that every row is a JSON object with a non-empty id (``--id-key``, default ``sample_id``)
and an image file name (``--file-key``, default ``file_name``) that exists under ``images/``, and that ids
are unique. Across roles it checks that no sample id and no image content (SHA-256 of the file) is in two
roles; the proxy set against the mining pool is reported on its own line. It prints a summary and every
problem, and exits 1 when there is a problem, 2 on bad arguments. Standard library only; it reads, never
writes.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

MANIFEST = "annotations.jsonl"
IMAGES = "images"
MAX_LISTED = 10  # problems of one kind printed in full; the rest are counted


def digest(path: Path) -> str:
    """SHA-256 of a file's content."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def read_role(role: str, folder: Path, id_key: str, file_key: str, hash_images: bool):
    """One role's ids, image digests and problems: ``(ids, digests, problems, rows)``."""
    problems, ids, digests, rows = [], {}, {}, 0
    manifest, images = folder / MANIFEST, folder / IMAGES
    if not manifest.is_file():
        problems.append(f"{role}: {manifest} is missing")
    if not images.is_dir():
        problems.append(f"{role}: {images}/ is missing")
    if problems:
        return ids, digests, problems, rows
    root = images.resolve()
    with manifest.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows += 1
            where = f"{role}: {MANIFEST} line {number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                problems.append(f"{where}: not JSON ({error.msg})")
                continue
            if not isinstance(row, dict):
                problems.append(f"{where}: not a JSON object")
                continue
            sample = row.get(id_key)
            if sample is None or str(sample) == "":
                problems.append(f"{where}: no {id_key!r}")
            else:
                sample = str(sample)
                if sample in ids:
                    problems.append(f"{where}: {id_key} {sample!r} repeats line {ids[sample]}")
                else:
                    ids[sample] = number
            name = row.get(file_key)
            if not isinstance(name, str) or not name:
                problems.append(f"{where}: no {file_key!r}")
                continue
            image = (images / name).resolve()
            if root not in image.parents:
                problems.append(f"{where}: {file_key} {name!r} is outside {IMAGES}/")
            elif not image.is_file():
                problems.append(f"{where}: {IMAGES}/{name} does not exist")
            elif hash_images:
                digests.setdefault(digest(image), name)
    return ids, digests, problems, rows


def overlaps(roles: dict) -> tuple[list[str], list[str]]:
    """Problems for ids and image contents shared by two roles, and the proxy / mining-pool summary line."""
    problems, summary = [], []
    names = sorted(roles)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared_ids = sorted(set(roles[first]["ids"]) & set(roles[second]["ids"]))
            shared_images = sorted(set(roles[first]["digests"]) & set(roles[second]["digests"]))
            for sample in shared_ids[:MAX_LISTED]:
                problems.append(f"{first} and {second} share sample id {sample!r}")
            for key in shared_images[:MAX_LISTED]:
                a, b = roles[first]["digests"][key], roles[second]["digests"][key]
                problems.append(f"{first} and {second} share an image: {first}/{a} = {second}/{b}")
            hidden = max(0, len(shared_ids) - MAX_LISTED) + max(0, len(shared_images) - MAX_LISTED)
            if hidden:
                problems.append(f"{first} and {second}: {hidden} more shared ids or images not listed")
            if {first, second} == {"proxy", "mining_pool"}:
                summary.append(
                    f"proxy vs mining_pool: {len(shared_ids)} shared ids, {len(shared_images)} shared images"
                )
    return problems, summary


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roles", nargs="+", help="role=folder, e.g. proxy=/data/proxy")
    parser.add_argument("--id-key", default="sample_id", help="the row's sample id field (default sample_id)")
    parser.add_argument(
        "--file-key", default="file_name", help="the row's image file field (default file_name)"
    )
    parser.add_argument("--no-digest", action="store_true", help="skip the image content comparison")
    args = parser.parse_args(argv)
    folders = {}
    for item in args.roles:
        role, sep, folder = item.partition("=")
        if not sep or not role or not folder or role in folders:
            parser.error(f"expected distinct role=folder pairs, got {item!r}")
        folders[role] = Path(folder)
    roles, problems = {}, []
    for role, folder in folders.items():
        ids, digests, found, rows = read_role(role, folder, args.id_key, args.file_key, not args.no_digest)
        roles[role] = {"ids": ids, "digests": digests}
        problems += found
        print(f"{role}: {rows} rows, {len(ids)} unique ids, {len(digests)} distinct images ({folder})")
    shared, summary = overlaps(roles)
    problems += shared
    for line in summary:
        print(line)
    if "proxy" in roles and "mining_pool" in roles and args.no_digest:
        print("note: image contents not compared (--no-digest)")
    for problem in problems:
        print(f"PROBLEM {problem}")
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
