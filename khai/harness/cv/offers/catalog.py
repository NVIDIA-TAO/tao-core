# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join declarations from configured images and report duplicate owners."""

from collections.abc import Iterable, Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

DUPLICATE_DECLARATION = "duplicate_declaration"
# the maps of a ``capabilities.gears`` entry whose names are unique across the images
_DECLARED_NAMES = (
    ("step type", "steps"),
    ("workflow", "workflows"),
    ("component", "components"),
    ("preparation", "preparations"),
)


# ---- one repo, one declaration (spec 4.2, rules 3 and 4) -----------------------------------------
def _refuse_twice(what: str, declared: Iterable[tuple[str, str]]) -> None:
    """``duplicate_declaration`` naming both images when two images declare one name (``declared``:
    ``(name, image key)`` pairs; ``what``: how the message calls the thing)."""
    owners: dict[str, str] = {}
    for name, image in declared:
        first = owners.setdefault(name, image)
        if first != image:
            raise ValidationError(
                DUPLICATE_DECLARATION,
                f"{what} {name!r} is declared by two images: {first} and {image}. An image"
                " describes only its own repo's declarations: set KHAI_DECLARES to the image's own"
                " stack in its Dockerfile and fetch its describe document again",
                {"declared": what, "name": name, "images": [first, image]},
            )


def _refuse_duplicates(found: list[tuple[str, str, Mapping[str, Any]]]) -> None:
    """Refuse a ``gear.yaml`` for one gear, a step type, a workflow id or a component that two
    images declare (``found``: ``Offers._gears()``'s ``(image key, entry name, entry)``)."""
    _refuse_twice(
        "The gear.yaml of gear",
        ((entry["gear"].get("name") or name, key) for key, name, entry in found if entry.get("gear")),
    )
    for what, declared in _DECLARED_NAMES:
        _refuse_twice(
            what.capitalize(),
            ((item, key) for key, _, entry in found for item in (entry.get(declared) or {})),
        )


def _joined(found: list[tuple[str, str, Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """The entries of ``found`` by entry name. Two images share a name only when at most one of
    them is the gear's home (``_refuse_duplicates``): the entry keeps the home's ``gear.yaml`` and
    the union of both images' step types, workflows and components."""
    gears: dict[str, dict[str, Any]] = {}
    for _, name, entry in found:
        if name not in gears:
            gears[name] = dict(entry)
            continue
        joined = gears[name]
        joined["gear"] = joined.get("gear") or entry.get("gear")
        for _, declared in _DECLARED_NAMES:
            joined[declared] = {**(joined.get(declared) or {}), **(entry.get(declared) or {})}
    return gears


def _joined_digests(
    found: list[tuple[str, str, Mapping[str, Any]]],
    code: ErrorCode,
    what: str,
    document_key: str = "contract",
) -> dict[str, dict[str, Any]]:
    """The digest-identified entries of ``found`` by entry id (``{sha256, <document_key>}``
    documents, e.g. ``capabilities.tasks``): the first image's entry keeps ``{"sha256",
    document, "image"}``; the same id under a different digest is ``code``
    (``task_digest_conflict`` / ``metric_digest_conflict``) naming the images and both digests."""
    joined: dict[str, dict[str, Any]] = {}
    for key, entry_id, entry in found:
        sha256 = entry.get("sha256")
        if entry_id not in joined:
            joined[entry_id] = {
                "sha256": sha256,
                document_key: entry.get(document_key),
                "image": key,
            }
            continue
        known = joined[entry_id]
        if known["sha256"] != sha256:
            raise ValidationError(
                code.value,
                f"The {what} {entry_id!r} is published by {known['image']} and {key} under "
                f"different digests: {known['sha256']} and {sha256}",
                {
                    "id": entry_id,
                    "images": [known["image"], key],
                    "digests": [known["sha256"], sha256],
                },
            )
    return joined
