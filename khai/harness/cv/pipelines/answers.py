# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The answers of a user to the questions of a pipeline.

KHAI checks each of them before the user sees a proposal: a plain value against the rule of its question, and
a file or a folder by looking for it. A file is pinned by its SHA-256, so the plan reads exactly the one that
the user has approved.

Files and folders have to be in the site's stores. A step sees nothing else of the gateway's machine. It also
keeps a request from naming a file that is not for its steps, such as the one with the gateway's own keys:
what a program says about its inputs can end up in the chat.
"""

import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError
from khai.core.workflow.cards import FOLDER_FORMAT
from khai.core.workflow.values import shown, value_problem
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.site_files import file_digest, folder_problem, into_store, is_readable, local_path
from khai.harness.cv.stores import Stores
from khai.harness.workflow.words import listed

FILE_CHANGED = "file_changed"
Questions = Mapping[str, Mapping[str, Any]]  # the rule of each question by its whole name


@dataclass(frozen=True)
class Answers:
    """What a request answers, completed and checked. ``values``: each answer by the whole name of its
    question, in the order of the questions; a question that stays open is not there. ``filled``: one line for
    each answer that is the default of its question. ``files``: the ``path``, ``sha256`` and ``size_bytes`` of
    each answer that is a file. ``issues``: what is wrong; with any, ``files`` is not complete."""

    values: Mapping[str, Any]
    filled: tuple[str, ...]
    files: Mapping[str, Mapping[str, Any]]
    issues: tuple[str, ...]


def read_answers(
    asks: Questions, given: Mapping[str, Any], stores: Stores, *, name: str, place: str = "values"
) -> Answers:
    """The answers that a request gives (``given``, in the groups of the questions), with the defaults.
    ``asks``: the questions. ``name``: whose they are, for the user. ``place``: where the answers are in the
    request."""
    values, issues, unclear = _given(asks, given, name, place)
    filled, where = [], partial(_place, place)
    for one, rule in asks.items():
        if one in values:
            problem = None if "format" in rule else value_problem(values[one], rule)
            if problem:
                issues.append(f"{where(one)}: {problem}")
        elif "default" in rule:
            values[one] = rule["default"]
            line = f"{place.replace('/', '.')}.{one} = {json.dumps(rule['default'])}"
            filled.append(f"{line} (the default of {name})")
        elif rule["required"] and one.partition(".")[0] not in unclear:
            what = f": {rule['description']}" if rule.get("description") else ""
            issues.append(f"{where(one)}: {name} needs {_wanted(rule)}{what}")
    values = {one: values[one] for one in asks if one in values}
    places = place_problems(asks, values, stores)
    files = {one: _file(value) for one, value in values.items() if _is_file(asks[one]) and one not in places}
    issues += [f"{where(one)}: {problem}" for one, problem in places.items()]
    return Answers(values, tuple(filled), files, tuple(issues))


def place_problems(asks: Questions, answers: Mapping[str, Any], stores: Stores) -> dict[str, str]:
    """Why the steps of a pipeline could not read some of the files and folders in ``answers``, by the name of
    the question. ``asks``: its questions."""
    found: dict[str, str] = {}
    outside: dict[str, str] = {}
    for name, rule in asks.items():
        value = answers.get(name)
        if value is None or "format" not in rule:
            continue
        is_folder = rule["format"] == FOLDER_FORMAT
        problem = _unreadable(value, is_folder)
        if problem is None and not _is_inside(local_path(value), (stores.data, stores.models)):
            outside[name] = value
        elif problem is None and is_folder and (links := stores.absolute_links(value)):
            problem = (
                f"{value} links by absolute path ({', '.join(links[:3])}). The steps see the store at another"
                " path, so make these links relative ones that stay inside it"
            )
        if problem is not None:
            found[name] = problem
    moves = into_store(outside.values(), stores.data)
    for name, value in outside.items():
        text = f"{value} is outside the site's data store {stores.data}, and the steps see nothing else"
        found[name] = f"{text}. {moves[value]}" if value in moves else text
    return found


def as_stored(asks: Questions, files: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The files among the answers as the steps get them. Each has its own name, so a program can tell from
    the ending what it is."""
    return {
        name: {
            "uri": Path(one["path"]).as_uri(),
            "sha256": one["sha256"],
            "schema": asks[name]["format"],
            "name": Path(one["path"]).name,
        }
        for name, one in files.items()
    }


def take_in(
    objects: ObjectStore, pinned: Mapping[str, Any], file: Mapping[str, Any], report: Callable[[str], None]
) -> dict[str, Any]:
    """Store a file among the answers, if it still is the one that the plan pins, and give it as the steps get
    it. ``pinned``: how the plan pins it. ``file``: see ``as_stored``. ``ConflictError`` (``file_changed``)
    when the user has approved another one."""
    held = objects.held(file["sha256"], file["schema"])
    if held is not None:
        return {**file, **held}
    report(f"KHAI takes in the file {file['name']}")
    stored = objects.put_file(pinned["path"], file["schema"])
    if stored["sha256"] != pinned["sha256"]:
        raise ConflictError(
            FILE_CHANGED,
            f"{pinned['path']} is not the file any more that the user has approved. Bring the old one"
            " back, or ask for a new plan with the new one",
            {"path": pinned["path"]},
        )
    return {**file, **stored}


# ---- helpers -----------------------------------------------------------------------------------------------
def _given(
    asks: Questions, given: Mapping[str, Any], name: str, place: str
) -> tuple[dict[str, Any], list[str], set[str]]:
    """The answers by the whole names of their questions, what is wrong with how they are given, and the
    groups that cannot be read. An answer that is ``null`` is none."""
    groups = {one.partition(".")[0] for one in asks if "." in one}
    values, issues, unclear = {}, [], set()
    for word, value in given.items():
        if value is None:
            continue
        if word not in groups:
            answers = {word: value}
        elif isinstance(value, Mapping):
            answers = {f"{word}.{inner}": one for inner, one in value.items() if one is not None}
        else:
            questions = [one.partition(".")[2] for one in asks if one.startswith(f"{word}.")]
            issues.append(
                f"{_place(place, word)}: must be a mapping with {listed(questions)} in it, not {shown(value)}"
            )
            unclear.add(word)
            continue
        for whole, one in answers.items():
            if whole in asks:
                values[whole] = one
            else:
                asked = f"{name} asks for {listed(asks)}" if asks else f"{name} asks for nothing"
                issues.append(f"{_place(place, whole)}: there is no such question. {asked}")
    return values, issues, unclear


def _place(place: str, name: str) -> str:
    """Where an answer is in the request, as the other issues of a request say it."""
    return f"{place}/{name.replace('.', '/')}"


def _is_file(rule: Mapping[str, Any]) -> bool:
    return rule.get("format", FOLDER_FORMAT) != FOLDER_FORMAT


def _wanted(rule: Mapping[str, Any]) -> str:
    """What a question asks for, in words."""
    if "format" not in rule:
        return f"an answer to this question ({rule['type']})"
    if rule["format"] == FOLDER_FORMAT:
        return "the full path of a folder"
    kind = "" if rule["format"] == "file" else f" ({rule['format']})"
    return f"the full path of a file{kind}"


def _unreadable(value: Any, is_folder: bool) -> str | None:
    """Why the gateway cannot read the file or the folder that an answer names."""
    path = local_path(value) if isinstance(value, str) else None
    if path is None or not path.is_absolute():
        what = "a folder" if is_folder else "a file"
        return f"must be the full path of {what} on the gateway's machine, not {shown(value)}"
    if is_folder:
        problem = folder_problem(path)
        return f"{value} {problem}" if problem else None
    return None if is_readable(path) else f"{value} is no file with something in it that the gateway can read"


def _is_inside(path: Path, folders: Collection[Path]) -> bool:
    """Whether ``path``, with every link on the way followed, is in one of ``folders``."""
    place = path.resolve()
    return any(place.is_relative_to(folder) for folder in folders)


def _file(value: str) -> dict[str, Any]:
    """How a plan pins a file."""
    path = local_path(value)
    return {"path": str(path), "sha256": file_digest(path), "size_bytes": path.stat().st_size}


__all__ = ["Answers", "FILE_CHANGED", "as_stored", "place_problems", "read_answers", "take_in"]
