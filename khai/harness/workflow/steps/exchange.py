# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The values of a step as files, for those who know nothing of KHAI's file store: the program of a command
and the agent of a step.

What they get:

- a stored file: a file. When it is a JSON file that names further files, such as the images of a data set,
  each of them is in the inputs folder under its SHA-256.
- any other value: a JSON file that holds it. Each stored file in it has its path as ``uri``.

What they give: for an output with a ``type:`` a JSON file with the value. For an output with a ``format:``
the file itself, unless KHAI keeps values of that format as JSON. A JSON output names a file that they wrote
as ``{"path": "rows.jsonl", "schema": "<its format>"}``, and a file that they were given by the reference
they found (``uri``, ``sha256`` and ``schema``). A data set that they wrote names its own files in the same
way.
"""

import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.names import Cause
from khai.harness.workflow.files import StepFiles
from khai.harness.workflow.objects import ObjectStore, bare, is_artifact
from khai.harness.workflow.steps import StepFailed

NAMED_FOLDER = "named"  # in the inputs folder: the files that have a name of their own
WRITTEN_FILE = {"path", "schema"}  # how a JSON output names a file that was written for it


class Exchange:
    """``store``: KHAI's files. ``formats``: the formats whose values are JSON, each with a check that raises
    ``ValidationError`` for a value that is not of the format."""

    def __init__(
        self, store: ObjectStore, formats: Mapping[str, Callable[[Any], None]] | None = None
    ) -> None:
        self.store, self.formats = store, dict(formats or {})

    def handed(self, source: str, name: str, value: Any, files: StepFiles) -> str:
        """The path of the file with ``value``, a mapping or a list. ``source`` and ``name`` say where the
        value comes from (``inputs``, ``gaps``). A JSON file has the name ``<source>-<name>.json``."""
        try:
            held = {one["sha256"]: self.store.path(one) for one in self.store.references(bare(value))}
        except (OSError, ValueError) as error:
            raise StepFailed(
                Cause.BAD_REQUEST, f"A file of ${{{source}.{name}}} cannot be read: {error}"
            ) from None
        paths = {sha256: files.add(sha256, path, sha256) for sha256, path in held.items()}
        if not is_artifact(value):
            return files.document(f"{source}-{name}.json", _placed(bare(value), paths))
        own_name = PurePosixPath(str(value.get("name") or "")).name
        if own_name in ("", ".."):
            return paths[value["sha256"]]
        # some programs look at the ending of a file, so it keeps the name that it was written with
        return files.add(f"{NAMED_FOLDER}/{name}/{own_name}", held[value["sha256"]], value["sha256"])

    def is_json(self, form: str | None) -> bool:
        """Whether an output of the format ``form`` (None: one with a type) is written as JSON."""
        return form is None or form in self.formats or form in self.store.CONTAINERS

    def output(self, name: str, form: str | None, file: Path, written: Callable[[str], Path | None]) -> Any:
        """The value of the output ``name`` from the ``file`` that was written for it. ``written``: the file
        behind a path that a JSON output names; None when there is none. ``StepFailed`` (``bad_output``) says
        what is wrong."""
        if not self.is_json(form):
            return {**self.store.put_file(file, form), "name": file.name}
        try:
            value = self.store.located(self._stored(json.loads(file.read_bytes()), written))
            if form in self.formats:
                self.formats[form](value)
            return self.store.put_json(value, form) if form in self.store.CONTAINERS else value
        except (ValidationError, ValueError) as error:
            text = error.message if isinstance(error, ValidationError) else str(error)
            raise StepFailed(Cause.BAD_OUTPUT, f"The output {name} is wrong: {file.name}: {text}") from None

    def _stored(self, value: Any, written: Callable[[str], Path | None], inside: tuple[str, ...] = ()) -> Any:
        """A JSON value with every file that was written for it as a stored one. ``inside``: the written files
        that the value is in."""
        if _is_written(value):
            path = str(value["path"])
            file = written(path)
            if file is None:
                raise ValueError(f"it names the file {path}, which was not written")
            if value["schema"] not in self.store.CONTAINERS:
                return self.store.put_file(file, value["schema"])
            if path in inside:
                raise ValueError(f"the file {path} names itself")
            named = self._stored(json.loads(file.read_bytes()), written, (*inside, path))
            return self.store.put_json(self.store.located(named), value["schema"])
        if isinstance(value, dict):
            return {key: self._stored(child, written, inside) for key, child in value.items()}
        if isinstance(value, list):
            return [self._stored(child, written, inside) for child in value]
        return value


def written_paths(value: Any) -> Iterator[str]:
    """The path of each written file that a JSON output names."""
    if _is_written(value):
        yield str(value["path"])
    elif isinstance(value, (dict, list)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from written_paths(child)


def _is_written(value: Any) -> bool:
    return isinstance(value, dict) and value.keys() == WRITTEN_FILE


def _placed(value: Any, paths: Mapping[str, str]) -> Any:
    """``value`` with the path that its reader sees as the address of each stored file."""
    if is_artifact(value):
        return {**value, "uri": f"file://{paths[value['sha256']]}"}
    if isinstance(value, Mapping):
        return {name: _placed(child, paths) for name, child in value.items()}
    return [_placed(child, paths) for child in value] if isinstance(value, list) else value


__all__ = ["Exchange", "NAMED_FOLDER", "WRITTEN_FILE", "written_paths"]
