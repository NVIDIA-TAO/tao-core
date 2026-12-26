# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the agent of a step can do, and nothing else: each tool knows only the one try it belongs to.

- ``read_input``: a value, a part of a file, or what is in a folder
- ``exec_python``, ``exec_bash``: a script in the sandbox of the step (``harness.tools.sandbox``)
- ``write_output``: a text, or a file from the sandbox, as an output with a ``format:``
- ``submit_result``: the outputs with a ``type:``. A call that fits the card ends the step

What the agent gives is checked at once, so a wrong output goes back to it with the reason. ``steps.exchange``
says how values and files look to it.
"""

import asyncio
import codecs
import json
import os
import shutil
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError
from khai.core.interfaces.sandbox import MAX_READ_BYTES, CodeSandbox
from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import AgentTool
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.tools.sandbox import sandbox_bindings
from khai.harness.workflow.files import OUTPUTS, StepFiles
from khai.harness.workflow.objects import is_artifact
from khai.harness.workflow.steps import StepCall, StepFailed
from khai.harness.workflow.steps.exchange import Exchange, written_paths
from khai.harness.workflow.values import check_outputs

SHORT_BYTES = 8_000  # a value of at most this length is in the agent's task
PART_BYTES = 20_000  # one answer of ``read_input``
MAX_NAMES = 200  # of one folder
MAX_FILE_BYTES = 256 * 1024 * 1024  # of one file that the agent wrote
MAX_FILES = 200  # that one JSON output names
READ_SECONDS, WRITE_SECONDS = 60, 300
SANDBOX = (
    "the sandbox of this step: {gpus}no network, the files of your inputs read-only, and the files in your "
    "working folder kept until the step ends"
)
_TEXT = {"type": "string", "minLength": 1}


class _Refused(Exception):
    """A call that changed nothing; the text tells the agent why."""


@dataclass(frozen=True)
class Given:
    """One input as the agent of a step gets it. ``value``: a plain value, or JSON with the path of every file
    that it names. ``path``: the file with such a JSON value, a stored file, or a folder of this site."""

    value: Any = None
    path: Path | None = None

    def shown(self) -> dict[str, Any] | None:
        """The input in the agent's task: where it is, and its value when that is short. None: it is empty."""
        if self.path is None:
            return None if self.value is None else {"value": self.value}
        if self.path.is_dir():
            return {"folder": str(self.path)}
        size = self.path.stat().st_size
        whole = self.value is not None and size <= SHORT_BYTES
        return {"file": str(self.path), "bytes": size, **({"value": self.value} if whole else {})}


def given_inputs(call: StepCall, exchange: Exchange, files: StepFiles) -> dict[str, Given]:
    """The inputs of ``call`` by name, empty ones too, and what they need in ``files``. The files are there
    once these are prepared."""
    found = {}
    for name, value in call.every_input.items():
        folder = name in call.step.folders
        if folder:
            value = files.translated(value)
        if isinstance(value, (Mapping, list, tuple)):
            path = Path(exchange.handed("inputs", name, value, files))
            found[name] = Given(None if is_artifact(value) else files.documents[path.name], path)
        else:
            found[name] = Given(path=Path(value)) if folder and value is not None else Given(value)
    return found


class StepTools:
    """The tools of the agent of one try, and what it gave with them: ``written``, the outputs that it saved,
    and ``outputs``, its answer with all of them (None until there is one).

    ``owner``: whose sandbox it is. ``folder``: the try's own folder. ``readable``: the files and folders here
    that the step reads, its own folder among them; ``closed``: gives those in them that no agent may read.
    A card with ``scripts`` needs a ``sandbox`` before the ``bindings`` are made.
    """

    def __init__(
        self,
        step: LockedStep,
        owner: str,
        inputs: Mapping[str, Given],
        exchange: Exchange,
        folder: Path,
        readable: Sequence[Path],
        *,
        closed: Callable[[], Sequence[str]] = tuple,
        sandbox: CodeSandbox | None = None,
    ) -> None:
        self.step, self.owner, self.inputs, self.exchange = step, owner, dict(inputs), exchange
        self.folder, self.readable, self.sandbox, self.closed = folder, list(readable), sandbox, closed
        self.tools = [AgentTool(name) for name in step.task["tools"]]
        self.scripts = any(tool.runs_scripts for tool in self.tools)
        self.files = {name: rule for name, rule in step.outputs.items() if "format" in rule}
        self.values = {name: rule for name, rule in step.outputs.items() if "type" in rule}
        self.written: dict[str, Any] = {}
        self.outputs: dict[str, Any] | None = None

    def bindings(self) -> tuple[BoundTool, ...]:
        """The tools that the card lists, in its order."""
        make = {
            AgentTool.READ_INPUT: self._read_input,
            AgentTool.WRITE_OUTPUT: self._write_output,
            AgentTool.SUBMIT_RESULT: self._submit_result,
        }
        scripts = sandbox_bindings(self.sandbox, self._place_of_scripts()) if self.scripts else ()
        by_name = {one.ref.name: one for one in scripts}
        return tuple(by_name[tool.value] if tool.runs_scripts else make[tool]() for tool in self.tools)

    def _place_of_scripts(self) -> str:
        """The sandbox of the step in the words of its tools."""
        count = self.step.gpus
        return SANDBOX.format(gpus=f"{count} GPU{'s' if count > 1 else ''}, " if count else "")

    # ---- reading -----------------------------------------------------------------------------------------
    def _read_input(self) -> BoundTool:
        return _bound(
            AgentTool.READ_INPUT,
            "Read an input of this step: its value, the text of its file, or the names in its folder. A long "
            "text comes in parts: go on with `offset` set to the `next_offset` that you got. With `path` you "
            "read a file or a folder that the input names.",
            {
                "name": {"enum": list(self.inputs), "description": "The input"},
                "path": {
                    **_TEXT,
                    "description": "A path or `uri` from the input, or a path below its folder. Leave it out "
                    "for the input itself",
                },
                "offset": {"type": "integer", "minimum": 0, "description": "Where a text goes on, in bytes"},
            },
            ["name"],
            self._read,
            effect=ToolEffect.READ_ONLY,
            seconds=READ_SECONDS,
            max_output_bytes=256 * 1024,  # a part of a text can become much longer as JSON
        )

    async def _read(self, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        given, path = self.inputs[arguments["name"]], arguments.get("path")
        if path is None and given.path is None:
            return {"value": given.value}
        if given.path is None:
            raise _Refused(f"The input {arguments['name']} has no files")
        return await asyncio.to_thread(self._look, given, path, arguments.get("offset", 0))

    def _look(self, given: Given, path: str | None, offset: int) -> dict[str, Any]:
        """A value, a part of a text or the names in a folder."""
        real = self._place(given.path, path)
        if real.is_dir():
            return _listing(real)
        if path is None and given.value is not None and not offset and real.stat().st_size <= PART_BYTES:
            return {"value": given.value}
        return _part(real, offset)

    def _place(self, start: Path, path: str | None) -> Path:
        """The file or folder behind ``path``, links followed. ``_Refused`` unless it is one of the step's."""
        named = path and path.removeprefix("file://")  # as ``Exchange`` writes it: the path as it is
        wanted = start if named is None else (start if start.is_dir() else start.parent) / named
        real = wanted.resolve()
        closed = [Path(one).resolve() for one in self.closed()]
        ours = any(real.is_relative_to(one.resolve()) for one in self.readable)
        if not ours or any(real.is_relative_to(one) for one in closed):
            raise _Refused(f"{named or wanted} is not among the files of this step")
        if not real.exists():
            raise _Refused(f"{named or wanted} does not exist")
        return real

    # ---- outputs -----------------------------------------------------------------------------------------
    def _write_output(self) -> BoundTool:
        listed = "\n".join(
            f"- `{name}` ({rule['format']}{', a JSON file' if self.exchange.is_json(rule['format']) else ''})"
            f"{': ' + rule['description'] if rule.get('description') else ''}"
            for name, rule in self.files.items()
        )
        source, from_sandbox = "Give its whole `text`.", {}
        if self.sandbox is not None:
            source = (
                "Give its whole `text`, or the `file` that a script wrote. A JSON file names another file"
                ' that a script wrote as {"path": "<where it is>", "schema": "<its format>"}.'
            )
            from_sandbox = {
                "file": {**_TEXT, "description": "The path of the file in the sandbox, such as rows.csv"}
            }
        return _bound(
            AgentTool.WRITE_OUTPUT,
            f"Save an output of this step that is a file. {source} It is checked at once: when it is refused,"
            f" correct it and save it again. Saving an output again replaces it. The outputs:\n{listed}",
            {
                "name": {"enum": list(self.files), "description": "The output"},
                "text": {"type": "string", "description": "The whole text of the file"},
                **from_sandbox,
            },
            ["name"],
            self._write,
            effect=ToolEffect.SIDE_EFFECTING,
            seconds=WRITE_SECONDS,
        )

    async def _write(self, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        name, text, path = arguments["name"], arguments.get("text"), arguments.get("file")
        if (text is None) == (path is None):
            raise _Refused("Give either `text` or `file`" if self.sandbox else "Give the `text`")
        form = self.files[name]["format"]
        folder = self.folder / OUTPUTS / name
        await asyncio.to_thread(_empty, folder)
        if path is None:
            file = folder / f"{name}{'.json' if self.exchange.is_json(form) else '.txt'}"
            await asyncio.to_thread(file.write_text, text, encoding="utf-8")
        else:
            file = await self._fetched(path, folder)
        named = await self._named_files(file, folder) if self.exchange.is_json(form) else {}
        self.written[name] = await asyncio.to_thread(self.exchange.output, name, form, file, named.get)
        return {"saved": name}

    async def _named_files(self, file: Path, folder: Path) -> dict[str, Path]:
        """The files that a JSON output names, by the path it gives."""
        try:
            value = json.loads(await asyncio.to_thread(file.read_bytes))
        except ValueError:
            return {}  # the check of the output says what is wrong with it
        paths = list(dict.fromkeys(written_paths(value)))
        if len(paths) > MAX_FILES:
            raise _Refused(f"{file.name} names more than {MAX_FILES} files. Pack them into fewer")
        found = {}
        if self.sandbox is not None:
            for number, path in enumerate(paths):
                place = folder / "named" / str(number)
                await asyncio.to_thread(place.mkdir, parents=True)
                found[path] = await self._fetched(path, place)
        return found

    async def _fetched(self, path: str, folder: Path) -> Path:
        """A copy in ``folder`` of a file in the sandbox."""
        copy, size = folder / (PurePosixPath(path).name or "file"), 0
        with copy.open("wb") as sink:
            while True:
                part = await self.sandbox.read(self.owner, path, size, MAX_READ_BYTES)
                size += len(part)
                if size > MAX_FILE_BYTES:
                    raise _Refused(f"{path} has more than {MAX_FILE_BYTES} bytes")
                await asyncio.to_thread(sink.write, part)
                if len(part) < MAX_READ_BYTES:
                    return copy

    # ---- the answer --------------------------------------------------------------------------------------
    def _submit_result(self) -> BoundTool:
        return _bound(
            AgentTool.SUBMIT_RESULT,
            "Give your answer. Call it once, when everything else is done: it ends the step.",
            {name: _schema(rule) for name, rule in self.values.items()},
            [name for name, rule in self.values.items() if rule.get("required", True)],
            self._submit,
            effect=ToolEffect.READ_ONLY,  # it changes nothing outside this run of the agent
            seconds=READ_SECONDS,
        )

    async def _submit(self, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        missing = [
            name
            for name, rule in self.files.items()
            if rule.get("required", True) and name not in self.written
        ]
        if missing:
            raise _Refused(f"Save {' and '.join(missing)} with write_output first")
        self.outputs = check_outputs({**self.written, **arguments}, self.step.outputs)
        return {"accepted": True}


def _bound(
    tool: AgentTool,
    description: str,
    properties: Mapping[str, Any],
    required: Sequence[str],
    work: Callable[[Mapping[str, Any]], Awaitable[Mapping[str, Any]]],
    *,
    effect: ToolEffect,
    seconds: float,
    **limits: int,
) -> BoundTool:
    """The tool over ``work``, whose errors tell the agent what to do differently: nothing was changed."""

    async def run(arguments: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
        try:
            return await work(arguments)
        except (_Refused, KhaiError, StepFailed) as error:
            text = str(error) if isinstance(error, _Refused) else error.message
            return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=text)

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(required),
        "properties": dict(properties),
    }
    definition = ToolDefinition(name=tool.value, version="1", description=description, input_schema=schema)
    return BoundTool(definition=definition, handler=run, effect=effect, timeout_seconds=seconds, **limits)


def _schema(rule: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON Schema of an output with a type. One that may be left out may also be null."""
    kind, optional = rule["type"], not rule.get("required", True)
    schema = {} if kind == "json" else {"type": [kind, "null"] if optional else kind}
    if kind == "array":
        schema["items"] = {}  # some servers of models refuse a list without it
    for ours, theirs in (("min", "minimum"), ("max", "maximum"), ("description", "description")):
        if ours in rule:
            schema[theirs] = rule[ours]
    if "enum" in rule:
        schema["enum"] = [*rule["enum"], *([None] if optional else [])]
    return schema


def _listing(folder: Path) -> dict[str, Any]:
    """The names in a folder, those of folders with a ``/``, and the sizes of its files."""
    with os.scandir(folder) as found:
        entries = sorted(found, key=lambda entry: entry.name)
    shown = [
        {"name": f"{one.name}/"} if one.is_dir() else {"name": one.name, "bytes": _size(one)}
        for one in entries[:MAX_NAMES]
    ]
    left_out = len(entries) - len(shown)
    return {"folder": str(folder), "entries": shown, **({"left_out": left_out} if left_out else {})}


def _size(entry: os.DirEntry[str]) -> int | None:
    try:
        return entry.stat().st_size
    except OSError:  # a link that leads nowhere
        return None


def _part(file: Path, offset: int) -> dict[str, Any]:
    """The text of ``file`` from ``offset`` on, at most ``PART_BYTES`` of it, no character cut in two."""
    size = file.stat().st_size
    with file.open("rb") as source:
        source.seek(offset)
        data = source.read(PART_BYTES)
    if b"\0" in data:
        raise _Refused(f"{file.name} is no text. Use a script for it, if you can run scripts")
    decoder, end = codecs.getincrementaldecoder("utf-8")("replace"), offset + len(data)
    text = decoder.decode(data, final=end >= size)
    end -= len(decoder.getstate()[0])  # the first bytes of a character that goes on in the next part
    return {"text": text, "offset": offset, "bytes": size, **({"next_offset": end} if end < size else {})}


def _empty(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)


__all__ = ["Given", "SHORT_BYTES", "StepTools", "given_inputs"]
