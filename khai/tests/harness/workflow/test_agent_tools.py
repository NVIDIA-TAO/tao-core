# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the agent of a step can do: read the inputs of its step, run scripts, save its outputs and answer. It
sees nothing else, and a wrong output comes back to it with the reason."""

import asyncio
import json
from pathlib import PurePosixPath

import pytest
from agent_support import ScriptSandbox
from workflow_support import lock, step

from khai.core.contracts.tools import ToolCall
from khai.core.errors import ValidationError
from khai.core.workflow.files import parse_lock
from khai.harness.agents.definitions import ToolRef
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.workflow.files import SharedFolders, SiteFolder, StepFiles
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.steps import StepCall, agent_tools
from khai.harness.workflow.steps.agent_tools import StepTools, given_inputs
from khai.harness.workflow.steps.exchange import Exchange
from khai.harness.workflow.store import StepKey

ALL = ("read_input", "exec_python", "exec_bash", "write_output", "submit_result")
CHOICE = {"type": "integer", "min": 1, "max": 10, "description": "How many"}


def rows(value):
    if "rows" not in value:
        raise ValidationError("no_rows", "it has no rows")


class Desk:
    """The tools of one try of a step with these ``inputs`` and ``outputs``."""

    def __init__(self, folder, inputs=None, outputs=None, *, tools=ALL, folders=(), gpu=0):
        self.data, self.steps = folder / "data", folder / "steps"
        self.data.mkdir(exist_ok=True)
        self.store = ObjectStore(folder / "objects")
        self.exchange = Exchange(self.store, {"test.rows": rows})
        self.closed: list[str] = []
        outputs = outputs or {"count": CHOICE}
        document = step(
            "review", type="agent", inputs=inputs, outputs=outputs, task={"tools": list(tools)}, gpu=gpu
        )
        document["folders"] = list(folders)
        delivered = f"${{steps.review.outputs.{next(iter(outputs))}}}"
        [locked] = parse_lock(lock(document, deliver={"x": delivered})).steps
        key = StepKey("run", "review", 0, 1)
        call = StepCall(key, "plan", locked, inputs or {}, {}, {}, {}, folder, limit_seconds=60.0)
        files = StepFiles("own", PurePosixPath(self.steps), [SiteFolder(self.data, PurePosixPath(self.data))])
        self.given = given_inputs(call, self.exchange, files)
        shared = SharedFolders(self.steps)
        shared.prepare(files)
        self.readable = shared.readable(files)
        self.sandbox = ScriptSandbox(folder / "sandbox")
        self.tools = StepTools(
            locked,
            "the try",
            self.given,
            self.exchange,
            self.steps / "own",
            self.readable,
            closed=lambda: self.closed,
            sandbox=self.sandbox if {"exec_python", "exec_bash"} & set(tools) else None,
        )

    def __call__(self, tool, /, **arguments):
        """What a call of the agent gives: its output, or the text of a refusal."""
        bindings = self.tools.bindings()
        context = DispatchContext(
            allowed_tools=tuple(ToolRef(name=one.ref.name, version="1") for one in bindings),
            tool_timeout_seconds=30,
            tool_context=ToolContext(owner="the try"),
        )
        call = ToolCall(call_id="c1", name=tool, arguments=arguments)
        result = asyncio.run(ToolDispatcher(ToolRegistry(bindings)).invoke(call, context))
        return result.to_dict()["output"] if result.ok else result.failure.message

    def schema(self, name):
        [tool] = [one for one in self.tools.bindings() if one.ref.name == name]
        return tool.definition.to_dict()["input_schema"]


# ---- reading -----------------------------------------------------------------------------------------------
def test_a_plain_and_a_short_value_are_read_whole(tmp_path):
    desk = Desk(tmp_path, {"target": 0.85, "gaps": {"groups": ["blur", "crowd"]}, "none": None})
    assert desk("read_input", name="target") == {"value": 0.85}
    assert desk("read_input", name="gaps") == {"value": {"groups": ["blur", "crowd"]}}
    assert desk("read_input", name="none") == {"value": None}
    assert "'other'" in desk("read_input", name="other")


def test_a_long_text_comes_in_parts_that_cut_no_character(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "PART_BYTES", 100)
    text, source = "-" + "ä€😀" * 60, tmp_path / "made.txt"  # 2, 3 and 4 bytes
    source.write_text(text, encoding="utf-8")
    notes = ObjectStore(tmp_path / "objects").put_file(source, "test.notes")
    value = {"numbers": list(range(200))}
    desk = Desk(tmp_path, {"notes": notes, "gaps": value})

    def read(name):
        """The parts of an input."""
        parts = [desk("read_input", name=name)]
        while "next_offset" in parts[-1]:
            parts.append(desk("read_input", name=name, offset=parts[-1]["next_offset"]))
        assert {part["bytes"] for part in parts} == {desk.given[name].path.stat().st_size}
        return [part["text"] for part in parts]

    parts = read("notes")
    assert len(parts) == 6 and "".join(parts) == text
    assert json.loads("".join(read("gaps"))) == value


def test_a_stored_file_is_read_by_its_name_and_so_are_the_files_that_a_value_names(tmp_path):
    site = tmp_path / "run #1 at 50%25"  # an address on the web could not have this name
    store, source = ObjectStore(site / "objects"), tmp_path / "made.csv"
    source.write_text("a,b\n1,2\n")
    table = {**store.put_file(source, "test.table"), "name": "table.csv"}
    more = {"unnamed": {**table, "name": None}, "odd": {**table, "name": "../.."}}
    desk = Desk(site, {"table": table, "report": {"score": 0.5, "table": table}, **more})
    whole = {"text": "a,b\n1,2\n", "offset": 0, "bytes": 8}
    assert [desk("read_input", name=name) for name in ("table", *more)] == [whole] * 3
    assert [desk.given[name].path.name for name in ("table", *more)] == ["table.csv", *[table["sha256"]] * 2]
    named = desk("read_input", name="report")["value"]["table"]["uri"]
    assert named.startswith(f"file://{site}/steps/own/inputs/")
    assert desk("read_input", name="report", path=named)["text"] == "a,b\n1,2\n"
    assert desk("read_input", name="report", path=named.removeprefix("file://"))["text"] == "a,b\n1,2\n"


def test_a_folder_of_the_user_is_listed_and_its_files_are_read(tmp_path, monkeypatch):
    images = tmp_path / "data" / "pas" / "images"
    images.mkdir(parents=True)
    (tmp_path / "data" / "pas" / "index.csv").write_text("1.jpg,person\n")
    for name in ("1.jpg", "2.jpg", "3.jpg"):
        (images / name).write_bytes(b"\xff\xd8\x00\x01")
    folder = str(tmp_path / "data" / "pas")
    desk = Desk(tmp_path, {"pool": folder}, folders=["pool"])
    assert desk("read_input", name="pool") == {
        "folder": folder,
        "entries": [{"name": "images/"}, {"name": "index.csv", "bytes": 13}],
    }
    assert desk("read_input", name="pool", path="index.csv")["text"] == "1.jpg,person\n"
    monkeypatch.setattr(agent_tools, "MAX_NAMES", 2)
    listed = desk("read_input", name="pool", path=f"{folder}/images")
    assert [one["name"] for one in listed["entries"]] == ["1.jpg", "2.jpg"] and listed["left_out"] == 1
    assert "no text" in desk("read_input", name="pool", path="images/1.jpg")


def test_nothing_but_the_files_of_the_step_can_be_read(tmp_path):
    pas, other = tmp_path / "data" / "pas", tmp_path / "data" / "other"
    for folder in (pas, other):
        folder.mkdir(parents=True)
        (folder / "secret.txt").write_text("secret")
    (pas / "link.txt").symlink_to(other / "secret.txt")
    (tmp_path / "key").write_text("secret")
    desk = Desk(tmp_path, {"pool": str(pas), "note": "text"}, folders=["pool"])
    for path in (
        "/etc/passwd",
        str(other / "secret.txt"),
        "../other/secret.txt",
        "link.txt",
        str(tmp_path / "key"),
        f"{pas}/../other/secret.txt",
        f"file://{other}/secret.txt",
    ):
        assert "is not among the files of this step" in desk("read_input", name="pool", path=path), path
    assert "does not exist" in desk("read_input", name="pool", path="missing.txt")
    assert "has no files" in desk("read_input", name="note", path="secret.txt")


def test_what_is_closed_to_agents_stays_closed(tmp_path):
    test_set = tmp_path / "data" / "pas" / "test"
    test_set.mkdir(parents=True)
    (test_set / "index.csv").write_text("secret")
    desk = Desk(tmp_path, {"pool": str(tmp_path / "data" / "pas")}, folders=["pool"])
    assert desk("read_input", name="pool", path="test/index.csv")["text"] == "secret"
    desk.closed = [str(test_set)]
    for path in ("test/index.csv", "test"):
        assert "is not among the files of this step" in desk("read_input", name="pool", path=path)


# ---- scripts -----------------------------------------------------------------------------------------------
def test_a_script_runs_in_the_sandbox_of_the_step(tmp_path):
    desk = Desk(tmp_path, {"gaps": {"groups": [1, 2, 3]}})
    path = desk.given["gaps"].path
    count = f"import json; print(len(json.load(open({str(path)!r}))['groups']))"
    assert desk("exec_python", script=count)["stdout"] == "3\n"
    assert desk("exec_bash", script="echo kept > note.txt; cat note.txt")["stdout"] == "kept\n"
    assert {owner for owner, _ in desk.sandbox.scripts} == {"the try"}
    text = says(desk, "exec_python")
    assert "until the step ends" in text
    assert "run-code" not in text  # it has no skills to load


def says(desk, tool):
    """What the agent reads about a tool."""
    [binding] = [one for one in desk.tools.bindings() if one.ref.name == tool]
    return binding.definition.description


@pytest.mark.parametrize(
    ("gpu", "words"),
    [(0, "step: no network"), (1, "step: 1 GPU, no network"), (2, "step: 2 GPUs, no network")],
)
def test_the_agent_knows_whether_its_scripts_have_gpus(tmp_path, gpu, words):
    desk = Desk(tmp_path, gpu=gpu)
    assert words in says(desk, "exec_python") and words in says(desk, "exec_bash")


def test_the_agent_gets_the_tools_of_its_card_and_no_others(tmp_path):
    desk = Desk(tmp_path, tools=["read_input", "submit_result"], inputs={"x": 1})
    assert [one.ref.name for one in desk.tools.bindings()] == ["read_input", "submit_result"]


# ---- outputs -----------------------------------------------------------------------------------------------
FILES = {
    "table": {"format": "test.table", "description": "The chosen rows"},
    "rows": {"format": "test.rows", "required": False},
    "count": CHOICE,
}


def test_an_output_with_a_format_is_a_text_or_a_file_from_the_sandbox(tmp_path):
    desk = Desk(tmp_path, outputs=FILES)
    assert desk("write_output", name="table", text="a,b\n") == {"saved": "table"}
    desk("exec_bash", script="mkdir out && printf 'c,d\\n' > out/chosen.csv")
    assert desk("write_output", name="table", file="out/chosen.csv") == {"saved": "table"}
    assert desk("submit_result", count=3) == {"accepted": True}
    table = desk.tools.outputs["table"]
    assert table["name"] == "chosen.csv" and table["schema"] == "test.table"
    assert desk.store.path({name: table[name] for name in ("uri", "sha256", "schema")}).read_text() == "c,d\n"
    assert desk.tools.outputs["count"] == 3 and desk.tools.outputs["rows"] is None


def test_a_json_output_can_name_files_that_a_script_wrote(tmp_path):
    desk = Desk(tmp_path, outputs=FILES)
    desk("exec_bash", script="mkdir out && printf 'one\\ntwo\\n' > out/rows.jsonl")
    value = {"rows": [{"path": "out/rows.jsonl", "schema": "test.lines"}]}
    assert desk("write_output", name="rows", text=json.dumps(value)) == {"saved": "rows"}
    [stored] = desk.tools.written["rows"]["rows"]
    assert desk.store.path(stored).read_text() == "one\ntwo\n"


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"name": "rows", "text": "{"}, "The output rows is wrong: rows.json: "),
        ({"name": "rows", "text": "{}"}, "The output rows is wrong: rows.json: it has no rows"),
        ({"name": "rows", "text": '{"rows": {"path": "gone", "schema": "x"}}'}, "gone cannot be read: No"),
        ({"name": "table", "file": "gone.csv"}, "gone.csv cannot be read: No such file"),
        ({"name": "table"}, "Give either `text` or `file`"),
        ({"name": "table", "text": "a", "file": "b"}, "Give either `text` or `file`"),
        ({"name": "count", "text": "3"}, "'count'"),
    ],
)
def test_a_wrong_output_comes_back_with_the_reason(tmp_path, arguments, reason):
    desk = Desk(tmp_path, outputs=FILES)
    assert reason in desk("write_output", **arguments)
    assert desk.tools.written == {}


def test_an_output_that_is_too_big_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "MAX_READ_BYTES", 4)
    monkeypatch.setattr(agent_tools, "MAX_FILE_BYTES", 10)
    monkeypatch.setattr(agent_tools, "MAX_FILES", 1)
    desk = Desk(tmp_path, outputs=FILES)
    desk("exec_bash", script="printf 0123456789 > ten; printf 0123456789a > more")
    assert desk("write_output", name="table", file="ten") == {"saved": "table"}
    assert "more has more than 10 bytes" in desk("write_output", name="table", file="more")
    two = {"rows": [{"path": name, "schema": "x"} for name in ("ten", "ten2")]}
    assert "names more than 1 files" in desk("write_output", name="rows", text=json.dumps(two))


def test_a_card_without_scripts_takes_texts_only(tmp_path):
    desk = Desk(tmp_path, outputs=FILES, tools=["write_output", "submit_result"])
    assert "file" not in desk.schema("write_output")["properties"]
    assert desk("write_output", name="table", text="a\n") == {"saved": "table"}


# ---- the answer --------------------------------------------------------------------------------------------
def test_the_answer_has_the_form_of_the_card(tmp_path):
    outputs = {
        "count": CHOICE,
        "note": {"type": "string", "required": False},
        "method": {"type": "string", "enum": ["knn", "random"], "required": False},
        "scores": {"type": "array", "required": False},
        "more": {"type": "json", "required": False},
        "table": {"format": "test.table"},
    }
    schema = Desk(tmp_path, outputs=outputs).schema("submit_result")
    assert schema["required"] == ["count"] and schema["additionalProperties"] is False
    assert schema["properties"] == {
        "count": {"type": "integer", "minimum": 1, "maximum": 10, "description": "How many"},
        "note": {"type": ["string", "null"]},
        "method": {"type": ["string", "null"], "enum": ["knn", "random", None]},
        "scores": {"type": ["array", "null"], "items": {}},
        "more": {},
    }


@pytest.mark.parametrize("answer", [{"count": 11}, {"count": 0}, {"count": "3"}, {}, {"count": 3, "x": 1}])
def test_an_answer_that_does_not_fit_the_card_is_none(tmp_path, answer):
    desk = Desk(tmp_path)
    assert isinstance(desk("submit_result", **answer), str)
    assert desk.tools.outputs is None


def test_there_is_no_answer_before_every_file_is_there(tmp_path):
    desk = Desk(tmp_path, outputs=FILES)
    assert "Save table with write_output first" in desk("submit_result", count=3)
    assert desk.tools.outputs is None
    desk("write_output", name="table", text="a\n")
    assert desk("submit_result", count=3) == {"accepted": True}
