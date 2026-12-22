# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: the bundle in ``khai/skills/`` is read once and validated; an agent sees only the index
and loads a skill's instructions or files through ``skill_load``."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, FinishReason, LLMTurn, ModelCapabilities, ModelRef, Role
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ValidationError
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.instructions import agent_instructions
from khai.harness.agents.plan_supervisor import SKILLS, plan_supervisor_definition
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.skills import (
    MAX_FILE_BYTES,
    SKILL_LOAD,
    SKILL_LOAD_REF,
    SKILLS_ROOT,
    load_skills,
)
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry

PACKAGE = Path(__file__).resolve().parents[3]
LIMITS = ExecutionLimits(
    max_model_turns=4,
    max_tool_calls=4,
    max_handoffs=0,
    max_context_tokens=8192,
    context_reserve_tokens=512,
    model_timeout_seconds=5,
    tool_timeout_seconds=5,
    invocation_timeout_seconds=30,
)
MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=512)


def write_skill(root: Path, name: str, description: str = "Use it when testing.", body: str = "Do it.",
                front: str | None = None, files: dict[str, str] | None = None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    meta = front if front is not None else f"name: {name}\ndescription: {description}\n"
    (folder / "SKILL.md").write_text(f"---\n{meta}---\n\n{body}\n", encoding="utf-8")
    for path, text in (files or {}).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding="utf-8")
    return folder


def load(skills, *, allowed=None, **arguments):
    """Call ``skill_load`` through the dispatcher, as an agent's tool call does."""
    dispatcher = ToolDispatcher(ToolRegistry((skills.binding(),)))
    context = DispatchContext(
        allowed_tools=(SKILL_LOAD_REF,),
        tool_timeout_seconds=5,
        tool_context=ToolContext(
            owner="owner", allowed_skills=tuple(skills.skills) if allowed is None else allowed
        ),
    )
    call = ToolCall(call_id="c1", name=SKILL_LOAD, arguments=arguments)
    return asyncio.run(dispatcher.invoke(call, context))


def test_loads_each_skill_with_its_index_entry_instructions_and_files(tmp_path):
    write_skill(tmp_path, "mining", "Route failures\n  to mining.", "Mine the pool.",
                files={"reference/methods.md": "knn", "scripts/run.py": "print(1)"})
    write_skill(tmp_path, "gap-analysis", body="Rank the failures.")
    (tmp_path / "README.md").write_text("not a skill")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "mining" / "__pycache__").mkdir()
    (tmp_path / "mining" / "__pycache__" / "run.pyc").write_bytes(b"\x00\xff")

    skills = load_skills(tmp_path)

    assert list(skills.skills) == ["gap-analysis", "mining"]
    mining = skills.skills["mining"]
    assert mining.description == "Route failures to mining."
    assert mining.instructions == "Mine the pool.\n"
    assert dict(mining.files) == {"reference/methods.md": "knn", "scripts/run.py": "print(1)"}
    assert len(skills.digest) == 64


def test_the_index_lists_the_named_skills_names_and_descriptions_but_no_instructions(tmp_path):
    write_skill(tmp_path, "mining", "Use it to mine.", "SECRET PROCEDURE")
    write_skill(tmp_path, "export", "Use it to export.")
    skills = load_skills(tmp_path)

    index = skills.index(["mining"])

    assert "- `mining`: Use it to mine." in index
    assert "skill_load" in index
    assert "SECRET PROCEDURE" not in index
    assert "export" not in index


def test_scratch_bundle_checks_and_fingerprints_only_its_selected_skill(tmp_path):
    write_skill(tmp_path, "run-code")
    initial = load_skills(tmp_path)
    write_skill(tmp_path, "supervisor", body="")

    scratch = load_skills(tmp_path, names=("run-code",))

    assert scratch.digest == initial.digest and list(scratch.skills) == ["run-code"]
    with pytest.raises(ValidationError, match="instructions are empty"):
        load_skills(tmp_path)
    with pytest.raises(ValidationError, match="do not exist"):
        load_skills(tmp_path, names=("missing",))


def test_add_to_appends_the_index_and_the_skill_load_tool(tmp_path):
    write_skill(tmp_path, "mining", body="SECRET PROCEDURE")
    skills = load_skills(tmp_path)
    definition = AgentDefinition(
        ref=AgentRef(name="agent", version="1"),
        instructions="Supervise.",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=LIMITS,
    )

    added = skills.add_to(definition, ["mining"])

    assert added.instructions == "Supervise.\n\n" + skills.index(["mining"])
    assert added.allowed_tools == (SKILL_LOAD_REF,)
    assert added.allowed_skills == ("mining",)
    dispatcher = ToolDispatcher(ToolRegistry((skills.binding(),)))
    # The original definition with no skill grants retains its pre-refactor fingerprint.
    assert definition.fingerprint(dispatcher) == (
        "374a5812b4a49cecb3ff8f522f40892e379cf45b83d3895ec145c35e89d23383"
    )
    assert added.fingerprint(dispatcher) != replace(added, allowed_skills=()).fingerprint(dispatcher)
    assert "SECRET PROCEDURE" not in added.instructions
    with pytest.raises(ValidationError) as error:
        skills.add_to(definition, ["mining", "export"])
    assert error.value.code == "invalid_skill"
    assert list(error.value.detail["skills"]) == ["export"]


def test_one_loader_enforces_each_agents_index_for_instructions_files_and_errors(tmp_path):
    write_skill(tmp_path, "run-code")
    write_skill(tmp_path, "supervisor", body="PRIVATE", files={"notes.md": "PRIVATE"})
    skills = load_skills(tmp_path)

    assert load(skills, allowed=("run-code",), name="run-code").ok
    assert load(skills, allowed=("supervisor",), name="supervisor", file="notes.md").ok
    for arguments in ({"name": "supervisor"}, {"name": "supervisor", "file": "notes.md"}):
        result = load(skills, allowed=("run-code",), **arguments)
        assert result.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
        assert "PRIVATE" not in str(result.to_dict())
    unknown = load(skills, allowed=("run-code",), name="missing")
    assert "supervisor" not in unknown.failure.message
    assert not load(skills, allowed=(), name="run-code").ok


def test_each_invocation_uses_the_definition_grants_even_if_the_context_had_others(tmp_path):
    write_skill(tmp_path, "run-code")
    write_skill(tmp_path, "supervisor")
    skills = load_skills(tmp_path)
    definition = AgentDefinition(
        ref=AgentRef(name="agent", version="1"),
        instructions="Calculate.",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=LIMITS,
    )
    builder = ContextBuilder(
        ToolDispatcher(ToolRegistry((skills.binding(),))),
        ModelCapabilities(max_context_tokens=8192, max_output_tokens=512, supports_tools=True),
    )
    inputs = ContextInput(definition=skills.add_to(definition, ["run-code"]), task={"instruction": "go"})
    turn = ToolContext(owner="s", allowed_skills=("supervisor",))
    calls = tuple(
        ToolCall(call_id=name, name=SKILL_LOAD, arguments={"name": name})
        for name in ("supervisor", "run-code")
    )

    class Model:
        async def generate(self, request):
            if request.messages[-1].role is Role.TOOL:
                return LLMTurn(text="done", finish_reason=FinishReason.END_TURN)
            return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=calls)

    result = asyncio.run(run_tool_loop(Model(), builder, inputs, turn))
    _, refused, granted = result.exchange
    assert not refused.tool_result.ok
    assert granted.tool_result.output["skill"] == "run-code"


def test_skill_load_returns_the_instructions_and_file_names_or_one_file(tmp_path):
    write_skill(tmp_path, "mining", body="Mine the pool.", files={"reference/methods.md": "knn"})
    skills = load_skills(tmp_path)

    whole = load(skills, name="mining")
    one = load(skills, name="mining", file="reference/methods.md")

    assert whole.to_dict()["output"] == {
        "skill": "mining", "instructions": "Mine the pool.\n", "files": ["reference/methods.md"]
    }
    assert one.to_dict()["output"] == {"skill": "mining", "file": "reference/methods.md", "content": "knn"}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"name": "mine"}, "No skill is named 'mine'. The skills are: mining"),
        ({"name": "mining", "file": "../SKILL.md"}, "has no file '../SKILL.md'. Its files are: notes.md"),
        ({"name": "mining", "file": "SKILL.md"}, "has no file 'SKILL.md'"),
    ],
)
def test_skill_load_refuses_unknown_skills_and_files(tmp_path, arguments, message):
    write_skill(tmp_path, "mining", files={"notes.md": "n"})

    result = load(load_skills(tmp_path), **arguments)

    assert result.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
    assert message in result.failure.message


def test_skill_load_is_read_only_and_versioned_by_the_bundle_digest(tmp_path):
    folder = write_skill(tmp_path, "mining", body="Mine the pool.")
    before = load_skills(tmp_path)
    (folder / "SKILL.md").write_text("---\nname: mining\ndescription: d\n---\nMine less.\n")
    after = load_skills(tmp_path)

    assert before.binding().effect is ToolEffect.READ_ONLY
    assert before.binding().implementation_version == before.digest
    assert after.digest != before.digest
    fingerprints = [
        ToolRegistry((skills.binding(),)).fingerprint((SKILL_LOAD_REF,)) for skills in (before, after)
    ]
    assert fingerprints[0] != fingerprints[1]


@pytest.mark.parametrize(
    ("front", "body", "reason"),
    [
        ("name: other\ndescription: d\n", "Do it.", "its name must be the folder's name"),
        ("description: d\n", "Do it.", "its name must be the folder's name"),
        ("name: mining\n", "Do it.", "its description must be text"),
        ("name: mining\ndescription: ''\n", "Do it.", "its description must be text"),
        ("name: mining\ndescription: [a, b]\n", "Do it.", "its description must be text"),
        ("name: mining\ndescription: d\n", "", "its instructions are empty"),
        ("- a list\n", "Do it.", "its front matter must be a mapping"),
        ("name: [unclosed\n", "Do it.", "its front matter is not valid YAML"),
    ],
)
def test_an_invalid_skill_stops_loading(tmp_path, front, body, reason):
    write_skill(tmp_path, "mining", front=front, body=body)

    with pytest.raises(ValidationError) as error:
        load_skills(tmp_path)

    assert error.value.code == "invalid_skill"
    assert reason in str(error.value)


def test_a_skill_needs_front_matter_and_a_valid_name(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "SKILL.md").write_text("# No front matter\n")
    with pytest.raises(ValidationError, match="must start with a --- front matter line"):
        load_skills(tmp_path)

    (tmp_path / "plain" / "SKILL.md").write_text("---\nname: plain\ndescription: d\nDo it.\n")
    with pytest.raises(ValidationError, match="no closing --- line"):
        load_skills(tmp_path)

    (tmp_path / "plain").rename(tmp_path / "Bad_Name")
    (tmp_path / "Bad_Name" / "SKILL.md").write_text("---\nname: Bad_Name\ndescription: d\n---\nDo it.\n")
    with pytest.raises(ValidationError, match="lowercase letters, digits and hyphens"):
        load_skills(tmp_path)


@pytest.mark.parametrize(
    ("content", "reason"),
    [(b"x" * (MAX_FILE_BYTES + 1), "larger than"), (b"\xff\xfe binary", "is not UTF-8 text")],
)
def test_oversized_or_binary_files_stop_loading(tmp_path, content, reason):
    folder = write_skill(tmp_path, "mining")
    (folder / "data.bin").write_bytes(content)

    with pytest.raises(ValidationError, match=reason):
        load_skills(tmp_path)


def test_missing_skill_file_and_missing_folder_stop_loading(tmp_path):
    (tmp_path / "mining" / "reference").mkdir(parents=True)
    (tmp_path / "mining" / "reference" / "notes.md").write_text("n")
    with pytest.raises(ValidationError, match="it has no SKILL.md"):
        load_skills(tmp_path)
    with pytest.raises(ValidationError, match="does not exist"):
        load_skills(tmp_path / "absent")


def test_the_shipped_skills_load_and_the_supervisor_names_only_shipped_skills():
    skills = load_skills()

    assert SKILLS_ROOT == PACKAGE / "skills"
    assert set(SKILLS) <= set(skills.skills)
    instructions = agent_instructions("plan-supervisor")
    for name in SKILLS:
        assert f"`{name}` skill" in instructions


def test_the_plan_supervisor_sees_its_skills_index_and_summarizes_long_tool_results():
    skills = load_skills()

    definition = plan_supervisor_definition(MODEL, LIMITS, skills)

    assert definition.limits.long_tool_result_tokens == 2_000  # every agent's default
    assert definition.allowed_tools[-1] == SKILL_LOAD_REF
    assert definition.instructions.endswith(skills.index(SKILLS))
    for skill in skills.skills.values():
        assert skill.instructions not in definition.instructions


def test_only_the_supervisor_with_script_permissions_gets_dataset_staging_rules():
    skills = load_skills()
    ordinary = plan_supervisor_definition(MODEL, LIMITS, skills)
    scripted = plan_supervisor_definition(MODEL, LIMITS, skills, sandbox=True)

    assert ordinary.allowed_skills == SKILLS
    assert scripted.allowed_skills == (*SKILLS, "run-code")
    assert "derived/<name>" in scripted.instructions
    assert "derived/<name>" not in ordinary.instructions
    generic = skills.skills["run-code"]
    assert "KHAI_INPUTS_JSON" in generic.instructions
    assert "dataset" not in generic.instructions + generic.description


def test_the_plan_supervisor_refuses_a_bundle_without_its_skills(tmp_path):
    write_skill(tmp_path, "mining")

    with pytest.raises(ValidationError) as error:
        plan_supervisor_definition(MODEL, LIMITS, load_skills(tmp_path))

    assert list(error.value.detail["skills"]) == list(SKILLS)


def test_every_shipped_skill_file_is_packaged():
    tomllib = pytest.importorskip("tomllib")
    config = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["khai"]
    packaged = {path for pattern in patterns for path in PACKAGE.glob(pattern) if path.is_file()}
    shipped = {
        path for path in (PACKAGE / "skills").rglob("*") if path.is_file() and "__pycache__" not in path.parts
    }

    assert shipped and shipped <= packaged
