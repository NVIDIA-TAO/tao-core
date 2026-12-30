# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: the bundle in ``khai/skills/`` is read once and validated; an agent sees only the index
and loads a skill's instructions or files through ``skill_load``."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, FinishReason, LLMTurn, ModelCapabilities, ModelRef, Role
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ValidationError
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.instructions import agent_instructions
from khai.harness.agents.plan_supervisor import PROCEDURES, plan_supervisor_definition
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.skill_workflows import compile_workflows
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
AGENT = AgentDefinition(
    ref=AgentRef(name="agent", version="1"),
    instructions="Supervise.",
    instruction_role=Role.SYSTEM,
    model=MODEL,
    limits=LIMITS,
)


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


def load(skills, *, allowed=None, turn=None, **arguments):
    """Call ``skill_load`` through the dispatcher, as an agent's tool call does."""
    dispatcher = ToolDispatcher(ToolRegistry((skills.binding(),)))
    context = DispatchContext(
        allowed_tools=(skills.ref,),
        tool_timeout_seconds=5,
        tool_context=turn or ToolContext(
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


def test_a_skill_in_the_folder_of_another_has_both_names_and_its_own_files(tmp_path):
    outer = write_skill(tmp_path, "data-gear", files={"scripts/run.py": "print(1)"})
    write_skill(outer, "mine", "Use it to mine.", files={"skill.yaml": "name: mine\n"})
    write_skill(outer / "mine", "deeper")  # no skill of its own: a file of ``mine``

    skills = load_skills(tmp_path)

    assert list(skills.skills) == ["data-gear", "data-gear/mine"]
    assert skills.skills["data-gear/mine"].name == "data-gear/mine"
    assert dict(skills.skills["data-gear"].files) == {"scripts/run.py": "print(1)"}
    assert set(skills.skills["data-gear/mine"].files) == {"skill.yaml", "deeper/SKILL.md"}
    assert "- `data-gear/mine`: Use it to mine." in skills.index(["data-gear/mine"])
    assert load(skills, name="data-gear/mine").to_dict()["output"]["skill"] == "data-gear/mine"
    write_skill(outer, "train", front="name: data-gear/train\ndescription: Use it to train.\n")
    with pytest.raises(ValidationError, match="'data-gear/train' is invalid: its name must be the folder's"):
        load_skills(tmp_path)


def test_the_index_lists_the_named_skills_names_and_descriptions_but_no_instructions(tmp_path):
    write_skill(tmp_path, "mining", "Use it to mine.", "SECRET PROCEDURE")
    write_skill(tmp_path, "export", "Use it to export.")
    skills = load_skills(tmp_path)

    index = skills.index(["mining"])

    assert "- `mining`: Use it to mine." in index
    assert "skill_load" in index
    assert "SECRET PROCEDURE" not in index
    assert "export" not in index


def test_add_to_appends_the_index_and_the_skill_load_tool(tmp_path):
    write_skill(tmp_path, "mining", body="SECRET PROCEDURE")
    skills = load_skills(tmp_path)

    added = skills.add_to(AGENT, ["mining"])

    assert added.instructions == "Supervise.\n\n" + skills.index(["mining"])
    assert added.allowed_tools == (SKILL_LOAD_REF,)
    assert added.allowed_skills == ("mining",)
    dispatcher = ToolDispatcher(ToolRegistry((skills.binding(),)))
    assert added.fingerprint(dispatcher) != replace(added, allowed_skills=()).fingerprint(dispatcher)
    assert "SECRET PROCEDURE" not in added.instructions
    with pytest.raises(ValidationError) as error:
        skills.add_to(AGENT, ["mining", "export"])
    assert error.value.code == "invalid_skill"
    assert list(error.value.detail["skills"]) == ["export"]


def test_skill_load_returns_the_instructions_and_file_names_or_one_file(tmp_path):
    write_skill(tmp_path, "mining", body="Mine the pool.", files={"reference/methods.md": "knn"})
    skills = load_skills(tmp_path)

    whole = load(skills, name="mining")
    one = load(skills, name="mining", file="reference/methods.md")

    assert whole.to_dict()["output"] == {
        "skill": "mining", "instructions": "Mine the pool.\n", "files": ["reference/methods.md"]
    }
    assert one.to_dict()["output"] == {"skill": "mining", "file": "reference/methods.md", "content": "knn"}


def test_a_skill_with_steps_gives_its_step_cards_with_its_instructions(tmp_path):
    write_skill(tmp_path, "mining", files={"skill.yaml": "steps: {}\n", "scripts/run.py": "print(1)"})

    given = load(load_skills(tmp_path), name="mining").to_dict()["output"]

    assert given == {
        "skill": "mining",
        "instructions": "Do it.\n",
        "skill.yaml": "steps: {}\n",
        "files": ["scripts/run.py"],
    }


def test_several_skills_come_in_one_call_as_each_would_alone(tmp_path):
    write_skill(tmp_path, "mining", body="Mine the pool.", files={"skill.yaml": "steps: {}\n"})
    write_skill(tmp_path, "export", body="Export it.")
    write_skill(tmp_path, "report", body="Write it.")
    skills = load_skills(tmp_path)

    given = load(skills, names=["report", "mining", "report"]).to_dict()["output"]

    assert given == {"skills": [load(skills, name=name).to_dict()["output"] for name in ("report", "mining")]}


def test_skills_that_are_too_long_for_one_answer_say_how_long_each_is(tmp_path):
    for name in ("one", "two", "three"):
        write_skill(tmp_path, name, body="x" * 30_000)
    skills = load_skills(tmp_path)

    refused = load(skills, names=["one", "two", "three"])

    assert refused.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
    assert "more than one call. Their sizes in KiB: one 30, two 30, three 30" in refused.failure.message
    assert load(skills, names=["one", "two"]).ok


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"name": "mine"}, "No skill is named 'mine'. The skills are: mining"),
        ({"names": ["mine", "mining", "dig"]}, "No skill is named 'mine' or 'dig'. The skills are: mining"),
        ({"name": "mining", "file": "../SKILL.md"}, "has no file '../SKILL.md'. Its files are: notes.md"),
        ({"name": "mining", "file": "SKILL.md"}, "has no file 'SKILL.md'"),
        ({}, "Give the `name` of one skill"),
        ({"name": "mining", "names": ["mining"]}, "Give the `name` of one skill"),
        ({"names": ["mining"], "file": "notes.md"}, "Give the `name` of one skill"),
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
    "content, reason", [(b"x" * (MAX_FILE_BYTES + 1), "larger than"), (b"\xff\xfe binary", "not UTF-8 text")]
)
def test_an_agent_can_read_every_text_of_a_skill_but_not_every_program(tmp_path, content, reason):
    """Only the step reads a program. But a change of it still changes the digest."""
    folder = write_skill(tmp_path, "mining")
    before = load_skills(tmp_path)
    (folder / "model.bin").write_bytes(content)
    skills = load_skills(tmp_path)
    assert load(skills, name="mining").to_dict()["output"]["files"] == []
    assert skills.digest != before.digest

    (folder / "model.bin").rename(folder / "notes.md")
    with pytest.raises(ValidationError, match=f"notes.md is {reason}"):
        load_skills(tmp_path)


def test_missing_skill_file_and_missing_folder_stop_loading(tmp_path):
    (tmp_path / "mining" / "reference").mkdir(parents=True)
    (tmp_path / "mining" / "reference" / "notes.md").write_text("n")
    with pytest.raises(ValidationError, match="it has no SKILL.md"):
        load_skills(tmp_path)
    with pytest.raises(ValidationError, match="does not exist"):
        load_skills(tmp_path / "absent")


# ---- the skills of a site
# ---- master skills -----------------------------------------------------------------------------------------
MASTER = {
    "name": "pose",
    "description": "Train and score.",
    "images": {"pose": "ghcr.io/example/pose:v1"},
    "asks": {"epochs": "integer"},
    "steps": ["mining"],
}


def test_a_master_skill_comes_with_its_images_and_what_the_user_is_asked(tmp_path):
    write_skill(tmp_path, "mining", files={"skill.yaml": "name: mining"})
    write_skill(tmp_path, "pose", front=yaml.safe_dump(MASTER))
    write_skill(tmp_path, "score", files={"workflow.yaml": "steps: []"})
    skills = load_skills(tmp_path)
    assert (skills.masters(), skills.of_gears()) == (("pose", "score"), ("mining", "pose", "score"))
    given = load(skills, name="pose").to_dict()["output"]
    assert {name: given[name] for name in ("images", "asks", "steps")} == {
        name: MASTER[name] for name in ("images", "asks", "steps")
    }
    assert "questions" not in given
    questions = {"epochs": {"type": "integer", "required": True}}
    known = replace(skills, questions={"pose": questions})
    assert load(known, name="pose").to_dict()["output"]["questions"] == questions
    assert "questions" not in load(known, name="score").to_dict()["output"]


def test_an_agent_can_get_some_of_the_skills_only(tmp_path):
    """Both tools can be in one registry: the version tells them apart."""
    for name in ("mining", "pose"):
        write_skill(tmp_path, name)
    skills = load_skills(tmp_path)
    some = skills.only(["pose"], "planning")
    definition = some.add_to(AGENT, ["pose"])
    assert "- `pose`: " in definition.instructions and "mining" not in definition.instructions
    [ref] = definition.allowed_tools
    assert ref != SKILL_LOAD_REF
    registry = ToolRegistry((skills.binding(), some.binding()))
    assert registry.fingerprint((SKILL_LOAD_REF,)) != registry.fingerprint((ref,))
    refused = load(some, name="mining").to_dict()
    assert "No skill is named 'mining'. The skills are: pose" in str(refused)
    with pytest.raises(ValidationError, match="names skills that do not exist"):
        some.add_to(AGENT, ["mining"])


def test_the_shipped_skills_load_and_the_supervisor_names_only_shipped_skills():
    skills = load_skills()

    assert SKILLS_ROOT == PACKAGE / "skills"
    assert set(PROCEDURES) <= set(skills.skills)
    instructions = agent_instructions("plan-supervisor")
    for name in PROCEDURES:
        assert f"`{name}`" in instructions


def test_the_plan_supervisor_sees_its_skills_index_and_summarizes_long_tool_results():
    skills = load_skills()

    definition = plan_supervisor_definition(MODEL, LIMITS, skills)

    assert definition.limits.long_tool_result_tokens == 2_000  # every agent's default
    assert definition.allowed_tools[-1] == SKILL_LOAD_REF
    assert definition.instructions.endswith(skills.index((*PROCEDURES, *skills.of_gears())))
    for skill in skills.skills.values():
        assert skill.instructions not in definition.instructions


def test_the_plan_supervisor_refuses_a_bundle_without_its_skills(tmp_path):
    write_skill(tmp_path, "mining")

    with pytest.raises(ValidationError) as error:
        plan_supervisor_definition(MODEL, LIMITS, load_skills(tmp_path))

    assert list(error.value.detail["skills"]) == list(PROCEDURES)


def test_every_shipped_skill_file_is_packaged():
    tomllib = pytest.importorskip("tomllib")
    config = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["khai"]
    packaged = {path for pattern in patterns for path in PACKAGE.glob(pattern) if path.is_file()}
    shipped = {
        path for path in (PACKAGE / "skills").rglob("*") if path.is_file() and "__pycache__" not in path.parts
    }

    assert shipped and shipped <= packaged


def test_all_references_are_validated_but_only_selected_files_are_served_and_fingerprinted(tmp_path):
    folder = write_skill(
        tmp_path, "example",
        front="name: example\ndescription: d\nmetadata:\n  khai-files: notes.md examples/a.json\n",
        files={"notes.md": "guide", "examples/a.json": "{}", "scripts/host.py": "print(1)"},
    )
    skills = load_skills(tmp_path)
    assert set(skills.skills["example"].files) == {"notes.md", "examples/a.json"}
    assert not load(skills, name="example", file="scripts/host.py").ok
    host = folder / "scripts/host.py"
    host.write_bytes(b"\xff")
    with pytest.raises(ValidationError, match="UTF-8"):
        load_skills(tmp_path)
    host.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValidationError, match="larger than"):
        load_skills(tmp_path)
    host.write_text("print(2)")
    assert load_skills(tmp_path).digest == skills.digest
    (folder / "notes.md").write_text("updated")
    assert load_skills(tmp_path).digest != skills.digest
    (folder / "notes.md").write_text("x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValidationError, match="larger than"):
        load_skills(tmp_path)


@pytest.mark.parametrize(
    "metadata", ["[]", "{khai-files: []}", "{khai-files: missing}", "{khai-files: ../a}"]
)
def test_invalid_reference_lists_stop_loading(tmp_path, metadata):
    (tmp_path / "a").write_text("unrelated")
    write_skill(tmp_path, "example", front=f"name: example\ndescription: d\nmetadata: {metadata}\n")
    with pytest.raises(ValidationError, match="metadata"):
        load_skills(tmp_path)


@pytest.mark.parametrize(("folder", "name", "description", "body"), [
    ("resize", "crop", "d", "Do it."),
    ("bad_name", "bad_name", "d", "Do it."),
    ("x" * 65, "x" * 65, "d", "Do it."),
    ("resize", "resize", "x" * 1025, "Do it."),
    ("resize", "resize", "", "Do it."),
    ("resize", "resize", "d", ""),
])
def test_nested_guide_must_match_its_own_folder_and_format(tmp_path, folder, name, description, body):
    root = write_skill(tmp_path, "prepare")
    write_skill(root, folder, body=body, front=f"name: {name}\ndescription: {description}\n")
    with pytest.raises(ValidationError) as error:
        load_skills(tmp_path)
    assert error.value.code == "invalid_skill"
    assert error.value.detail["path"] == str(root / folder)


def write_guide(root, name, body="Read me."):
    front = f"name: {name}\ndescription: Private operation.\nmetadata: {{khai-guide: true}}\n"
    return write_skill(root, name, front=front, body=body)


def test_operations_are_discovered_through_their_own_workflow_per_invocation(tmp_path):
    for name in ("first", "second"):
        root = write_skill(tmp_path, name, body="Read crop/SKILL.md.")
        write_guide(root, "crop", body=f"Do {name}.")
    skills = load_skills(tmp_path)
    assert set(skills.skills) == {"first", "second"}
    assert "crop" not in skills.index(["first", "second"])
    turn = ToolContext(owner="o", allowed_skills=("first", "second"))
    assert not load(skills, name="crop", turn=turn).ok
    for file in ("crop/SKILL.md", "missing"):
        refused = load(skills, name="first", file=file, turn=turn)
        assert refused.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
        assert "crop" not in refused.failure.message
    assert load(skills, name="first", turn=turn).output["files"] == ("crop/SKILL.md",)
    assert "Do first." in load(skills, name="first", file="crop/SKILL.md", turn=turn).output["content"]
    assert not load(skills, name="second", file="crop/SKILL.md", turn=turn).ok
    assert not load(skills, name="first", file="crop/SKILL.md").ok


@pytest.mark.parametrize(("master", "operations"), [
    ("run-code", "environments workspace execute approval processes artifacts compare recovery"),
    ("data-gear", "inspect convert split data-aug data-gen"),
    ("model-gear", "inspect baseline profile build-candidate "
                   "optimize-kernel benchmark verify select-best"),
])
def test_intake_masters_advertise_each_operation_only_after_loading(master, operations):
    skills = load_skills(names=("run-code", "model-gear", "data-gear"))
    turn = ToolContext(owner="owner", allowed_skills=(master,))
    other = "model-gear" if master == "run-code" else "run-code"
    assert not load(skills, name=other, turn=turn).ok
    paths = {f"{name}/SKILL.md" for name in operations.split()}
    for path in paths:
        assert not load(skills, name=master, file=path, turn=turn).ok
    guide = load(skills, name=master, turn=turn)
    assert paths == {path for path in guide.output["files"] if path.endswith("SKILL.md")}
    for path in paths:
        assert path in guide.output["instructions"]
        assert load(skills, name=master, file=path, turn=turn).ok
    assert not load(skills, name="optimize", turn=turn).ok
    assert not load(skills, name=master, file="optimize/SKILL.md", turn=turn).ok


@pytest.mark.parametrize("category,model", [
    ("depth-estimation", "fast-foundation-stereo"),
    ("depth-estimation", "foundation-stereo"),
    ("image-retrieval", "dinov3"),
    ("multimodal", "siglip2"),
    ("multimodal", "siglip2-pas"),
    ("pose-estimation", "foundation-pose"),
    ("segmentation", "mask-grounding-dino"),
    ("segmentation", "oneformer"),
    ("segmentation", "segformer"),
])
def test_model_catalog_routes_through_task_categories(category, model):
    bundle = load_skills(names=("model-catalog",))
    turn = ToolContext(owner="owner", allowed_skills=("model-catalog",))
    category_path = f"{category}/SKILL.md"
    model_path = f"{category}/{model}/SKILL.md"
    for path in (category_path, model_path):
        assert not load(bundle, name="model-catalog", file=path, turn=turn).ok
    master = load(bundle, name="model-catalog", turn=turn)
    assert category_path in master.output["instructions"]
    task = load(bundle, name="model-catalog", file=category_path, turn=turn)
    assert model_path in task.output["content"]
    guide = load(bundle, name="model-catalog", file=model_path, turn=turn)
    assert guide.ok and "catalog" in guide.output["content"]
    assert not load(bundle, name=model, turn=turn).ok
    assert not load(bundle, name=category, turn=turn).ok
    assert not compile_workflows(bundle)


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


def test_resumed_invocation_recovers_workflow_reads_only_from_its_exchange(tmp_path):
    folder = write_skill(tmp_path, "prepare", body="Read crop/SKILL.md.")
    write_guide(folder, "crop")
    skills = load_skills(tmp_path)
    definition = AgentDefinition(
        ref=AgentRef(name="agent", version="1"), instructions="Prepare.", instruction_role=Role.SYSTEM,
        model=MODEL, limits=LIMITS,
    )
    builder = ContextBuilder(
        ToolDispatcher(ToolRegistry((skills.binding(),))),
        ModelCapabilities(max_context_tokens=8192, max_output_tokens=512, supports_tools=True),
    )
    inputs = ContextInput(definition=skills.add_to(definition, ["prepare"]), task={"instruction": "go"})

    class Read:
        def __init__(self, call_id, **arguments):
            self.call = ToolCall(call_id=call_id, name=SKILL_LOAD, arguments={"name": "prepare", **arguments})

        async def generate(self, request):
            if request.messages[-1].tool_call_id == self.call.call_id:
                return LLMTurn(text="done", finish_reason=FinishReason.END_TURN)
            return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(self.call,))

    first = asyncio.run(run_tool_loop(Read("meta"), builder, inputs, ToolContext(owner="s")))
    resumed = replace(inputs, exchange=first.exchange)
    turn = ToolContext(owner="s")
    operation = Read("op", file="crop/SKILL.md")
    continued = asyncio.run(run_tool_loop(operation, builder, resumed, turn))
    assert continued.exchange[-1].tool_result.ok
    fresh = asyncio.run(run_tool_loop(operation, builder, inputs, turn))
    assert not fresh.exchange[-1].tool_result.ok


def test_bulk_load_respects_grants_and_unlocks_guides_only_on_success(tmp_path):
    first = write_skill(tmp_path, "first", body="Read op/SKILL.md.")
    write_guide(first, "op")
    write_skill(tmp_path, "second")
    skills = load_skills(tmp_path)
    turn = ToolContext(owner="agent", allowed_skills=("first",))
    assert not load(skills, names=["first", "second"], turn=turn).ok
    assert not load(skills, name="first", file="op/SKILL.md", turn=turn).ok
    assert load(skills, names=["first"], turn=turn).ok
    assert load(skills, name="first", file="op/SKILL.md", turn=turn).ok


def test_native_gear_workflows_coexist_with_direct_commands_without_cross_grants():
    bundle = load_skills()
    assert {"deft", "next-teacher"}.isdisjoint(bundle.skills)
    assert set(bundle.masters()) == {"data-gear", "model-gear", "hpo-gear"}
    assert "data-gear/train" in bundle.of_gears() and "data-gear/split" not in bundle.of_gears()
    turn = ToolContext(owner="agent", allowed_skills=("data-gear",))
    assert load(bundle, name="data-gear", turn=turn).ok
    assert load(bundle, name="data-gear", file="split/command.yml", turn=turn).ok
    assert not load(bundle, name="data-gear", file="train/skill.yaml", turn=turn).ok
    assert not load(bundle, name="data-gear/train", turn=turn).ok
    flows = compile_workflows(bundle)
    assert set(flows) == {"data-gear", "data-gear/inspect", "data-gear/convert", "model-gear"}
    assert [step.uses for step in flows["data-gear"].definition.steps] == ["data-gear/split"]
    assert flows["data-gear"].definition.delivery == "dataset_split"
    assert flows["model-gear"].definition.delivery is None
