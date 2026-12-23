# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent guides (``agents/guides.py``): a role's packaged playbooks are loaded once from
``instructions/playbooks/<folder>``, its instructions name their topics, the ``guide`` tool reads
one, and a refused call whose error code a guide claims carries the guide's text once per topic."""

import asyncio

import pytest

from khai.core.contracts.tools import ToolFailureKind
from khai.core.errors import ValidationError
from khai.harness.agents import guides as guides_module
from khai.harness.agents.definitions import ToolRef
from khai.harness.agents.guide_tool import GUIDE_TOOL, guide_binding
from khai.harness.agents.guides import AgentGuides
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_ROLE,
    INTAKE_ROLE,
    khai_cv_bindings,
    khai_cv_instructions,
    khai_cv_tool_refs,
    role_guides,
)
from khai.harness.tools.registry import ToolContext, ToolEffect
from tests.harness.unit.test_actions import _call, _dispatch, _settings, config  # noqa: F401

INSTRUCTIONS = "khai.harness.agents.instructions"


@pytest.fixture(autouse=True)
def _fresh_guides():
    guides_module.clear()
    yield
    guides_module.clear()


def test_load_reads_the_playbooks_front_matter_once():
    guides = AgentGuides.load(INSTRUCTIONS, "intake")

    assert guides.topics == (
        "approval",
        "code_bundles",
        "failure_message",
        "follow_up",
        "gpu",
        "model_settings",
        "plan_recovery",
    )
    assert all(guide.topic and guide.description and guide.text for guide in guides.guides)
    # approval.md's front matter claims these refusal codes.
    assert guides.for_code("approval_pending").topic == "approval"
    assert guides.for_code("deft_not_configured").topic == "model_settings"
    assert guides.for_code("no_such_code") is None
    # A topic lookup returns the guide; its text has no front matter.
    assert not guides.get("approval").text.startswith("---")
    # Loaded once.
    assert AgentGuides.load(INSTRUCTIONS, "intake") is guides


def _playbooks(tmp_path, folder, files):
    root = tmp_path / "playbooks" / folder
    root.mkdir(parents=True)
    for name, text in files.items():
        (root / name).write_text(text)


def _load_from(tmp_path, monkeypatch, folder):
    monkeypatch.setattr(guides_module, "files", lambda package: tmp_path)
    return AgentGuides.load("package", folder)


GOOD = "---\ntopic: a\ndescription: when a happens\nerror_codes: [code_a]\n---\nGuide A text\n"


def test_load_fails_on_a_missing_folder(tmp_path, monkeypatch):
    with pytest.raises(ValidationError) as refused:
        _load_from(tmp_path, monkeypatch, "none")
    assert refused.value.info.code == "missing_guides"


@pytest.mark.parametrize(
    "body",
    [
        "no front matter at all\n",
        "---\ntopic: other\ndescription: x\n---\ntext\n",  # topic must be the file stem
        "---\ntopic: b\ndescription: \n---\ntext\n",  # a description is required
        "---\ntopic: b\nerror_codes: [code_b]\n---\ntext\n",  # no description field
    ],
)
def test_load_fails_on_bad_front_matter(tmp_path, monkeypatch, body):
    _playbooks(tmp_path, "bad", {"b.md": body})
    with pytest.raises(ValidationError) as refused:
        _load_from(tmp_path, monkeypatch, "bad")
    assert refused.value.info.code == "invalid_guide"


def test_load_fails_on_a_code_two_guides_claim(tmp_path, monkeypatch):
    _playbooks(
        tmp_path,
        "dups",
        {
            "one.md": GOOD.replace("a", "one"),
            "two.md": "---\ntopic: two\ndescription: t\nerror_codes: [code_one]\n---\nT\n",
        },
    )
    with pytest.raises(ValidationError) as refused:
        _load_from(tmp_path, monkeypatch, "dups")
    assert refused.value.info.code == "duplicate_guide_code"


def test_the_guide_tool_reads_one_topic_by_enum():
    guides = role_guides(INTAKE_ROLE)
    binding = guide_binding(guides)

    ref = ToolRef(name=binding.definition.name, version=binding.definition.version)
    assert ref == GUIDE_TOOL and binding.effect is ToolEffect.READ_ONLY
    assert list(binding.definition.input_schema["properties"]["topic"]["enum"]) == list(guides.topics)


def test_guide_is_a_tool_of_the_intake_role_only(config):  # noqa: F811
    names = [ref.name for ref in khai_cv_tool_refs(INTAKE_ROLE)]
    other_names = [ref.name for ref in khai_cv_tool_refs(CV_AGENT_ROLE)]
    bindings = [binding.definition.name for binding in khai_cv_bindings(_settings(config))]

    assert "guide" in names and names == sorted(names)
    assert "guide" not in other_names
    assert bindings.count("guide") == 1


def test_the_instructions_table_names_the_guide_topics():
    instructions = khai_cv_instructions(INTAKE_ROLE)
    table = instructions[instructions.index("## Guide topics") :]

    assert "| Guide | When |\n| --- | --- |\n" in table
    for guide in role_guides(INTAKE_ROLE).guides:
        assert f"| `{guide.topic}` | {guide.description} |" in table
    assert "## Guide topics" not in khai_cv_instructions(CV_AGENT_ROLE)


def test_the_guide_tool_returns_a_guides_text(config):  # noqa: F811
    result = _dispatch(
        _settings(config), INTAKE_ROLE, _call("guide", {"topic": "approval"}), ToolContext(owner="s1")
    )
    assert result.ok
    assert result.output["topic"] == "approval"
    assert result.output["text"].startswith("# Guide: approval refusals")

    # An unknown topic fails at the schema's enum; the handler's own refusal is the fallback.
    refused = _dispatch(
        _settings(config), INTAKE_ROLE, _call("guide", {"topic": "nope"}), ToolContext(owner="s1")
    )
    assert refused.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    binding = guide_binding(role_guides(INTAKE_ROLE))
    fallback = asyncio.run(binding.handler({"topic": "nope"}, ToolContext(owner="s1")))
    assert fallback.details["error"]["code"] == "unknown_guide"


def test_a_refusal_of_an_agent_with_guides_carries_the_guide_once(config):  # noqa: F811
    settings = _settings(config)
    context = ToolContext(owner="s1", guides=role_guides(INTAKE_ROLE))
    approve = _call("plan_approve", {"idempotency_key": "a1"})

    refused = _dispatch(settings, INTAKE_ROLE, approve, context)
    again = _dispatch(settings, INTAKE_ROLE, approve, context)

    error = refused.failure.details["error"]
    assert error["code"] == "no_proposal"
    # The approval guide's text rides the first refusal, not the repeat (once per topic).
    assert error["details"]["guide"] == role_guides(INTAKE_ROLE).get("approval").text
    assert "guide" not in again.failure.details["error"].get("details", {})
    assert context.shown == {"approval"}


def test_a_refusal_of_an_agent_without_guides_carries_none(config):  # noqa: F811
    refused = _dispatch(
        _settings(config),
        INTAKE_ROLE,
        _call("plan_approve", {"idempotency_key": "a1"}),
        ToolContext(owner="s1"),
    )
    assert refused.failure.details["error"]["code"] == "no_proposal"
    assert "guide" not in dict(refused.failure.details["error"].get("details") or {})
