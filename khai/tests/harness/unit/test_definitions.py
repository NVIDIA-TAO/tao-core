# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent definitions reject ambiguous permissions and retain immutable settings."""

from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, ModelRef, Role
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.harness.agents import AgentCatalog, AgentDefinition, ExecutionLimits, ToolRef


@pytest.fixture
def limits() -> ExecutionLimits:
    return ExecutionLimits(
        max_model_turns=5,
        max_tool_calls=10,
        max_handoffs=2,
        max_context_tokens=8192,
        context_reserve_tokens=256,
        model_timeout_seconds=30,
        tool_timeout_seconds=20,
        invocation_timeout_seconds=120,
    )


@pytest.fixture
def definition(limits: ExecutionLimits) -> AgentDefinition:
    return AgentDefinition(
        ref=AgentRef(name="intake", version="1"),
        instructions="Clarify the request before handing off.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(
            model=ModelRef(provider="configured-provider", name="configured-model"),
            max_output_tokens=1024,
        ),
        limits=limits,
        allowed_tools=(ToolRef(name="catalog", version="2"),),
        handoff_targets=(AgentRef(name="cv", version="1"),),
    )


def test_definition_preserves_explicit_settings(definition: AgentDefinition) -> None:
    assert definition.ref == AgentRef(name="intake", version="1")
    assert definition.model.model.name == "configured-model"
    assert definition.allowed_tools == (ToolRef(name="catalog", version="2"),)
    assert definition.handoff_targets == (AgentRef(name="cv", version="1"),)
    assert replace(definition, instruction_role=Role.DEVELOPER).instruction_role is Role.DEVELOPER


def test_definition_and_limits_are_frozen(definition: AgentDefinition) -> None:
    with pytest.raises(FrozenInstanceError):
        definition.instructions = "changed"
    with pytest.raises(FrozenInstanceError):
        definition.limits.max_model_turns = 100
    with pytest.raises(FrozenInstanceError):
        definition.allowed_tools[0].version = "unreviewed"


@pytest.mark.parametrize("field", ["max_tool_calls", "max_handoffs", "context_reserve_tokens"])
def test_zero_disables_optional_capacity(limits: ExecutionLimits, field: str) -> None:
    assert getattr(replace(limits, **{field: 0}), field) == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_model_turns", 0),
        ("max_model_turns", True),
        ("max_model_turns", 2.0),
        ("max_tool_calls", -1),
        ("max_tool_calls", False),
        ("max_handoffs", -1),
        ("max_context_tokens", 0),
        ("context_reserve_tokens", -1),
        ("context_reserve_tokens", 8192),
        ("context_reserve_tokens", 8193),
        ("model_timeout_seconds", 0),
        ("model_timeout_seconds", float("inf")),
        ("tool_timeout_seconds", float("nan")),
        ("tool_timeout_seconds", "5"),
        ("invocation_timeout_seconds", True),
        ("invocation_timeout_seconds", -1),
    ],
)
def test_limits_reject_unbounded_or_mistyped_values(
    limits: ExecutionLimits, field: str, value: object
) -> None:
    with pytest.raises(ValidationError) as failure:
        replace(limits, **{field: value})
    assert failure.value.code == "invalid_limits"


@pytest.mark.parametrize("role", [Role.USER, Role.ASSISTANT, Role.TOOL, "system"])
def test_instructions_require_explicit_instruction_role(
    definition: AgentDefinition, role: object
) -> None:
    with pytest.raises(ValidationError, match="system or developer"):
        replace(definition, instruction_role=role)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ref", {"name": "intake", "version": "1"}),
        ("instructions", " "),
        ("model", {}),
        ("limits", {}),
        ("allowed_tools", []),
        ("allowed_tools", ("catalog",)),
        ("handoff_targets", []),
        ("handoff_targets", ("cv",)),
    ],
)
def test_definition_rejects_untyped_configuration(
    definition: AgentDefinition, field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        replace(definition, **{field: value})


@pytest.mark.parametrize("name", ["", " ", "contains.dot", "a" * 65, 1])
def test_tool_reference_rejects_unportable_names(name: object) -> None:
    with pytest.raises(ValidationError):
        ToolRef(name=name, version="1")


def test_tool_reference_requires_version() -> None:
    with pytest.raises(ValidationError):
        ToolRef(name="catalog", version=" ")


def test_agent_cannot_allow_two_versions_of_one_model_tool(definition: AgentDefinition) -> None:
    with pytest.raises(ValidationError) as failure:
        replace(
            definition,
            allowed_tools=(ToolRef(name="catalog", version="1"), ToolRef(name="catalog", version="2")),
        )
    assert failure.value.code == "duplicate_tool_name"


def test_handoff_targets_use_unique_exact_references(definition: AgentDefinition) -> None:
    target = AgentRef(name="cv", version="1")
    with pytest.raises(ValidationError) as failure:
        replace(definition, handoff_targets=(target, target))
    assert failure.value.code == "duplicate_handoff_target"
    assert (
        replace(definition, handoff_targets=(target, AgentRef(name="cv", version="2")))
        .handoff_targets[1]
        .version
        == "2"
    )


def test_output_schema_is_detached_and_deeply_immutable(definition: AgentDefinition) -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    configured = replace(definition, output_schema=schema)
    schema["properties"]["answer"]["type"] = "integer"
    schema["required"].append("later")
    assert configured.output_schema["properties"]["answer"]["type"] == "string"
    assert configured.output_schema["required"] == ("answer",)
    with pytest.raises(TypeError):
        configured.output_schema["properties"]["answer"]["type"] = "integer"
    assert "output_schema" not in repr(configured)


@pytest.mark.parametrize(
    "schema",
    [
        [],
        {1: "invalid"},
        {"type": "not-a-type"},
        {"default": float("nan")},
        {"default": {1, 2}},
        {"$ref": "https://example.invalid/schema"},
    ],
)
def test_output_schema_rejects_invalid_or_external_values(
    definition: AgentDefinition, schema: object
) -> None:
    with pytest.raises(ValidationError):
        replace(definition, output_schema=schema)


def test_output_schema_rejects_recursive_input(definition: AgentDefinition) -> None:
    schema = {}
    schema["properties"] = schema
    with pytest.raises(ValidationError, match="acyclic"):
        replace(definition, output_schema=schema)


def test_catalog_resolves_exact_versions(definition: AgentDefinition) -> None:
    version_two = replace(definition, ref=AgentRef(name="intake", version="2"))
    catalog = AgentCatalog(definitions=(definition, version_two))
    assert catalog.resolve(definition.ref) is definition
    assert catalog.resolve(version_two.ref) is version_two
    with pytest.raises(NotFoundError) as failure:
        catalog.resolve(AgentRef(name="intake", version="latest"))
    assert failure.value.code == "unknown_agent"


def test_catalog_rejects_duplicate_refs(definition: AgentDefinition) -> None:
    with pytest.raises(ConflictError) as failure:
        AgentCatalog(definitions=(definition, definition))
    assert failure.value.code == "duplicate_agent"


def test_catalog_rejects_mutable_and_untyped_inputs(definition: AgentDefinition) -> None:
    with pytest.raises(ValidationError):
        AgentCatalog(definitions=[definition])
    with pytest.raises(ValidationError):
        AgentCatalog(definitions=("intake",))
    with pytest.raises(ValidationError):
        AgentCatalog(definitions=(definition,)).resolve("intake")


def test_empty_catalog_has_no_implicit_agents() -> None:
    with pytest.raises(NotFoundError):
        AgentCatalog(definitions=()).resolve(AgentRef(name="intake", version="1"))


@pytest.mark.parametrize(
    "schema",
    [{"type": "string"}, {"type": "array"}, {"oneOf": [{"type": "object"}, {"type": "string"}]}],
)
def test_agent_completion_requires_object_schema(definition, schema):
    with pytest.raises(ValidationError):
        replace(definition, output_schema=schema)


def test_agent_input_schema_is_immutable_and_validated(definition):
    schema = {
        "type": "object",
        "properties": {"goal": {"type": "string"}},
        "required": ["goal"],
        "additionalProperties": False,
    }
    configured = replace(definition, input_schema=schema)
    schema["properties"]["goal"]["type"] = "integer"
    configured.require_input({"goal": "improve quality"})
    with pytest.raises(ValidationError):
        configured.require_input({"goal": 12})
    with pytest.raises(ValidationError):
        configured.require_input({})
    with pytest.raises(TypeError):
        configured.input_schema["required"] = ()
    assert "input_schema" not in repr(configured)


@pytest.mark.parametrize("schema", [{"type": "string"}, {"$ref": "https://example.invalid"}, []])
def test_invalid_input_schema_rejected_at_configuration(definition, schema):
    with pytest.raises(ValidationError):
        replace(definition, input_schema=schema)


def test_retrieval_requires_typed_policy(definition):
    with pytest.raises(ValidationError):
        replace(definition, retrieval={"enabled": True})


@pytest.mark.parametrize("schema_field", ["input_schema", "output_schema"])
def test_external_reference_rejected_even_with_valid_object_root(definition, schema_field):
    with pytest.raises(ValidationError) as failure:
        replace(
            definition, **{schema_field: {"type": "object", "$ref": "https://example.invalid/schema"}}
        )
    assert failure.value.code == "external_schema_reference"


def test_definition_rejects_output_and_reserve_that_leave_no_input(definition):
    limits = replace(
        definition.limits,
        max_context_tokens=definition.model.max_output_tokens + 1,
        context_reserve_tokens=1,
    )
    with pytest.raises(ValidationError) as failure:
        replace(definition, limits=limits)
    assert failure.value.code == "invalid_context_capacity"


def test_semantically_equal_timeout_settings_have_identical_serialization(definition):
    int_limits = replace(
        definition.limits,
        model_timeout_seconds=30,
        tool_timeout_seconds=10,
        invocation_timeout_seconds=60,
    )
    float_limits = replace(
        definition.limits,
        model_timeout_seconds=30.0,
        tool_timeout_seconds=10.0,
        invocation_timeout_seconds=60.0,
    )
    assert int_limits == float_limits
    assert repr(vars(int_limits)) == repr(vars(float_limits))


def test_task_name_defaults_to_the_agent_name(definition: AgentDefinition) -> None:
    assert definition.task_name == "intake"
    assert replace(definition, task_name="chat").task_name == "chat"


def test_only_the_gateway_agent_keeps_conversation_history(definition: AgentDefinition) -> None:
    assert replace(definition, gateway=True, history_messages=40).history_messages == 40
    with pytest.raises(ValidationError) as error:
        replace(definition, history_messages=40)
    assert error.value.code == "internal_agent_history"
    with pytest.raises(ValidationError):
        replace(definition, gateway=True, history_messages=-1)


def test_input_budget_is_the_context_less_output_and_reserve(definition: AgentDefinition) -> None:
    assert definition.input_budget == 8192 - 1024 - 256


def test_fingerprint_changes_with_what_shapes_the_replies(definition: AgentDefinition) -> None:
    class _Dispatcher:
        def binding_fingerprint(self, refs):
            return [ref.name for ref in refs]

    dispatcher = _Dispatcher()

    same = definition.fingerprint(dispatcher)
    assert definition.fingerprint(dispatcher) == same
    assert replace(definition, instructions="Other.").fingerprint(dispatcher) != same
    assert replace(definition, handoff_targets=()).fingerprint(dispatcher) != same
