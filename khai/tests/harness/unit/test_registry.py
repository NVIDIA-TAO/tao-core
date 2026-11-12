# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact version registration, selection, and private binding boundaries."""

import pytest

from khai.core.contracts.tools import ToolDefinition
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.harness.tools.registry import BoundTool, ToolEffect, ToolRef, ToolRegistry


async def handler(arguments, context):
    return {"value": arguments}


def binding(version="1", name="echo", **kwargs):
    return BoundTool(
        definition=ToolDefinition(
            name=name, version=version, description="Echo", input_schema={"type": "object"}
        ),
        handler=handler,
        **kwargs,
    )


def test_versions_are_explicit_and_order_is_preserved():
    first, second = binding(), binding("2")
    registry = ToolRegistry((first, second))
    assert registry.resolve(ToolRef(name="echo", version="2")) is second
    assert registry.definitions((first.ref,)) == (first.definition,)
    assert "handler" not in first.definition.to_dict()
    with pytest.raises(ValidationError, match="one version"):
        registry.select((first.ref, second.ref))
    with pytest.raises(ValidationError):
        registry.select((first.ref, first.ref))


def test_duplicate_binding_cannot_replace_handler():
    original = binding()
    registry = ToolRegistry((original,))
    with pytest.raises(ConflictError):
        registry.register(binding())
    assert registry.resolve(original.ref) is original
    with pytest.raises(NotFoundError):
        registry.resolve(ToolRef(name="echo", version="9"))


def test_selection_order_preserves_multiple_distinct_model_visible_names():
    first, second = binding(name="one"), binding(name="two")
    registry = ToolRegistry((first, second))
    assert registry.select((second.ref, first.ref)) == (second, first)
    assert registry.definitions((second.ref, first.ref)) == (second.definition, first.definition)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_timeouts(timeout):
    with pytest.raises(ValidationError):
        binding(timeout_seconds=timeout)


def test_sync_handlers_and_wrong_registration_types_rejected():
    with pytest.raises(ValidationError):
        BoundTool(definition=binding().definition, handler=lambda a, c: {})
    with pytest.raises(ValidationError):
        ToolRegistry().register(object())
    with pytest.raises(ValidationError):
        ToolRegistry().resolve("echo")


def test_async_callable_object():
    class Handler:
        async def __call__(self, args, context):
            return {}

    assert BoundTool(definition=binding().definition, handler=Handler()).ref == binding().ref
    with pytest.raises(ValidationError) as failure:
        BoundTool(definition=binding().definition, handler=Handler)
    assert failure.value.code == "invalid_tool_handler"


@pytest.mark.parametrize(
    "options",
    [
        {"effect": "read_only"},
        {"max_output_bytes": 0},
        {"max_output_bytes": True},
        {"implementation_version": ""},
    ],
)
def test_invalid_execution_policy_rejected_at_registration(options):
    with pytest.raises(ValidationError):
        binding(**options)


def test_resolved_binding_fingerprint_tracks_definition_and_execution_policy():
    from dataclasses import replace

    original = binding(timeout_seconds=1)
    expected = ToolRegistry((original,)).fingerprint((original.ref,))
    equivalent = replace(original, timeout_seconds=1.0)
    assert ToolRegistry((equivalent,)).fingerprint((original.ref,)) == expected
    changes = (
        replace(original, definition=replace(original.definition, description="Changed")),
        replace(original, effect=ToolEffect.READ_ONLY),
        replace(original, timeout_seconds=2),
        replace(original, max_output_bytes=1024),
        replace(original, implementation_version="implementation-2"),
    )
    assert all(ToolRegistry((item,)).fingerprint((item.ref,)) != expected for item in changes)
