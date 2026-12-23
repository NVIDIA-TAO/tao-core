# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``guide`` tool: an agent reads one of its packaged guides (``agents/guides.py``).

A role with guides (``KhaiCvRole.guides``) gets the tool in its allowlist; the binding's
``topic`` enum is the loaded guides' topics. The tool returns ``{topic, text}`` — the guide's
body without its front matter — and reads nothing else.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.harness.agents.definitions import ToolRef
from khai.harness.agents.guides import AgentGuides
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

GUIDE_TOOL = ToolRef(name="guide", version="1")


def guide_binding(guides: AgentGuides) -> BoundTool:
    """The registry binding of the ``guide`` tool over ``guides``."""

    async def guide(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        topic = arguments.get("topic")
        found = guides.get(topic)
        if found is None:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=f"No guide {topic!r}: the topics are {', '.join(guides.topics)}",
                details={"error": {"code": "unknown_guide"}},
            )
        return {"topic": found.topic, "text": found.text}

    return BoundTool(
        definition=ToolDefinition(
            name=GUIDE_TOOL.name,
            version=GUIDE_TOOL.version,
            description="Read one of your guides for a rare situation.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["topic"],
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": list(guides.topics),
                        "description": "A guide's name",
                    }
                },
            },
        ),
        handler=guide,
        effect=ToolEffect.READ_ONLY,
    )
