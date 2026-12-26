# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real agents whose model is made up: it follows a script.

A script is a generator. It yields the next call (the tool's name and its arguments), gets what the tool gave
(``ToolResult``), and returns the agent's last words.
"""

from collections.abc import Generator
from typing import Any

from khai.core.contracts.llm import FinishReason, LLMRequest, LLMTurn
from khai.core.contracts.tools import ToolCall, ToolResult

Script = Generator[tuple[str, dict[str, Any]], ToolResult | None, str]


class Scripted:
    """The model of one agent run (``LLMPort``). ``requests``: what it was asked."""

    def __init__(self, script: Script) -> None:
        self.script, self.requests = script, []

    async def generate(self, request: LLMRequest) -> LLMTurn:
        """The next call of the script, or its last words."""
        self.requests.append(request)
        step = advance(self.script, request.messages[-1].tool_result)
        if isinstance(step, str):
            return LLMTurn(text=step, finish_reason=FinishReason.END_TURN)
        tool, arguments = step
        call = ToolCall(call_id=f"call-{len(self.requests)}", name=tool, arguments=arguments)
        return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,))


def advance(script: Script, given: ToolResult | None) -> tuple[str, dict[str, Any]] | str:
    """What a script does next, now that a tool has given this: its next call, or its last words."""
    try:
        return script.send(given)
    except StopIteration as end:
        return end.value


def call(tool: str, **arguments: Any) -> Generator[tuple[str, dict[str, Any]], ToolResult, Any]:
    """One call in a script: what the tool gives, without what is around it."""
    given = yield tool, arguments
    assert given.ok, given
    output = given.to_dict()["output"]
    return output.get("result", output)


__all__ = ["Script", "Scripted", "advance", "call"]
