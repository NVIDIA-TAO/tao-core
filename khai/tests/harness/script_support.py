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
from khai.harness.workflow.documents import read_yaml, write_yaml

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


def writes_the_next_file(plan_id: str) -> Script:
    """The plan supervisor's way of the skills ``next-gear`` and ``workflow-yaml``: read how the plan stands,
    load the skills and the ready file, change it as the status says, check it and start it. When an earlier
    plan has run the gear, its file is the one to start, as it is."""
    status = yield from call("status", plan_id=plan_id)
    [choice] = status["next_gears"]
    loaded = yield from call("skill_load", names=["next-gear", "workflow-yaml", choice["skill"]])
    assert [one["skill"] for one in loaded["skills"]] == ["next-gear", "workflow-yaml", "deft"]
    if "earlier_file" in choice:
        earlier = yield from call("workflow_file", plan_id=plan_id, gear=choice["gear"])
        assert earlier["from_plan"] == choice["earlier_file"]["plan_id"]
        text = earlier["workflow"]
    else:
        ready = yield from call("skill_load", name=choice["skill"], file=choice["start_from"])
        document = read_yaml(ready["content"], choice["start_from"])
        document["steps"] = [step for step in document["steps"] if step.get("id") not in choice["leave_out"]]
        document["metadata"] |= {"plan": plan_id, "gear": choice["gear"], "skill": choice["skill"]}
        text = write_yaml(document)
    checked = yield from call(
        "workflow_compile", plan_id=plan_id, gear=choice["gear"], workflow=text, idempotency_key="check-1"
    )
    assert checked.get("problems") is None, checked
    yield from call("workflow_run", plan_id=plan_id, version=checked["version"], idempotency_key="run-1")
    return "Nothing had run yet, so I started the Data Gear."


__all__ = ["Script", "Scripted", "advance", "call", "writes_the_next_file"]
