# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``exec_bash`` and ``exec_python`` tools: an agent runs a script it wrote in its owner's
sandbox (``khai.core.interfaces.sandbox.CodeSandbox``).

An agent that has them also has the ``run-code`` skill (``SANDBOX_SKILL``), which says what the
sandbox holds and how to work in it. Each result is small (the sandbox keeps only the start and end
of a long output), and the tool-result window clears it, and the script in its call, once newer
results come (``khai.harness.context.tool_results``).
"""

from collections.abc import Mapping
from typing import Any

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError
from khai.core.interfaces.sandbox import CodeSandbox
from khai.harness.agents.definitions import ToolRef
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

EXEC_BASH = "exec_bash"
EXEC_PYTHON = "exec_python"
SANDBOX_TOOL_REFS = (ToolRef(name=EXEC_BASH, version="1"), ToolRef(name=EXEC_PYTHON, version="1"))
SANDBOX_SKILL = "run-code"
DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600
MAX_SCRIPT_CHARS = 200_000
TRUNCATED = (
    "Only the start and end of the output are shown. Write long output to a file in your working "
    "folder and print just what you need from it (head, tail, grep, counts)."
)
STOPPED = {
    "timeout": "The script passed its timeout and was stopped; what it printed before is shown.",
    "output_limit": (
        "The script printed too much and was stopped. Write long output to a file in your working "
        "folder and print just what you need from it."
    ),
}
# A script ends with the gateway that started it, so an agent's run does not have to wait for it.
CUT_OFF = ToolFailure(
    kind=ToolFailureKind.CANCELLED,
    message=(
        "The gateway stopped while this script ran, and the script with it. What it printed is lost, and "
        "the working folder is empty again."
    ),
)


def _own_sandbox(writable: tuple[str, ...]) -> str:
    """The sandbox of an agent that talks with a user, in the words of its tools."""
    kept = "the datasets read-only, "
    if writable:
        kept = f"the datasets read-only except {', '.join(writable)}, which the script may change, "
    return (
        f"your sandbox (load the `{SANDBOX_SKILL}` skill first): no network, {kept}the files in your working "
        "folder kept between calls"
    )


def _definition(name: str, language: str, place: str) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        version="1",
        description=(
            f"Run a {language} script in {place}. "
            "Returns its exit code and the start and end of its stdout and stderr. "
            "A program that it leaves running in the background ends with it."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["script"],
            "properties": {
                "script": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SCRIPT_CHARS,
                    "description": f"The whole {language} script; it starts in your working folder",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_SECONDS,
                    "description": (
                        f"Seconds before the script is stopped (default {DEFAULT_TIMEOUT_SECONDS})"
                    ),
                },
            },
        },
    )


def sandbox_bindings(sandbox: CodeSandbox, place: str | None = None) -> tuple[BoundTool, ...]:
    """``exec_bash`` and ``exec_python`` over ``sandbox``, for the owner of each agent turn. ``place``: what
    the agent hears about the sandbox, when it is not the one of a user."""

    def bind(name: str, language: str, interpreter: str) -> BoundTool:
        async def run(
            arguments: Mapping[str, Any], context: ToolContext
        ) -> Mapping[str, Any] | ToolFailure:
            timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
            try:
                result = dict(await sandbox.run(context.owner, interpreter, arguments["script"], timeout))
            except KhaiError as error:
                return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=error.info.message)
            stopped = result.get("stopped")
            if stopped:
                result["note"] = STOPPED.get(stopped, f"The script was stopped ({stopped}).")
            elif result.get("truncated"):
                result["note"] = TRUNCATED
            return result

        return BoundTool(
            definition=_definition(name, language, place or _own_sandbox(sandbox.writable)),
            handler=run,
            effect=ToolEffect.SIDE_EFFECTING,
            timeout_seconds=MAX_TIMEOUT_SECONDS + 60,  # the script's own timeout, then the kill
            interrupted=CUT_OFF,
        )

    return bind(EXEC_BASH, "bash", "bash"), bind(EXEC_PYTHON, "Python 3", "python")
