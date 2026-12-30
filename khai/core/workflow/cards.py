# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step cards: ``skill.yaml``, what one step of a skill runs, needs, takes in and gives out.

A card is written by the skill's developer and read by code; ``SKILL.md`` beside it is for the AI. A skill
with one step puts the step's fields at the top of the file, a skill with several lists them under
``steps:``. A workflow names a step as ``<skill>`` or ``<skill>/<step>``.

``parse_cards`` checks one file and returns its cards with every default filled in. It reads no file and
knows no image, component or method: the compile step checks those against the site.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.names import (
    CARD_NAME,
    CARD_VERSION,
    IMAGE_NAME,
    SKILL_NAME,
    STEP_NAME,
    VALUE_NAME,
    AgentTool,
    Cause,
    StepType,
)
from khai.core.workflow.problems import closed, problems, refuse
from khai.core.workflow.references import (
    CARD_SOURCES,
    Reference,
    has_reference,
    reference_problems,
    references,
)

GPUS_OF_PLAN = "plan"  # ``gpu: plan``: as many GPUs as the plan says
NO_NETWORK = "none"
IN_LOOP = "in_loop"  # an input that must be connected inside a loop, though it may be empty in round 1
ADDED_BY_KHAI = "khai"  # an input or a setting that code fills in; a workflow file cannot
FOLDER_FORMAT = "folder"  # an input that is a folder of the user: its files can change between plans
RUNTIME = "runtime"  # under ``with:``, the settings that cannot change a result, so no setting has this name
VALUE_TYPES = ("string", "integer", "number", "boolean", "object", "array", "json")
RETRY_CAUSES = tuple(
    cause.value
    for cause in Cause
    if cause.outside or cause in (Cause.PROGRAM_ERROR, Cause.KILLED, Cause.BAD_OUTPUT, Cause.AGENT_FAILED)
)
MAX_ATTEMPTS = 5
DEFAULT_TIMEOUT = {StepType.DOCKER: "24h", StepType.CODE: "10m"}
GATEWAY_SANDBOX, GPU_SANDBOX = "gateway", "gpu"  # where the scripts of an agent run
AGENT_LIMITS = {"model_turns": 12, "tool_calls": 32, "seconds": 600}
SANDBOX_SECONDS = 300  # what a step may take to make and to delete its sandbox, besides the agent's time

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_DURATION = re.compile(r"([1-9][0-9]*)([smhd])")
_BYTES = r"[1-9][0-9]*[kmg]"
_REFERENCE = r"\$\{[^{}]+\}"


def seconds(value: str | int) -> int:
    """A duration in seconds: ``90s``, ``30m``, ``2h``, ``1d``, or a number of seconds."""
    if type(value) is int and value > 0:
        return value
    match = _DURATION.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValidationError("invalid_duration", "A duration is a number with s, m, h or d, such as 2h")
    return int(match[1]) * _UNITS[match[2]]


def _named(value: Mapping[str, Any], pattern: str = VALUE_NAME) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": dict(value),
        "propertyNames": {"pattern": f"^{pattern}$"},
    }


_TEXT = {"type": "string", "minLength": 1}
_IMAGE = {
    "type": "string",
    "pattern": f"^{IMAGE_NAME}$",
    "description": "must be the name of an image of the site, such as pytorch",
}
_TEMPLATE = {}  # any JSON value; its references are checked apart
_DURATION_SCHEMA = {
    "anyOf": [{"type": "string", "pattern": f"^{_DURATION.pattern}$"}, {"type": "integer", "minimum": 1}],
    "description": "must be a duration such as 90s, 30m or 2h",
}
_LIMITS = {
    "enum": {"type": "array", "minItems": 1},
    "min": {"type": "number"},
    "max": {"type": "number"},
    "description": {"type": "string"},
}
_VALUE = {
    "format": _TEXT,
    "type": {"enum": list(VALUE_TYPES)},
    "description": {"type": "string"},
}
_INPUT = closed(
    {**_VALUE, "required": {"enum": [True, False, IN_LOOP]}, "added_by": {"const": ADDED_BY_KHAI}}
)
_PARAM = closed(
    {
        **_LIMITS,
        "type": {"enum": list(VALUE_TYPES)},
        "default": _TEMPLATE,
        "required": {"type": "boolean"},
        "added_by": {"const": ADDED_BY_KHAI},
    },
    "type",
)
_OUTPUT = closed({**_VALUE, **_LIMITS, "from": _TEXT, "path": _TEXT, "required": {"type": "boolean"}})
_JOB = closed(
    {
        "operation": _TEXT,
        "component": _TEXT,
        "method": _named({"type": "string", "minLength": 1}),
        "request": {"type": "object"},
        "request_from": _TEXT,
    },
    "operation",
)
_TASKS = {
    StepType.DOCKER.value: closed(
        {
            "type": {"const": StepType.DOCKER.value},
            "image": _IMAGE,
            "command": {"type": "array", "items": _TEXT, "minItems": 1},
            "job": _JOB,
            "env": _named({"type": "string"}, "[A-Za-z_][A-Za-z0-9_]*"),
        },
        "type",
        "image",
    ),
    StepType.CODE.value: closed(
        {
            "type": {"const": StepType.CODE.value},
            "function": _TEXT,
            "rule": _TEXT,
            "request": {"type": "object"},
        },
        "type",
        "function",
    ),
    StepType.AGENT.value: closed(
        {
            "type": {"const": StepType.AGENT.value},
            "image": _IMAGE,
            "tools": {
                "type": "array",
                "items": {"enum": [tool.value for tool in AgentTool]},
                "minItems": 1,
                "uniqueItems": True,
            },
            "limits": closed(
                {
                    "model_turns": {"type": "integer", "minimum": 1, "maximum": 100},
                    "tool_calls": {"type": "integer", "minimum": 1, "maximum": 500},
                    "seconds": {"type": "integer", "minimum": 10, "maximum": 86400},
                }
            ),
        },
        "type",
        "tools",
    ),
}
_NAMES = {"type": "array", "items": {"type": "string", "pattern": f"^{VALUE_NAME}$"}, "uniqueItems": True}
_REQUIREMENTS = closed(
    {
        "gpu": {
            "anyOf": [{"type": "integer", "minimum": 0, "maximum": 64}, {"const": GPUS_OF_PLAN}],
            "description": "must be a number of GPUs, or plan",
        },
        "gpu_type": _TEXT,
        "worker": _TEXT,
        "shm": {"type": "string", "pattern": f"^{_BYTES}$"},
        "memory": {"type": "string", "pattern": f"^{_BYTES}$"},
        "cpus": {"type": "number", "exclusiveMinimum": 0},
        "network": {
            "anyOf": [{"const": NO_NETWORK}, _NAMES],
            "description": "must be none, or a list of the services the step calls",
        },
        "secrets": _NAMES,
        "sandbox": {"enum": [GATEWAY_SANDBOX, GPU_SANDBOX]},
    }
)
_STOP = closed(
    {
        "value": {"type": "string", "pattern": rf"^{_REFERENCE}$"},
        "equals": {"type": ["string", "number", "boolean"]},
        "reason": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
        "in_a_row": {
            "anyOf": [{"type": "integer", "minimum": 1}, {"type": "string", "pattern": rf"^{_REFERENCE}$"}],
            "description": "must be a number of rounds, or one reference to it",
        },
    },
    "value",
    "equals",
    "reason",
)
_STEP_FIELDS = {
    "description": _TEXT,
    "task": {"type": "object", "required": ["type"], "properties": {"type": {"enum": list(_TASKS)}}},
    "requirements": _REQUIREMENTS,
    "after": {"type": "array", "items": {"type": "string", "pattern": f"^{CARD_NAME}$"}, "uniqueItems": True},
    "inputs": _named(_INPUT),
    "params": _named(_PARAM),
    "params_from": _TEXT,
    "outputs": {**_named(_OUTPUT), "minProperties": 1},
    "stop_if": {"type": "array", "items": _STOP},
    "timeout": _DURATION_SCHEMA,
    "retry": closed(
        {
            "max_attempts": {"type": "integer", "minimum": 1, "maximum": MAX_ATTEMPTS},
            "on": {"type": "array", "items": {"enum": list(RETRY_CAUSES)}, "uniqueItems": True},
        },
        "max_attempts",
        "on",
    ),
    "on_error": closed({"use": {"type": "object"}}, "use"),
}
HEADER = {  # what the top of every ``skill.yaml`` says
    "apiVersion": {"const": CARD_VERSION},
    "name": {"type": "string", "pattern": f"^{SKILL_NAME}$"},
    "version": {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+$"},
    "description": _TEXT,
}
_ONE_STEP = closed({**HEADER, **_STEP_FIELDS}, *HEADER, "task", "outputs")
_STEPS = closed(
    {
        **HEADER,
        "steps": {**_named(closed(_STEP_FIELDS, "task", "outputs"), STEP_NAME), "minProperties": 1},
    },
    *HEADER,
    "steps",
)


@dataclass(frozen=True)
class StepCard:
    """One step of a skill: ``uses`` is its name in a workflow file, ``body`` its fields with every default
    filled in (``task``, ``requirements``, ``after``, ``inputs``, ``params``, ``params_from``, ``outputs``,
    ``stop_if``, ``timeout`` in seconds, ``retry``, ``on_error``)."""

    uses: str
    skill: str
    version: str
    description: str
    body: Mapping[str, Any]

    @property
    def type(self) -> StepType:
        """What the step runs."""
        return StepType(self.body["task"]["type"])

    @property
    def inputs(self) -> Mapping[str, Mapping[str, Any]]:
        """The inputs by name: ``format`` or ``type``, ``required`` and perhaps ``added_by``."""
        return self.body["inputs"]

    @property
    def params(self) -> Mapping[str, Mapping[str, Any]]:
        """The settings a workflow may change, by name."""
        return self.body["params"]

    @property
    def outputs(self) -> Mapping[str, Mapping[str, Any]]:
        """The outputs by name."""
        return self.body["outputs"]


def value_kind(rule: Mapping[str, Any]) -> str:
    """What an input or an output holds: its format, or the type of a plain value."""
    return rule.get("format") or rule["type"]


def plan_values_of_command(card: StepCard) -> tuple[Reference, ...]:
    """The values of the plan that the program of a ``command:`` gets as they are: those in its command, in
    its environment and in the defaults of its settings."""
    task = card.body["task"]
    if "command" not in task:
        return ()
    read = (task["command"], task.get("env"), [rule.get("default") for rule in card.params.values()])
    return tuple(dict.fromkeys(one for one in references(read) if one.source == "plan"))


def parse_cards(document: Any, name: str) -> tuple[StepCard, ...]:
    """The cards of the skill ``name`` from its ``skill.yaml`` (already read as YAML). A skill inside a master
    skill has the names of both folders, such as ``data-gear/mine``, and its card has the last one.
    ``ValidationError`` (``invalid_step_card``) lists every problem at once."""
    found = _document_problems(document, name)
    if not found:
        for step, body in _bodies(document).items():
            found += _body_problems(body, step or "")
    refuse("invalid_step_card", f"The step card of the skill {name} has problems:", found)
    return tuple(
        StepCard(
            uses=name if step is None else f"{name}/{step}",
            skill=name,
            version=document["version"],
            description=body.get("description", document["description"]),
            body=_with_defaults(body),
        )
        for step, body in _bodies(document).items()
    )


def _bodies(document: Mapping[str, Any]) -> dict[str | None, Mapping[str, Any]]:
    """The step bodies by step name; None is the only step of a card without ``steps:``."""
    if "steps" in document:
        return dict(document["steps"])
    return {None: {field: value for field, value in document.items() if field in _STEP_FIELDS}}


def _document_problems(document: Any, name: str) -> list[str]:
    if not isinstance(document, Mapping):
        return ["the file must be a mapping"]
    if document.get("apiVersion") != CARD_VERSION:
        return [f"apiVersion must be {CARD_VERSION}: this KHAI reads no other version"]
    found = problems(document, _STEPS if "steps" in document else _ONE_STEP)
    folder = name.rpartition("/")[2]
    if not found and document["name"] != folder:
        found.append(f"name must be the skill's folder name, {folder}")
    return found


def _body_problems(body: Mapping[str, Any], where: str) -> list[str]:
    """What the JSON Schema of the whole card cannot say about one step."""
    task = body["task"]
    prefix = f"{where}." if where else ""
    found = problems(task, _TASKS[task["type"]], f"{prefix}task")
    if found:
        return found
    if task["type"] == StepType.DOCKER and ("command" in task) == ("job" in task):
        found.append(f"{prefix}task: a docker step has either a command or a job")
    for side in ("inputs", "outputs"):
        for key, rule in body.get(side, {}).items():
            if ("format" in rule) == ("type" in rule):
                found.append(f"{prefix}{side}.{key}: must have either a format or a type")
    found += _output_problems(body, prefix)
    found += _reference_problems(body, prefix)
    more_problems = _agent_problems if task["type"] == StepType.AGENT else _place_problems
    found += more_problems(body, prefix)
    for key, rule in body.get("params", {}).items():
        # a value of the plan can be empty, so a setting that takes it may be optional
        if not rule.get("required", True) and "default" in rule and not has_reference(rule["default"]):
            found.append(f"{prefix}params.{key}: a setting with a default is never empty, so drop required")
        if key == RUNTIME:
            found.append(f"{prefix}params.{key}: a setting cannot have the name {RUNTIME}")
    if body.get("on_error") is not None:
        use = body["on_error"]["use"]
        found += [
            f"{prefix}on_error.use.{key}: the step has no such output"
            for key in use
            if key not in body["outputs"]
        ]
        found += [
            f"{prefix}on_error.use: the step must always give {key}, so it needs a value here"
            for key, rule in body["outputs"].items()
            if rule.get("required", True) and use.get(key) is None
        ]
    return found


def _place_problems(body: Mapping[str, Any], prefix: str) -> list[str]:
    """What a program or a rule of KHAI cannot ask of the place it runs in."""
    requirements, found = body.get("requirements", {}), []
    network = requirements.get("network", NO_NETWORK)
    found += [
        f"{prefix}requirements.secrets: the step gets the key of {name}, so its network must list {name}"
        for name in requirements.get("secrets", [])
        if network == NO_NETWORK or name not in network
    ]
    if "sandbox" in requirements:
        found.append(f"{prefix}requirements.sandbox: only an agent step has a sandbox")
    return found


def _agent_problems(body: Mapping[str, Any], prefix: str) -> list[str]:
    """The tools of an agent, what it gives out and the place its scripts run in must fit together."""
    task, requirements = body["task"], body.get("requirements", {})
    tools = [AgentTool(name) for name in task["tools"]]
    scripts = [tool for tool in tools if tool.runs_scripts]
    files = [name for name, rule in body["outputs"].items() if "format" in rule]
    sandbox = requirements.get("sandbox")
    found = []
    if AgentTool.SUBMIT_RESULT not in tools:
        found.append(f"{prefix}task.tools: an agent answers with submit_result, so the list needs it")
    if files and AgentTool.WRITE_OUTPUT not in tools:
        found += [
            f"{prefix}outputs.{name}: an agent saves an output with a format with write_output, so its tools"
            " must list it"
            for name in files
        ]
    if AgentTool.READ_INPUT in tools and not body.get("inputs"):
        found.append(f"{prefix}task.tools: read_input reads the inputs, and the card has none")
    if AgentTool.WRITE_OUTPUT in tools and not files:
        found.append(f"{prefix}task.tools: write_output saves outputs with a format, and the card has none")
    if scripts and sandbox is None:
        found.append(
            f"{prefix}requirements.sandbox: {scripts[0]} runs scripts in a sandbox, so say which one:"
            f" {GATEWAY_SANDBOX} or {GPU_SANDBOX}"
        )
    if sandbox is not None and not scripts:
        found.append(
            f"{prefix}requirements.sandbox: only exec_python and exec_bash need a sandbox. Leave the line out"
        )
    if (requirements.get("network") or NO_NETWORK) != NO_NETWORK:
        found.append(f"{prefix}requirements.network: an agent step has no network")
    if requirements.get("secrets"):
        found.append(f"{prefix}requirements.secrets: an agent step gets no keys")
    where = f"a step with sandbox: {sandbox}" if sandbox else "a step without a sandbox"
    allowed = ("gpu", "gpu_type", "worker", "memory", "cpus") if sandbox == GPU_SANDBOX else ()
    found += [
        f"{prefix}requirements.{name}: {where} cannot have it"
        for name in ("gpu", "gpu_type", "worker", "shm", "memory", "cpus")
        if requirements.get(name) and name not in allowed
    ]
    if sandbox == GPU_SANDBOX:
        if not requirements.get("gpu"):
            found.append(f"{prefix}requirements.gpu: sandbox: {GPU_SANDBOX} needs at least one GPU")
        if "image" not in task:
            found.append(f"{prefix}task.image: sandbox: {GPU_SANDBOX} needs the image of the sandbox")
    elif "image" in task:
        found.append(
            f"{prefix}task.image: the sandbox of the gateway has the site's image. Leave the line out"
        )
    if "timeout" in body:
        found.append(f"{prefix}timeout: the time limit of an agent is under task.limits, as seconds")
    return found


def _output_problems(body: Mapping[str, Any], prefix: str) -> list[str]:
    """Where each output comes from depends on what the step runs."""
    task, found = body["task"], []
    for key, rule in body["outputs"].items():
        sources = [name for name in ("from", "path") if name in rule]
        if "job" in task and sources != ["from"]:
            found.append(
                f"{prefix}outputs.{key}: a job's output says where it is in the result (from: result.…)"
            )
        elif "command" in task and sources != ["path"]:
            found.append(
                f"{prefix}outputs.{key}: a command's output names the file the program writes (path:)"
            )
        elif task["type"] != StepType.DOCKER and sources:
            found.append(f"{prefix}outputs.{key}: only a docker step has from: or path:")
        if rule.get("format") == FOLDER_FORMAT:
            found.append(
                f"{prefix}outputs.{key}: an output is one file. Pack the folder into an archive, and give its"
                " format a name of its own"
            )
        if "from" in rule and rule["from"].split(".")[0] != "result":
            found.append(f"{prefix}outputs.{key}: from: must start with result")
        if "path" in rule and (rule["path"].startswith("/") or ".." in rule["path"].split("/")):
            found.append(f"{prefix}outputs.{key}: path: must stay inside the step's output folder")
    return found


def _reference_problems(body: Mapping[str, Any], prefix: str) -> list[str]:
    """Each reference names a source a card may use, and an input, a setting or an output it lists."""
    found = [f"{prefix[:-1] or 'the card'}: {text}" for text in reference_problems(body)]
    if found:
        return found
    found += [
        f"{prefix}requirements: {reference} is no value of the plan. KHAI looks for a worker before the step"
        " has its inputs and settings, so only ${plan.…} can be here"
        for reference in references(body.get("requirements", {}))
        if reference.source != "plan"
    ]
    listed = {"inputs": body.get("inputs", {}), "with": body.get("params", {}), "outputs": body["outputs"]}
    kinds = {"inputs": "input", "with": "setting", "outputs": "output"}
    for reference in references(body):
        source = reference.source
        if source not in CARD_SOURCES:
            found.append(f"{prefix}{reference}: a step card cannot read {source}")
        elif source in listed and reference.path[0] not in listed[source]:
            if (
                source != "with" or "params_from" not in body
            ):  # the method's own settings: the site knows them
                found.append(f"{prefix}{reference}: the card lists no such {kinds[source]}")
    early = {field: value for field, value in body.items() if field != "stop_if"}
    found += [
        f"{prefix}{reference}: only stop_if can read an output, because it has no value before the step ends"
        for reference in references(early)
        if reference.source == "outputs"
    ]
    if body["task"]["type"] == StepType.DOCKER:
        read = {reference.path[0] for reference in references(body["task"]) if reference.source == "inputs"}
        found += [
            f"{prefix}inputs.{name}: the task never reads this input"
            for name in listed["inputs"]
            if name not in read
        ]
    return found


def _with_defaults(body: Mapping[str, Any]) -> dict[str, Any]:
    task, requirements = body["task"], body.get("requirements", {})
    if task["type"] == StepType.AGENT:
        task = {**task, "limits": {**AGENT_LIMITS, **task.get("limits", {})}}
        timeout = task["limits"]["seconds"] + (SANDBOX_SECONDS if "sandbox" in requirements else 0)
    else:
        timeout = seconds(body.get("timeout", DEFAULT_TIMEOUT[StepType(task["type"])]))
    return {
        "task": task,
        "requirements": {"gpu": 0, "network": NO_NETWORK, "secrets": [], **requirements},
        "after": list(body.get("after", [])),
        "inputs": {name: {"required": True, **rule} for name, rule in body.get("inputs", {}).items()},
        "params": {name: {"required": True, **rule} for name, rule in body.get("params", {}).items()},
        "params_from": body.get("params_from"),
        "outputs": {name: {"required": True, **rule} for name, rule in body["outputs"].items()},
        "stop_if": list(body.get("stop_if", [])),
        "timeout": timeout,
        "retry": dict(body.get("retry", {"max_attempts": 1, "on": []})),
        "on_error": body.get("on_error"),
    }


__all__ = [
    "ADDED_BY_KHAI",
    "AGENT_LIMITS",
    "FOLDER_FORMAT",
    "GATEWAY_SANDBOX",
    "GPUS_OF_PLAN",
    "GPU_SANDBOX",
    "HEADER",
    "IN_LOOP",
    "NO_NETWORK",
    "RUNTIME",
    "SANDBOX_SECONDS",
    "StepCard",
    "VALUE_TYPES",
    "parse_cards",
    "plan_values_of_command",
    "seconds",
    "value_kind",
]
