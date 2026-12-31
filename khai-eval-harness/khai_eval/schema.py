# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``task.yaml`` (what to test) and ``run.yaml`` (which KHAI, how many trials), read and checked.

Unknown keys are refused: a misspelt ``noise_flor`` must not silently fall back to a default.
``${NAME}`` in a string is replaced from the environment, so data locations stay out of the repo.
"""

from __future__ import annotations

import math
import os
import re
import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from khai_eval.errors import ConfigError

DEFT, NEGATIVE = "deft", "negative"
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")


@dataclass(frozen=True)
class Fact:
    """Something the user knows and tells KHAI only when asked: ``match`` is a regex on KHAI's reply."""

    name: str
    match: str
    answer: str


@dataclass(frozen=True)
class AnswerKey:
    """What a correct run does. ``must_ask``: facts KHAI has to ask for. ``refusal``: a regex the reply of a
    negative task must match (KHAI names the real reason)."""

    must_ask: list[str] = field(default_factory=list)
    refusal: str | None = None


@dataclass(frozen=True)
class Kpi:
    metric: str
    target: float


@dataclass(frozen=True)
class Anchors:
    """Scores on the hidden test. ``start``: the starting checkpoint (s = 0). ``reference``: the expert's
    model (s = 1). Leave one out until it is measured; it is never guessed."""

    start: float | None = None
    reference: float | None = None


@dataclass(frozen=True)
class Budget:
    gpu_hours: float
    wall_hours: float


@dataclass(frozen=True)
class HiddenTest:
    """The data only the harness reads: ``annotations`` (JSON lines) and the folder its ``file_name`` is in."""

    annotations: str
    images: str


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    request: str
    budget: Budget
    suite: str = "capability"
    facts: list[Fact] = field(default_factory=list)
    answer_key: AnswerKey = field(default_factory=AnswerKey)
    kpi: Kpi | None = None
    anchors: Anchors = field(default_factory=Anchors)
    noise_floor: float | None = None
    hidden_test: HiddenTest | None = None


@dataclass(frozen=True)
class Khai:
    """The KHAI under test. ``checkout``: its ``khai/`` folder. ``command`` starts the gateway there and ``worker``
    its GPU worker, which runs the plan's jobs in Docker (the harness adds ``--config``). ``stores``: the ``data``
    and ``models`` folders KHAI may read, kept between trials; KHAI refuses a dataset outside ``data``.
    ``env_file`` holds the credentials: it is passed to KHAI by path and never read or recorded here."""

    label: str
    checkout: str
    command: list[str]
    worker: list[str]
    adapter: str = "v01"
    stores: dict[str, str] = field(default_factory=dict)
    env_file: str | None = None
    site_file: str | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Variant:
    name: str
    env: dict[str, str] = field(default_factory=dict)
    disable: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Grader:
    """``embed``: the command that writes ``predictions.jsonl`` (one embedding per row) for a checkpoint. Its
    ``{checkpoint}``, ``{data}``, ``{images}`` and ``{output}`` are filled in by the harness."""

    embed: list[str]
    timeout_hours: float = 6.0


@dataclass(frozen=True)
class Limits:
    max_turns: int = 10
    turn_seconds: float = 1800
    start_seconds: float = 120
    poll_seconds: float = 15
    stop_seconds: float = 300
    infra_retries: int = 1


@dataclass(frozen=True)
class Run:
    khai: Khai
    trials: int = 3
    variants: list[Variant] = field(default_factory=lambda: [Variant("full")])
    grader: Grader | None = None
    limits: Limits = field(default_factory=Limits)


def load_task(path: str | Path) -> Task:
    task = _load(Task, path)
    if task.kind not in (DEFT, NEGATIVE):
        raise ConfigError(f"{path}: kind: must be {DEFT} or {NEGATIVE}, not {task.kind!r}")
    if not _ID.fullmatch(task.id):
        raise ConfigError(f"{path}: id: use lower-case letters, digits, '.', '_' and '-'")
    names = [fact.name for fact in task.facts]
    if len(set(names)) != len(names):
        raise ConfigError(f"{path}: facts: names must be unique")
    for name in task.answer_key.must_ask:
        if name not in names:
            raise ConfigError(f"{path}: answer_key.must_ask: no fact is named {name!r}")
    for where, pattern in [*((f"facts.{f.name}.match", f.match) for f in task.facts),
                           ("answer_key.refusal", task.answer_key.refusal)]:
        _check_regex(path, where, pattern)
    for where, value in (("budget.gpu_hours", task.budget.gpu_hours), ("budget.wall_hours", task.budget.wall_hours)):
        if value <= 0:
            raise ConfigError(f"{path}: {where}: must be more than 0")
    if task.noise_floor is not None and task.noise_floor < 0:
        raise ConfigError(f"{path}: noise_floor: must be 0 or more")
    if task.kind == DEFT:
        for name in ("kpi", "hidden_test"):
            if getattr(task, name) is None:
                raise ConfigError(f"{path}: {name}: a {DEFT} task needs it")
        anchors = task.anchors
        if None not in (anchors.start, anchors.reference) and anchors.reference <= anchors.start:
            raise ConfigError(f"{path}: anchors: reference must be above start")
    elif task.answer_key.refusal is None:
        raise ConfigError(f"{path}: answer_key.refusal: a {NEGATIVE} task needs it")
    return task


def load_run(path: str | Path) -> Run:
    run = _load(Run, path)
    if run.trials < 1:
        raise ConfigError(f"{path}: trials: must be at least 1")
    if not run.khai.command or not run.khai.worker or (run.grader is not None and not run.grader.embed):
        raise ConfigError(f"{path}: khai.command, khai.worker and grader.embed: must not be empty")
    for name, folder in run.khai.stores.items():
        if name not in ("data", "models") or not Path(folder).is_absolute():
            raise ConfigError(f"{path}: khai.stores.{name}: only data and models, each an absolute path")
    names = [variant.name for variant in run.variants]
    if not names or len(set(names)) != len(names):
        raise ConfigError(f"{path}: variants: needs at least one, with unique names")
    for variant in run.variants:
        if not _ID.fullmatch(variant.name):
            raise ConfigError(f"{path}: variants: {variant.name!r}: use lower-case letters, digits, '.', '_', '-'")
        if variant.disable:
            raise ConfigError(
                f"{path}: variants.{variant.name}.disable: this KHAI has no switch to turn off "
                f"{', '.join(variant.disable)}, so the run would not be an ablation"
            )
    limits = run.limits
    if limits.max_turns < 1 or limits.infra_retries < 0:
        raise ConfigError(f"{path}: limits: max_turns must be at least 1 and infra_retries 0 or more")
    for name in ("turn_seconds", "start_seconds", "poll_seconds", "stop_seconds"):
        if getattr(limits, name) <= 0:
            raise ConfigError(f"{path}: limits.{name}: must be more than 0")
    for name in [*run.khai.env, *(name for variant in run.variants for name in variant.env)]:
        if re.search(r"KEY|TOKEN|SECRET|PASSWORD|AUTHORIZATION", name, re.IGNORECASE):
            raise ConfigError(f"{path}: env.{name}: credentials belong in khai.env_file, not in a run file")
    return run


def _check_regex(path: Any, where: str, pattern: str | None) -> None:
    try:
        re.compile(pattern or "")
    except re.error as error:
        raise ConfigError(f"{path}: {where}: not a valid regex: {error}") from None


def _load(kind: type, path: str | Path) -> Any:
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: cannot be read: {error}") from None
    try:
        return _build(kind, document, "")
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from None


def _build(kind: Any, value: Any, where: str) -> Any:
    """``value`` as ``kind`` (a dataclass, ``list``, ``dict``, optional or plain type), or ConfigError naming
    the field."""
    label = where or "the file"
    if isinstance(kind, types.UnionType):  # only ``X | None`` is used
        if value is None:
            return None
        return _build(next(a for a in kind.__args__ if a is not type(None)), value, where)
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise ConfigError(f"{label}: must be a mapping")
        hints = typing.get_type_hints(kind)
        known = {item.name: item for item in fields(kind)}
        prefix = f"{where}." if where else ""
        for key in value:
            if key not in known:
                raise ConfigError(f"{prefix}{key}: unknown field (known: {', '.join(known)})")
        built = {}
        for name, item in known.items():
            if name in value:
                built[name] = _build(hints[name], value[name], prefix + name)
            elif item.default is MISSING and item.default_factory is MISSING:
                raise ConfigError(f"{prefix}{name}: missing")
        return kind(**built)
    origin = typing.get_origin(kind)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{label}: must be a list")
        return [_build(typing.get_args(kind)[0], item, f"{where}[{i}]") for i, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{label}: must be a mapping")
        return {str(key): _build(typing.get_args(kind)[1], item, f"{where}.{key}") for key, item in value.items()}
    if kind is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ConfigError(f"{label}: must be a number")
        return float(value)
    if kind is int:
        if type(value) is not int:
            raise ConfigError(f"{label}: must be a whole number")
        return value
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label}: must be non-empty text (quote numbers and true/false)")
    return _expand(value, label)


def _expand(text: str, where: str) -> str:
    def replace(match: re.Match) -> str:
        found = os.environ.get(match[1])
        if not found:
            raise ConfigError(f"{where}: the environment variable {match[1]} is not set")
        return found

    return _VARIABLE.sub(replace, text)
