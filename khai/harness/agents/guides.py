# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent guides: packaged playbooks an agent reads for a rare situation.

An agent role names its guides folder (``KhaiCvRole.guides``): the Markdown files of
``instructions/playbooks/<folder>/`` ship as package data, each with YAML front matter —
``topic`` (which must equal the file stem), ``description`` (one line: when to read it) and
``error_codes`` (the refused calls' error codes it answers). ``AgentGuides.load`` parses them
once and caches the set: a duplicate topic, a code two guides claim or a malformed front
matter fails the load. The role's instructions table names the topics so the agent knows what
exists; a refused call whose code a guide claims carries its text once per invocation
(``KhaiCvActionHandler``); the agent may also read one directly with the ``guide`` tool.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import yaml

from khai.core.errors import ValidationError

_LOGGER = logging.getLogger(__name__)
PLAYBOOKS = "playbooks"
_LOADED: dict[tuple[str, str], "AgentGuides"] = {}


@dataclass(frozen=True)
class AgentGuide:
    """One guide: its ``topic``, when to read it (``description``), the refusal codes it answers
    and its ``text`` (the body, without the front matter)."""

    topic: str
    description: str
    error_codes: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class AgentGuides:
    """The loaded guides of one agent folder, by topic."""

    guides: tuple[AgentGuide, ...] = ()

    @classmethod
    def load(cls, package: str, folder: str) -> "AgentGuides":
        """The guides of ``instructions/playbooks/<folder>/`` under ``package``, loaded once."""
        key = (package, folder)
        guides = _LOADED.get(key)
        if guides is None:
            root = files(package) / PLAYBOOKS / folder
            try:
                entries = sorted(
                    entry for entry in root.iterdir() if entry.name.endswith(".md")
                )
            except (FileNotFoundError, NotADirectoryError):
                raise ValidationError(
                    "missing_guides", f"No guides folder {folder!r} under {package!r}"
                ) from None
            guides = cls(tuple(_parse(entry.name, entry.read_text(encoding="utf-8")) for entry in entries))
            _check(guides, key)
            _LOADED[key] = guides
        return guides

    @property
    def topics(self) -> tuple[str, ...]:
        return tuple(guide.topic for guide in self.guides)

    def get(self, topic: Any) -> AgentGuide | None:
        return next((guide for guide in self.guides if guide.topic == topic), None)

    def for_code(self, code: Any) -> AgentGuide | None:
        return next(
            (guide for guide in self.guides if code in guide.error_codes), None
        )

    def table(self) -> str:
        """The topics table an agent's instructions append (``## Guide topics``)."""
        rows = "\n".join(
            f"| `{guide.topic}` | {guide.description} |" for guide in self.guides
        )
        return f"## Guide topics\n\n| Guide | When |\n| --- | --- |\n{rows}\n"


def _parse(name: str, raw: str) -> AgentGuide:
    """One playbook file: ``---`` front matter, then the text. ``topic`` is the file stem."""
    parts = raw.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        raise ValidationError("invalid_guide", f"Guide {name} has no front matter")
    try:
        front = yaml.safe_load(parts[1])
    except yaml.YAMLError as error:
        raise ValidationError("invalid_guide", f"Guide {name}'s front matter is not YAML") from error
    if not isinstance(front, Mapping):
        raise ValidationError("invalid_guide", f"Guide {name}'s front matter is not a mapping")
    stem = name[: -len(".md")]
    topic, description, codes = (
        front.get("topic"),
        front.get("description"),
        front.get("error_codes") or [],
    )
    if topic != stem:
        raise ValidationError(
            "invalid_guide", f"Guide {name}'s topic {topic!r} must be its file stem {stem!r}"
        )
    if not isinstance(description, str) or not description.strip():
        raise ValidationError("invalid_guide", f"Guide {name} has no description")
    if not isinstance(codes, list) or not all(isinstance(code, str) for code in codes):
        raise ValidationError("invalid_guide", f"Guide {name}'s error_codes must be a list of codes")
    return AgentGuide(stem, description.strip(), tuple(codes), parts[2].strip())


def _check(guides: AgentGuides, key: tuple[str, str]) -> None:
    """A topic or a refusal code claimed twice fails the load."""
    topics = [guide.topic for guide in guides.guides]
    if len(topics) != len(set(topics)):
        raise ValidationError("duplicate_guide_topic", f"A guide topic repeats under {key}")
    seen_codes: dict[str, str] = {}
    for guide in guides.guides:
        for code in guide.error_codes:
            owner = seen_codes.setdefault(code, guide.topic)
            if owner != guide.topic:
                raise ValidationError(
                    "duplicate_guide_code",
                    f"Guides {owner!r} and {guide.topic!r} both claim {code!r} under {key}",
                )


def clear() -> None:
    """Drop the loaded guides (tests)."""
    _LOADED.clear()
