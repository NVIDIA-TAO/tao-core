# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: procedures an agent loads when it needs them, shipped in ``khai/skills/``.

A skill is a folder ``khai/skills/<name>/`` whose ``SKILL.md`` starts with YAML front matter
(``name``, the folder's name, and ``description``, which says when to use the skill) followed by
its instructions. Any other files in the folder (references, scripts) are served on request.

An agent never gets a skill's instructions up front. ``Skills.add_to`` appends the index of the
agent's own skills (each one's name and description) to its instructions and gives it the
``skill_load`` tool, which returns a skill's instructions and the names of its other files, or one
of those files.
``load_skills`` reads the selected bundle once at start-up and refuses it if any skill is invalid; nothing
outside ``khai/skills/`` is loaded. The bundle's digest is the ``skill_load`` binding's
implementation version, so a changed skill changes the fingerprint of every agent that loads it.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import ValidationError
from khai.harness.agents.definitions import AgentDefinition, ToolRef
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"
SKILL_FILE = "SKILL.md"
SKILL_LOAD = "skill_load"
SKILL_LOAD_REF = ToolRef(name=SKILL_LOAD, version="1")
MAX_FILE_BYTES = 32 * 1024  # once JSON-encoded, a served file stays under the 64 KiB tool output limit
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

SKILLS_RULES = """\
## Skills

A skill holds the procedure for a situation that comes up only sometimes; its instructions are not
in this prompt. When a situation below applies, call `skill_load` with the skill's `name` first and
follow what it returns. A loaded skill stays in your context; when your earlier work is summarized
to save context, the skills you still need come back right after the summary.

"""

SKILL_LOAD_DEFINITION = ToolDefinition(
    name=SKILL_LOAD,
    version=SKILL_LOAD_REF.version,
    description=(
        "Load a skill from the Skills list in your instructions: its instructions and the names of "
        "its other files, or, with `file`, one of those files."
    ),
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["name"],
        "properties": {
            "name": {"type": "string", "description": "The skill's name, as the Skills list gives it"},
            "file": {
                "type": "string",
                "description": "One of the skill's other files, as its `files` list names it; "
                "leave out to load the skill's instructions",
            },
        },
    },
)


@dataclass(frozen=True)
class Skill:
    """One skill: its index entry, its instructions (``SKILL.md`` without the front matter) and its
    other files' text by path relative to the skill's folder."""

    name: str
    description: str
    instructions: str
    files: Mapping[str, str]


@dataclass(frozen=True)
class Skills:
    """The skill bundle, by name, and the digest of all its files."""

    skills: Mapping[str, Skill]
    digest: str

    def index(self, names: Sequence[str]) -> str:
        """The Skills section of an agent's instructions: how to load a skill, then the name and
        description of each of ``names``. No skill's instructions."""
        entries = "\n".join(f"- `{name}`: {self.skills[name].description}" for name in names)
        return SKILLS_RULES + entries

    def add_to(self, definition: AgentDefinition, names: Sequence[str]) -> AgentDefinition:
        """``definition`` with the index of its skills ``names`` at the end of its instructions and
        ``skill_load``. Raises ``invalid_skill`` when the bundle lacks one of them."""
        missing = [name for name in names if name not in self.skills]
        if missing:
            raise ValidationError(
                "invalid_skill", f"{definition.ref.name} names skills that do not exist", {"skills": missing}
            )
        return replace(
            definition,
            instructions=f"{definition.instructions}\n\n{self.index(names)}",
            allowed_tools=(*definition.allowed_tools, SKILL_LOAD_REF),
            allowed_skills=tuple(names),
        )

    def binding(self) -> BoundTool:
        """One read-only loader for all roles. Each turn may read only its advertised skills."""
        return BoundTool(
            definition=SKILL_LOAD_DEFINITION,
            handler=self._load,
            effect=ToolEffect.READ_ONLY,
            implementation_version=self.digest,
        )

    async def _load(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        skill = self.skills.get(arguments["name"])
        if skill is None or skill.name not in context.allowed_skills:
            names = ", ".join(context.allowed_skills) or "none"
            return _refused(f"No skill is named {arguments['name']!r}. The skills are: {names}")
        file = arguments.get("file")
        if file is None:
            return {"skill": skill.name, "instructions": skill.instructions, "files": sorted(skill.files)}
        if file not in skill.files:
            listed = ", ".join(sorted(skill.files)) or "none"
            return _refused(f"The skill {skill.name!r} has no file {file!r}. Its files are: {listed}")
        return {"skill": skill.name, "file": file, "content": skill.files[file]}


def load_skills(root: Path = SKILLS_ROOT, *, names: Sequence[str] | None = None) -> Skills:
    """Read selected skill folders under ``root`` (by default, all) in name order.

    Only selected files affect the bundle digest. Raises ``invalid_skill`` for a folder
    that is not a valid skill (a missing ``SKILL.md``, bad front matter, a ``name`` that differs
    from the folder's, an empty description or instructions, a file over ``MAX_FILE_BYTES`` or not
    UTF-8), so an invalid bundle stops start-up."""
    if not root.is_dir():
        raise ValidationError("invalid_skill", "The skills folder does not exist", {"path": str(root)})
    digest = hashlib.sha256()
    skills: dict[str, Skill] = {}
    for folder in sorted(root.iterdir()):
        if names is not None and folder.name not in names:
            continue
        if _ignored(folder.name) or not folder.is_dir():
            continue
        skill = _load_skill(folder, digest)
        skills[skill.name] = skill
    if names is not None and (missing := sorted(set(names) - skills.keys())):
        raise ValidationError("invalid_skill", "Requested skills do not exist", {"skills": missing})
    return Skills(skills=MappingProxyType(skills), digest=digest.hexdigest())


def _load_skill(folder: Path, digest: Any) -> Skill:
    files: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if not path.is_file() or any(_ignored(part) for part in relative.parts):
            continue
        data = path.read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise _invalid(folder, f"{relative.as_posix()} is larger than {MAX_FILE_BYTES} bytes")
        try:
            files[relative.as_posix()] = data.decode("utf-8")
        except UnicodeDecodeError:
            raise _invalid(folder, f"{relative.as_posix()} is not UTF-8 text") from None
        digest.update(f"{folder.name}/{relative.as_posix()}\0".encode())
        digest.update(hashlib.sha256(data).digest())
    text = files.pop(SKILL_FILE, None)
    if text is None:
        raise _invalid(folder, f"it has no {SKILL_FILE}")
    meta, instructions = _front_matter(folder, text)
    name, description = meta.get("name"), meta.get("description")
    if name != folder.name or len(name) > MAX_NAME_CHARS or not _NAME.fullmatch(name):
        raise _invalid(folder, "its name must be the folder's name: lowercase letters, digits and hyphens")
    if not isinstance(description, str) or not 0 < len(description.strip()) <= MAX_DESCRIPTION_CHARS:
        raise _invalid(folder, f"its description must be text of 1 to {MAX_DESCRIPTION_CHARS} characters")
    if not instructions.strip():
        raise _invalid(folder, "its instructions are empty")
    return Skill(
        name=name,
        description=" ".join(description.split()),
        instructions=instructions.strip("\n") + "\n",
        files=MappingProxyType(files),
    )


def _front_matter(folder: Path, text: str) -> tuple[Mapping[str, Any], str]:
    """The YAML between the first two ``---`` lines, and the text after them."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise _invalid(folder, f"{SKILL_FILE} must start with a --- front matter line")
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            try:
                meta = yaml.safe_load("".join(lines[1:index]))
            except yaml.YAMLError:
                raise _invalid(folder, "its front matter is not valid YAML") from None
            if not isinstance(meta, dict):
                raise _invalid(folder, "its front matter must be a mapping")
            return meta, "".join(lines[index + 1 :])
    raise _invalid(folder, "its front matter has no closing --- line")


def _ignored(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__"


def _invalid(folder: Path, reason: str) -> ValidationError:
    message = f"The skill {folder.name!r} is invalid: {reason}"
    return ValidationError("invalid_skill", message, {"path": str(folder)})


def _refused(message: str) -> ToolFailure:
    return ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message=message)
