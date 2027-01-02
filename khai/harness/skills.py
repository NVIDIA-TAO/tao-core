# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: procedures an agent loads when it needs them, shipped in ``khai/skills/``.

A skill is a folder ``khai/skills/<name>/`` whose ``SKILL.md`` starts with YAML front matter
(``name``, the folder's name, and ``description``, which says when to use the skill) followed by
its instructions. Any other files in the folder (references, scripts) are served on request. A site
adds a skill of its own as one more folder there.

A skill can also be in the folder of a master skill, as the steps of a gear are. Its name is then that of both
folders: ``khai/skills/data-gear/mine/`` is the skill ``data-gear/mine``, and its front matter says ``mine``.
Its files are its own. A nested guide with ``metadata.khai-guide: true`` stays a file of its parent,
unless it defines a workflow or step. There are no skills further inside.

A master skill puts the steps of other skills together: it has a ``workflow.yaml``, or it says more in its
front matter (``khai.core.workflow.masters``). ``skill_load`` gives that with its instructions. Every agent
that plans can load the master skills; ``Skills.only`` gives it a bundle without the others.

An agent never gets a skill's instructions up front. ``Skills.add_to`` appends the index of the
agent's own skills (each one's name and description) to its instructions and gives it the
``skill_load`` tool, which returns the instructions of one or several skills, with their step cards
(``skill.yaml``) when they have any and the names of their other files, or one of those files.
``load_skills`` reads the bundle once at start-up and refuses it if any skill is invalid. The
bundle's digest is the ``skill_load`` binding's implementation version, so a changed skill changes
the fingerprint of every agent that loads it.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import ValidationError
from khai.core.workflow.masters import is_master
from khai.core.workflow.names import CARDS_FILE, READY_FILE
from khai.harness.agents.definitions import AgentDefinition, ToolRef
from khai.harness.tools.registry import DEFAULT_MAX_OUTPUT_BYTES, BoundTool, ToolContext, ToolEffect

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"
SKILL_FILE = "SKILL.md"
FOR_AGENTS = (".md", ".yaml", ".yml")  # the files that an agent has to be able to read
SKILL_LOAD = "skill_load"
SKILL_LOAD_REF = ToolRef(name=SKILL_LOAD, version="3")
MAX_FILE_BYTES = 32 * 1024  # once JSON-encoded, a served file stays under the 64 KiB tool output limit
MAX_ANSWER_BYTES = DEFAULT_MAX_OUTPUT_BYTES - 1024  # what one call gives, without what is around it
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
_FOR_WORKFLOWS = ("images", "models", "asks", "steps")  # what an agent hears of a front matter
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

SKILLS_RULES = """\
## Skills

A skill holds the procedure for a situation that comes up only sometimes; its instructions are not
in this prompt. When a situation below applies, call `skill_load` with the skill's `name` first and
follow what it returns; when you need several skills, load them in one call with `names`. A loaded
skill stays in your context; when your earlier work is summarized to save context, the skills you
still need come back right after the summary.

"""

SKILL_LOAD_DEFINITION = ToolDefinition(
    name=SKILL_LOAD,
    version=SKILL_LOAD_REF.version,
    description=(
        "Load a skill from the Skills list in your instructions: its instructions, its step cards "
        "(`skill.yaml`) when it has steps, its `images` and `models` and what the user is asked "
        "(`questions`) when it puts steps together, and the names of its other files; or, with `file`, "
        "one of those files. Several skills in one call: `names` instead of `name`."
    ),
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "description": "The skill's name, as the Skills list gives it"},
            "file": {
                "type": "string",
                "description": "With `name`: one of the skill's other files, as its `files` list names it; "
                "leave out to load the skill's instructions",
            },
            "names": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
                "description": "Several skills to load at once, instead of `name`",
            },
        },
    },
)


@dataclass(frozen=True)
class Skill:
    """One skill: its index entry, its instructions (``SKILL.md`` without the front matter) and its
    other files' text by path relative to the skill's folder. ``says``: the rest of its front matter."""

    name: str
    description: str
    instructions: str
    files: Mapping[str, str]
    says: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_master(self) -> bool:
        """Whether it puts the steps of other skills together."""
        return is_master(self.says, READY_FILE in self.files)


@dataclass(frozen=True)
class Skills:
    """The skill bundle, by name, and the digest of all its files. ``questions``: what the user is asked for a
    master skill, by its name, as KHAI has found out (``khai.harness.cv.pipelines.questions``). ``ref``: the
    ``skill_load`` that loads from this bundle."""

    skills: Mapping[str, Skill]
    digest: str
    questions: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    ref: ToolRef = SKILL_LOAD_REF

    def masters(self) -> tuple[str, ...]:
        """The skills that put the steps of others together."""
        return tuple(name for name, skill in self.skills.items() if skill.is_master)

    def only(self, names: Sequence[str], purpose: str) -> "Skills":
        """A bundle with these skills alone, for agents that must not load the others. ``purpose``: one word
        that tells its ``skill_load`` from that of other bundles."""
        kept = {name: skill for name, skill in self.skills.items() if name in names}
        ref = ToolRef(name=SKILL_LOAD, version=f"{SKILL_LOAD_REF.version}-{purpose}")
        return replace(self, skills=MappingProxyType(kept), ref=ref)

    def of_gears(self) -> tuple[str, ...]:
        """The skills that a workflow file is made with: those with step cards, and the master skills."""
        found = self.skills.items()
        return tuple(name for name, skill in found if CARDS_FILE in skill.files or skill.is_master)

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
            allowed_tools=(*definition.allowed_tools, self.ref),
        )

    def binding(self) -> BoundTool:
        """The read-only ``skill_load`` tool over this bundle."""
        return BoundTool(
            definition=replace(SKILL_LOAD_DEFINITION, version=self.ref.version),
            handler=self._load,
            effect=ToolEffect.READ_ONLY,
            implementation_version=self.digest,
        )

    async def _load(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        name, names, file = (arguments.get(key) for key in ("name", "names", "file"))
        if (name is None) == (names is None) or (names is not None and file is not None):
            return _refused(
                "Give the `name` of one skill, with `file` for one of its files, or the `names` of several"
            )
        asked = [name] if names is None else list(dict.fromkeys(names))
        unknown = " or ".join(repr(one) for one in asked if one not in self.skills)
        if unknown:
            return _refused(f"No skill is named {unknown}. The skills are: {', '.join(self.skills)}")
        if names is not None:
            return _together([self._whole(self.skills[one]) for one in asked])
        skill = self.skills[name]
        if file is None:
            return self._whole(skill)
        if file not in skill.files:
            listed = ", ".join(sorted(skill.files)) or "none"
            return _refused(f"The skill {skill.name!r} has no file {file!r}. Its files are: {listed}")
        return {"skill": skill.name, "file": file, "content": skill.files[file]}

    def _whole(self, skill: Skill) -> dict[str, Any]:
        """A skill as an agent reads it: its instructions, what its front matter says for a workflow, what the
        user is asked, its step cards when it has any, and the names of its other files."""
        files = dict(skill.files)
        cards = files.pop(CARDS_FILE, None)
        questions = self.questions.get(skill.name)
        return {
            "skill": skill.name,
            "instructions": skill.instructions,
            **{name: value for name, value in skill.says.items() if name in _FOR_WORKFLOWS},
            **({} if questions is None else {"questions": questions}),
            **({} if cards is None else {CARDS_FILE: cards}),
            "files": sorted(files),
        }


def load_skills(root: Path = SKILLS_ROOT) -> Skills:
    """Read every skill folder under ``root``, in name order. Raises ``invalid_skill`` for a folder that
    is not a valid skill (a missing ``SKILL.md``, bad front matter, a ``name`` that differs from the
    folder's, an empty description or instructions, a text file for an agent (``FOR_AGENTS``) over
    ``MAX_FILE_BYTES`` or not UTF-8), so an invalid bundle stops start-up.

    A program of a skill may be larger than that, or no text: then it is only for the step that runs it,
    and no agent sees it."""
    if not root.is_dir():
        raise ValidationError("invalid_skill", "The skills folder does not exist", {"path": str(root)})
    digest = hashlib.sha256()
    skills = {name: _load_skill(folder, digest) for name, folder in skill_folders(root).items()}
    return Skills(skills=MappingProxyType(skills), digest=digest.hexdigest())


def skill_folders(root: Path) -> dict[str, Path]:
    """The folder of every skill under ``root`` by the skill's name: each folder there, and each skill in
    one of them right after it."""
    return {
        name: folder
        for outer in _folders_in(root)
        for name, folder in [
            (outer.name, outer),
            *((f"{outer.name}/{one.name}", one) for one in _inside(outer)),
        ]
    }


def skill_place(folder: Path) -> tuple[Path, str]:
    """Where the skill in ``folder`` belongs: the folder with all skills, and the skill's name there."""
    outer = folder.parent
    if _is_skill(outer) and _is_skill(folder):
        return outer.parent, f"{outer.name}/{folder.name}"
    return outer, folder.name


def skill_files(folder: Path) -> dict[str, Path]:
    """The files of the skill in ``folder`` by their path in it, without those of the skills inside it."""
    inside = [] if _is_skill(folder.parent) else _inside(folder)
    found = {path.relative_to(folder): path for path in sorted(folder.rglob("*")) if path.is_file()}
    return {
        relative.as_posix(): path
        for relative, path in found.items()
        if not any(map(_ignored, relative.parts)) and not any(one in path.parents for one in inside)
    }


def _inside(folder: Path) -> list[Path]:
    """The folders of the skills inside this one; none when nobody may look into it."""
    is_open = os.access(folder, os.R_OK | os.X_OK)
    if not is_open:
        return []
    return [one for one in _folders_in(folder) if _is_skill(one) and not _guide_only(one)]


def _guide_only(folder: Path) -> bool:
    """Keep an explicit guide under its parent's grant. A step always has its own grant."""
    if (folder / CARDS_FILE).is_file() or (folder / READY_FILE).is_file():
        return False
    meta = front_matter(folder)
    metadata = meta.get("metadata")
    return (
        isinstance(metadata, Mapping)
        and metadata.get("khai-guide") is True
        and not is_master(meta, False)
    )


def _folders_in(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_dir() and not _ignored(path.name))


def _is_skill(folder: Path) -> bool:
    """Whether the folder holds a skill, though perhaps a wrong one."""
    return any(os.path.isfile(folder / name) for name in (SKILL_FILE, CARDS_FILE))


def load_skill(folder: Path) -> Skill:
    """The skill in ``folder``. ``invalid_skill`` when it is not a valid one."""
    return _load_skill(folder, hashlib.sha256())


def instructions_of(file: Path) -> str:
    """The instructions in a ``SKILL.md``: what comes after its front matter. ``invalid_skill`` for a file
    without one."""
    return _front_matter(file.parent, file.read_text(encoding="utf-8"))[1].strip()


def front_matter(folder: Path) -> Mapping[str, Any]:
    """The front matter of the ``SKILL.md`` in ``folder``; empty when there is no such file. ``invalid_skill``
    for one that is not right."""
    file = folder / SKILL_FILE
    if not file.is_file():
        return {}
    with file.open("rb") as stream:
        text, wrong = _readable(stream.read(MAX_FILE_BYTES + 1))
    if text is None:
        raise _invalid(folder, f"{SKILL_FILE} is {wrong}")
    return _front_matter(folder, text)[0]


def _load_skill(folder: Path, digest: Any) -> Skill:
    files: dict[str, str] = {}
    _, whole_name = skill_place(folder)
    for relative, path in skill_files(folder).items():
        data = path.read_bytes()
        digest.update(f"{whole_name}/{relative}\0".encode())
        digest.update(hashlib.sha256(data).digest())
        text, wrong = _readable(data)
        if text is not None:
            if path.name == SKILL_FILE and relative != SKILL_FILE:
                _validated_entry(path.parent, text)
            files[relative] = text
        elif path.suffix in FOR_AGENTS:
            raise _invalid(folder, f"{relative} is {wrong}")
    text = files.pop(SKILL_FILE, None)
    if text is None:
        raise _invalid(folder, f"it has no {SKILL_FILE}")
    meta, instructions = _validated_entry(folder, text)
    return Skill(
        name=whole_name,
        description=" ".join(meta["description"].split()),
        instructions=instructions.strip("\n") + "\n",
        files=MappingProxyType(files),
        says={key: value for key, value in meta.items() if key not in ("name", "description")},
    )


def _validated_entry(folder: Path, text: str) -> tuple[Mapping[str, Any], str]:
    """Validate a skill or a guide served as a file of another skill."""
    meta, instructions = _front_matter(folder, text)
    name, description = meta.get("name"), meta.get("description")
    if name != folder.name or len(name) > MAX_NAME_CHARS or not _NAME.fullmatch(name):
        raise _invalid(folder, "its name must be the folder's name: lowercase letters, digits and hyphens")
    if not isinstance(description, str) or not 0 < len(description.strip()) <= MAX_DESCRIPTION_CHARS:
        raise _invalid(folder, f"its description must be text of 1 to {MAX_DESCRIPTION_CHARS} characters")
    if not instructions.strip():
        raise _invalid(folder, "its instructions are empty")
    return meta, instructions


def _readable(data: bytes) -> tuple[str | None, str]:
    """The text of a file that an agent can read, or None and why it cannot."""
    if len(data) > MAX_FILE_BYTES:
        return None, f"larger than {MAX_FILE_BYTES} bytes"
    try:
        return data.decode("utf-8"), ""
    except UnicodeDecodeError:
        return None, "not UTF-8 text"


def _together(skills: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | ToolFailure:
    """Several skills in one answer, unless they are too long for it."""
    if _size(skills) <= MAX_ANSWER_BYTES:
        return {"skills": skills}
    sizes = ", ".join(f"{one['skill']} {_size(one) // 1024 + 1}" for one in skills)
    return _refused(
        f"Together these skills are too long for one answer ({MAX_ANSWER_BYTES // 1024} KiB). Load them with"
        f" more than one call. Their sizes in KiB: {sizes}"
    )


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode())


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
    message = f"The skill {skill_place(folder)[1]!r} is invalid: {reason}"
    return ValidationError("invalid_skill", message, {"path": str(folder)})


def _refused(message: str) -> ToolFailure:
    return ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message=message)
