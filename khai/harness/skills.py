# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: procedures an agent loads when it needs them, shipped in ``khai/skills/``.

A skill is a folder ``khai/skills/<name>/`` whose ``SKILL.md`` starts with YAML front matter
(``name``, the folder's name, and ``description``, which says when to use the skill) followed by
its instructions. Any other files in the folder (references, scripts) are served on request. A site
adds a skill of its own as one more folder there.

A skill can also be in the folder of a master skill, as the steps of a gear are. Its name is then that of both
folders: ``khai/skills/data-gear/mine/`` is the skill ``data-gear/mine``, and its front matter says ``mine``.
A nested skill has its own files. An operation marked with ``metadata.khai-guide`` or a
``command.yml`` belongs to its parent. A role must load that parent before reading its guides.
Site extensions are read-only text snapshots and are never imported or registered as plan steps.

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
from khai.harness.tools._file_inspect import walk_text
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
COMMAND_FILE = "command.yml"
_FOR_WORKFLOWS = ("images", "models", "asks", "steps")  # what an agent hears of a front matter
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

SITE_SKILLS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "extra": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "uniqueItems": True,
        },
    },
}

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


class SkillLoader(yaml.SafeLoader):
    """Read skill metadata, workflows and cards with unique string keys and no aliases."""

    def compose_node(self, parent, index):
        if getattr(self.peek_event(), "tag", None) is not None:
            raise ValueError("Explicit YAML tags are unsupported")
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases are unsupported")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        pairs = self.construct_pairs(node, deep=deep)
        if any(type(key) is not str for key, _ in pairs) or len(dict(pairs)) != len(pairs):
            raise ValueError("Expected distinct string keys")
        return dict(pairs)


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
    extra_names: tuple[str, ...] = ()
    bundled: bool = False

    def masters(self) -> tuple[str, ...]:
        """The skills that put the steps of others together."""
        return tuple(
            name for name, skill in self.skills.items() if name not in self.extra_names and skill.is_master
        )

    def only(self, names: Sequence[str], purpose: str) -> "Skills":
        """A bundle with these skills alone, for agents that must not load the others. ``purpose``: one word
        that tells its ``skill_load`` from that of other bundles."""
        kept = {name: skill for name, skill in self.skills.items() if name in names}
        ref = ToolRef(name=SKILL_LOAD, version=f"{SKILL_LOAD_REF.version}-{purpose}")
        return replace(self, skills=MappingProxyType(kept), ref=ref)

    def of_gears(self) -> tuple[str, ...]:
        """The skills that a workflow file is made with: those with step cards, and the master skills."""
        found = self.skills.items()
        return tuple(
            name for name, skill in found
            if name not in self.extra_names and (CARDS_FILE in skill.files or skill.is_master)
        )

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
            allowed_skills=tuple(names),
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
        allowed = [one for one in context.allowed_skills if one in self.skills]
        unknown = " or ".join(repr(one) for one in asked if one not in allowed)
        if unknown:
            return _refused(f"No skill is named {unknown}. The skills are: {', '.join(allowed) or 'none'}")
        if names is not None:
            result = _together([self._whole(self.skills[one]) for one in asked])
            if not isinstance(result, ToolFailure):
                context.loaded_skills.update(asked)
            return result
        skill = self.skills[name]
        if file is None:
            context.loaded_skills.add(skill.name)
            return self._whole(skill)
        if skill.name not in context.loaded_skills and any(p.endswith(f"/{SKILL_FILE}") for p in skill.files):
            return _refused(f"Load the {skill.name!r} workflow without a file before reading its files.")
        if file not in skill.files:
            listed = ", ".join(sorted(skill.files)) or "none"
            return _refused(f"The skill {skill.name!r} has no file {file!r}. Its files are: {listed}")
        return {"skill": skill.name, "file": file, "content": skill.files[file]}

    def _whole(self, skill: Skill) -> dict[str, Any]:
        """A skill as an agent reads it: its instructions, what its front matter says for a workflow, what the
        user is asked, its step cards when it has any, and the names of its other files."""
        files = dict(skill.files)
        cards = None if skill.name in self.extra_names else files.pop(CARDS_FILE, None)
        questions = self.questions.get(skill.name)
        return {
            "skill": skill.name,
            "instructions": skill.instructions,
            **{name: value for name, value in skill.says.items() if name in _FOR_WORKFLOWS},
            **({} if questions is None else {"questions": questions}),
            **({} if cards is None else {CARDS_FILE: cards}),
            "files": sorted(files),
        }


def load_skills(
    root: Path = SKILLS_ROOT, *, names: Sequence[str] | None = None, extra: Sequence[Path] = ()
) -> Skills:
    """Load trusted skills and bounded read-only site extensions. A site cannot shadow a built-in."""
    if not root.is_dir():
        raise ValidationError("invalid_skill", "The skills folder does not exist", {"path": str(root)})
    digest = hashlib.sha256()
    builtins = skill_folders(root)
    skills = {
        name: _load_skill(folder, digest)
        for name, folder in builtins.items() if names is None or name in names
    }
    if names is not None and (missing := sorted(set(names) - skills.keys())):
        raise ValidationError("invalid_skill", "Requested skills do not exist", {"skills": missing})
    partners: list[str] = []
    for directory in extra:
        for name, files in sorted(_site_files(directory).items()):
            if name in builtins or name in skills:
                raise _invalid(directory / name, "duplicate skill name")
            skills[name] = _load_skill(directory / name, digest, files)
            partners.append(name)
    return Skills(
        skills=MappingProxyType(skills), digest=digest.hexdigest(), extra_names=tuple(partners),
        bundled=root.resolve() == SKILLS_ROOT,
    )


def _site_files(directory: Path) -> dict[str, dict[str, bytes]]:
    """Snapshot site text with a bounded, descriptor-relative walk. Never follow a link."""
    if (
        not isinstance(directory, Path) or directory.anchor != "/" or directory == Path("/")
        or ".." in directory.parts or not str(directory).isprintable()
    ):
        raise ValidationError("invalid_skill", "Expected an absolute site skills directory")

    excluded: dict[str, int] = {}
    folders: set[str] = set()
    files: dict[str, dict[str, bytes]] = {}

    def check_path(relative: str) -> None:
        if _ignored(Path(relative).name):
            raise ValueError("ignored")
        if not relative.isprintable() or "\\" in relative:
            excluded["bad_path"] = 1
            raise ValueError("invalid filename")

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = os.open("/", flags)
        try:
            for name in directory.parts[1:]:
                child = os.open(name, flags, dir_fd=parent)
                os.close(parent)
                parent = child
            for relative, text, _ in walk_text(parent, ".", check_path, excluded, directories=folders):
                skill, separator, filename = relative.partition("/")
                if separator:
                    files.setdefault(skill, {})[filename] = text.encode("utf-8")
                elif skill == SKILL_FILE:
                    raise _invalid(directory, "configure the parent folder of this skill")
        finally:
            os.close(parent)
    except ValidationError:
        raise
    except (OSError, ValueError):
        raise _invalid(directory, "site folder is missing, unsafe or exceeds inspection limits") from None
    if excluded.keys() - {"policy"}:
        raise _invalid(directory, "site skills must be regular UTF-8 files without links")
    for name in folders:
        if "/" not in name:
            files.setdefault(name, {})
    if not files:
        raise _invalid(directory, "site folder contains no skills")
    return files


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
    """A command or explicit guide belongs to the parent. Native steps keep their own grants."""
    if (folder / CARDS_FILE).is_file() or (folder / READY_FILE).is_file():
        return False
    if (folder / COMMAND_FILE).is_file():
        return True
    meta = front_matter(folder)
    metadata = meta.get("metadata")
    return (
        isinstance(metadata, Mapping) and metadata.get("khai-guide") is True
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


def _load_skill(folder: Path, digest: Any, snapshot: Mapping[str, bytes] | None = None) -> Skill:
    """Use a site snapshot as data only. Never reopen file names from its metadata."""
    whole_name = folder.name if snapshot is not None else skill_place(folder)[1]
    documents = snapshot if snapshot is not None else skill_files(folder)
    if SKILL_FILE not in documents:
        raise _invalid(folder, f"it has no {SKILL_FILE}")
    guide = documents[SKILL_FILE]
    source = guide.read_bytes() if isinstance(guide, Path) else guide
    text, wrong = _readable(source)
    if text is None:
        raise _invalid(folder, f"{SKILL_FILE} is {wrong}")
    meta, instructions = _validated_entry(folder, text)
    metadata = meta.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise _invalid(folder, "metadata must be a mapping")
    selected = None
    if "khai-files" in metadata:
        names = metadata["khai-files"]
        if not isinstance(names, str):
            raise _invalid(folder, "metadata.khai-files must be a space-separated list of file names")
        selected = set(names.split())

    files: dict[str, str] = {}
    for relative, document in sorted(documents.items()):
        path = folder / relative
        data = source if relative == SKILL_FILE else (
            document.read_bytes() if isinstance(document, Path) else document
        )
        text, wrong = _readable(data)
        if text is None and (snapshot is not None or selected is not None or path.suffix in FOR_AGENTS):
            raise _invalid(folder, f"{relative} is {wrong}")
        if path.name == SKILL_FILE and relative != SKILL_FILE:
            _validated_entry(path.parent, text)
        if selected is not None and relative != SKILL_FILE and relative not in selected:
            continue
        digest.update(f"{whole_name}/{relative}\0".encode())
        digest.update(hashlib.sha256(data).digest())
        if text is not None and relative != SKILL_FILE:
            files[relative] = text
    if selected is not None and (missing := selected - files.keys()):
        raise _invalid(folder, f"unavailable files in metadata.khai-files: {sorted(missing)}")
    return Skill(
        name=whole_name,
        description=" ".join(meta["description"].split()),
        instructions=instructions.strip("\n") + "\n",
        files=MappingProxyType(files),
        says={} if snapshot is not None else {
            key: value for key, value in meta.items() if key not in ("name", "description")
        },
    )


def _validated_entry(folder: Path, text: str) -> tuple[Mapping[str, Any], str]:
    """Validate both the top-level workflow and every operation against its own folder."""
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
                meta = yaml.load("".join(lines[1:index]), Loader=SkillLoader)
            except (yaml.YAMLError, RecursionError, ValueError):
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
