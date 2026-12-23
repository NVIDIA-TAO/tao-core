# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer bundle (``khai.scorer-bundle.v1``, kind ``khai/scorer-bundle@1``): the task scorers one
image's scoring package carries, shipped as canonical-JSON Python sources so another image — or the
host — runs the byte-identical scoring the declaring image ran. The model stack's plug-in declares
its scoring package (``StackPlugin.scoring_package``); ``khai.op.scorer_bundle`` builds the document
from it, describes it and imports it in memory (never written into a Job's container).

``files`` is canonical relative ``.py`` paths -> sources with the package's self-imports rewritten
relative, so the bundle stands alone under the in-memory package ``khai_bundle_<sha256[:16]>``.
``entries`` maps each task id to its scorer class ``<module>:<qualname>`` (the module relative to
the bundle root). ``requires`` is what a loader's runtime must satisfy: the building image's Python
``major.minor``, a numpy version spec (``>=A.B,<C``) and the ``khai.op.api`` major it imports.
"""

import ast
import re
import sys
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from khai.core.cv.document import Document
from khai.core.cv.schema.code import MAX_BUNDLE_BYTES, MAX_BUNDLE_FILES, module_path
from khai.core.cv.schema.common import Text
from khai.core.cv.validation import digest

SCORER_BUNDLE_SCHEMA = "khai.scorer-bundle.v1"

# The only modules a scorer bundle's sources may import, beyond the standard library and their own
# bundle: numpy and jsonschema for the scoring math, ``khai.op.api`` for the Scorer contract.
API_MODULE = "khai.op.api"
ALLOWED_MODULES = frozenset({"numpy", "jsonschema"})

_ENTRY = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
_SPEC = re.compile(r"(>=|<=|==|!=|>|<)\s*([0-9A-Za-z.*]+)")
_STDLIB = set(sys.stdlib_module_names) | set(sys.builtin_module_names)


def refused_imports(files: Mapping[str, str]) -> list[str]:
    """The imports ``files`` (path -> source) make outside the allowlist: a top-level absolute import
    that is not the standard library, ``numpy``, ``jsonschema`` or ``khai.op.api``. Relative imports
    are the bundle's own. One offending module per line, sorted."""
    bad = set()
    for path, source in files.items():
        tree = ast.parse(source, filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                bad.update(name.split(".")[0] for name in
                           (alias.name for alias in node.names)
                           if name.split(".")[0] not in _STDLIB | ALLOWED_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                module = node.module or ""
                if module != API_MODULE and module.split(".")[0] not in _STDLIB | ALLOWED_MODULES:
                    bad.add(module.split(".")[0] or module)
    return sorted(bad)


class ScorerBundle(Document):
    """A scorer bundle: the rewritten sources of one scoring package (``files``), which task id each
    scorer serves (``entries``: task id -> ``<module>:<qualname>``, the module one of its files) and
    the runtime it needs (``requires``: ``python`` ``major.minor``, ``numpy`` version spec;
    ``api``: the ``khai.op.api`` major)."""

    schema_: Literal["khai.scorer-bundle.v1"] = Field(SCORER_BUNDLE_SCHEMA, alias="schema")
    files: dict[str, str]
    entries: dict[Text, Text]
    requires: dict[Text, Text]
    api: int = Field(ge=1)

    @field_validator("files")
    @classmethod
    def _sources(cls, files: dict[str, str]) -> dict[str, str]:
        """At most ``MAX_BUNDLE_FILES`` canonical relative ``.py`` paths, ``MAX_BUNDLE_BYTES`` of
        source, each file valid Python importing only the allowlist."""
        if not files or len(files) > MAX_BUNDLE_FILES:
            raise ValueError(f"a bundle holds 1 to {MAX_BUNDLE_FILES} files")
        if sum(len(source.encode()) for source in files.values()) > MAX_BUNDLE_BYTES:
            raise ValueError(f"a bundle's sources are at most {MAX_BUNDLE_BYTES} bytes")
        for path, source in files.items():
            relative = PurePosixPath(path)
            if (relative.is_absolute() or ".." in relative.parts or str(relative) != path
                    or relative.suffix != ".py"):
                raise ValueError(f"{path!r} is not a canonical relative .py path")
            try:
                ast.parse(source, filename=path)
            except SyntaxError as error:
                raise ValueError(f"{path} is not valid Python: {error.msg} (line {error.lineno})") from None
        refused = refused_imports(files)
        if refused:
            raise ValueError(
                f"scorer bundle imports {refused[0]}, which is not stdlib, numpy, jsonschema or {API_MODULE}")
        return files

    @model_validator(mode="after")
    def _entries_in_files(self):
        """Every entry is ``<module>:<qualname>`` naming a module the bundle carries; ``requires``
        names ``python`` and ``numpy``."""
        for task, entry in self.entries.items():
            if not _ENTRY.match(entry):
                raise ValueError(f"entries.{task}: {entry!r} is not <module>:<qualname>")
            module = entry.partition(":")[0]
            init = f"{module.replace('.', '/')}/__init__.py"
            if module_path(module) not in self.files and init not in self.files:
                raise ValueError(f"entries.{task}: the module {module} is none of the bundle's files")
        if not self.entries:
            raise ValueError("a scorer bundle serves at least one task")
        missing = {"python", "numpy"} - set(self.requires)
        if missing:
            raise ValueError(f"requires misses {sorted(missing)}")
        return self


def scorer_bundle_digest(bundle: ScorerBundle) -> str:
    """The bundle's content digest: sha256 of its canonical JSON (``validation.digest``)."""
    return digest(bundle.model_dump(mode="json", by_alias=True))


def _parts(version: str) -> tuple[int, ...]:
    """``version`` as a comparable tuple of ints (non-numeric tails drop)."""
    parts = []
    for piece in str(version).split("."):
        digits = re.match(r"[0-9]+", piece)
        parts.append(int(digits[0]) if digits else 0)
    return tuple(parts)


def _pad(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    length = max(len(left), len(right))
    return left + (0,) * (length - len(left)), right + (0,) * (length - len(right))


def satisfies(version: str, spec: str) -> bool:
    """Whether ``version`` satisfies ``spec``: comma-separated ``>=``/``<=``/``==``/``!=``/``>``/``<``
    version comparisons (``>=1.26,<3``). ``ValueError`` for a spec it cannot read."""
    for clause in (spec or "").split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = _SPEC.fullmatch(clause)
        if match is None:
            raise ValueError(f"Cannot read version spec {spec!r} (clause {clause!r})")
        op, want = match.groups()
        given, want_parts = _pad(_parts(version), _parts(want))
        holds = {">=": given >= want_parts, "<=": given <= want_parts, ">": given > want_parts,
                 "<": given < want_parts, "==": given == want_parts, "!=": given != want_parts}[op]
        if not holds:
            return False
    return True


def compatible(requires: Mapping[str, Any], runtime: Mapping[str, Any]) -> bool:
    """Whether an image's ``scorer_runtime`` (``{python: "X.Y.Z", numpy: "<version>", api: <major>}``)
    can run a bundle needing ``requires`` (``{python: "X.Y", numpy: ">=A,<B", api: <major>}``): same
    Python ``major.minor``, numpy inside the spec, same api major."""
    python = str(requires.get("python") or "")
    have = str(runtime.get("python") or "")
    if have.split(".")[:2] != python.split(".")[:2]:
        return False
    try:
        if not satisfies(str(runtime.get("numpy") or "0"), requires.get("numpy") or ""):
            return False
    except ValueError:
        return False
    wanted_api = requires.get("api")
    if wanted_api is not None and str(wanted_api) != str(runtime.get("api")):
        return False
    return True


__all__ = [
    "ALLOWED_MODULES",
    "API_MODULE",
    "SCORER_BUNDLE_SCHEMA",
    "ScorerBundle",
    "compatible",
    "refused_imports",
    "satisfies",
    "scorer_bundle_digest",
]
