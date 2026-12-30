# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Python code of skills, loaded into KHAI's own process.

A skill can bring code that KHAI calls: the rule of a ``code`` step, or what KHAI has to know of a gear. The
skill names it by its file and its name in that file, ``scripts/keep_best.py:keep_best``.

Such code runs with all rights of the gateway, so it comes only from the folders of the skills
(``SkillFolders``), which whoever runs KHAI fills. A script that an agent writes is never loaded here: it runs
in a sandbox.

Each state of a skill's files is a package of its own, named after the skill and the fingerprint of its files.
So two skills can both have a ``rules.py``, the files of a skill import each other with a relative import
(``from .sampler import trials``), and a changed skill is loaded anew, while a plan that was compiled with the
old files is refused its step and never gets half of the new ones.
"""

import importlib
import re
import sys
import threading
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import PurePosixPath
from types import ModuleType
from typing import Any

from khai.core.errors import ValidationError
from khai.harness.workflow.skills import SkillFolders

INVALID_CODE = "invalid_skill_code"
_REFERENCE = re.compile(r"(?P<file>(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py):(?P<name>[A-Za-z_]\w*)")
_FINGERPRINT_CHARS = 16  # of a package's name: enough to tell the states of one skill apart


def split_reference(reference: str) -> tuple[str, str]:
    """The file and the name of ``scripts/keep_best.py:keep_best``. ``ValidationError``
    (``invalid_skill_code``) for any other text."""
    match = _REFERENCE.fullmatch(reference) if isinstance(reference, str) else None
    if match is None:
        raise ValidationError(
            INVALID_CODE,
            f"{reference!r} names no code of a skill. Write the file in the skill's folder and the name in"
            " it, such as scripts/keep_best.py:keep_best. Files and folders have names of letters, digits"
            " and _",
        )
    return match["file"], match["name"]


class SkillCode:
    """The code of the skills in ``folders``. What was loaded once stays loaded, as with any import."""

    def __init__(self, folders: SkillFolders) -> None:
        self.folders = folders
        self._lock = threading.RLock()  # one import at a time: two threads may ask for the same skill

    def get(self, skill: str, reference: str, fingerprint: str | None = None) -> Any:
        """What ``reference`` names in the skill, as its files are now. ``fingerprint``: what the files must
        still be, when a plan was compiled with them. ``ValidationError`` (``invalid_skill_code``) says why
        there is nothing: no such file or name, other files, or one that cannot be imported."""
        file, name = split_reference(reference)
        module = self.module(skill, file, fingerprint)
        try:
            return getattr(module, name)
        except AttributeError:
            raise _invalid(skill, f"{file} has no {name}") from None

    def function(self, skill: str, reference: str, fingerprint: str | None = None) -> Callable[..., Any]:
        """The same for something that KHAI calls."""
        found = self.get(skill, reference, fingerprint)
        if not callable(found):
            raise _invalid(skill, f"{reference} is no function")
        return found

    def problem(self, skill: str, reference: str) -> str | None:
        """Why KHAI cannot call ``reference``, in words; None when it can."""
        try:
            self.function(skill, reference)
        except ValidationError as error:
            return error.message
        return None

    def module(self, skill: str, file: str, fingerprint: str | None = None) -> ModuleType:
        """The module of a ``file`` of the skill, for ``get``."""
        folder = self.folders.folders().get(skill)
        if folder is None:
            raise _invalid(skill, "there is no such skill")
        if not (folder / file).is_file():
            raise _invalid(skill, f"it has no file {file}")
        inside = ".".join(PurePosixPath(file).with_suffix("").parts)
        with self._lock:
            now = self.folders.fingerprint(skill)
            if fingerprint not in (None, now):
                raise _invalid(
                    skill,
                    "its files are not the ones that this workflow was compiled with. Compile it again",
                )
            package = self._package(skill, now, str(folder))
            try:
                return importlib.import_module(f"{package}.{inside}")
            except Exception as error:  # the file is the user's: whatever it raises, they have to hear it
                raise _invalid(skill, f"{file} cannot be loaded: {type(error).__name__}: {error}") from error

    @staticmethod
    def _package(skill: str, fingerprint: str, folder: str) -> str:
        """The package that stands for the folder of a skill with these files."""
        digest = fingerprint.rpartition(":")[2][:_FINGERPRINT_CHARS]
        name = f"khai_skill_{re.sub(r'[^a-z0-9]', '_', skill)}_{digest}"
        known = sys.modules.get(name)
        if known is not None and list(known.__path__) == [folder]:
            return name
        for loaded in [one for one in sys.modules if one == name or one.startswith(f"{name}.")]:
            del sys.modules[loaded]  # the same files in another folder, as in a test
        spec = ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [folder]
        sys.modules[name] = module_from_spec(spec)
        importlib.invalidate_caches()
        return name


def _invalid(skill: str, reason: str) -> ValidationError:
    return ValidationError(INVALID_CODE, f"The code of the skill {skill}: {reason}", {"skill": skill})


__all__ = ["INVALID_CODE", "SkillCode", "split_reference"]
