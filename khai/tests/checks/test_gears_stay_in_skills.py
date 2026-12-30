# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gears, their steps and their images are in ``skills/``, and never in the code or the settings of KHAI.

Before, the harness had a list of the images, of the operations in each image and of the steps of each gear.
These tests fail when a part of that comes back. The rules are in ``khai/AGENTS.md``, "Gears, DEFT and
steps: where a change goes". When a test fails, move your change into a skill.

The lists ``..._TODAY`` are what is still left of the old design. They may only get shorter: when you remove
such a place, remove its entry too, and never add one."""

import ast
import json
import re
from collections.abc import Iterator
from pathlib import Path

KHAI = Path(__file__).resolve().parents[2]
CODE = ("core", "harness", "apps", "integrations", "scripts", "onboarding.sh", "Dockerfile")
SETTINGS = (".json", ".yaml", ".yml", ".toml", ".sh", "")  # "": the Dockerfile

# The skills that the harness still names, by file
NAMED_TODAY = {
    "harness/agents/plan_tools.py": {"data-gear/mine"},  # an example in the description of a tool
    "harness/cv/findings.py": {"data-gear"},
    "harness/cv/plan/review.py": {"data-gear/mine", "data-gear/review"},
    "harness/cv/plan/values.py": {"data-gear/train/train", "data-gear/train/train_on_set"},
    "harness/cv/report/record.py": {"data-gear/review"},  # the description of a field
    "harness/cv/registries/workflows.py": {"model-gear"},
}
KHAIS_OWN = "harness/cv/site_skills.py"  # the list of the skills that KHAI brings along
# How often a file asks which gear it is: the Data Gear is the first of every plan, and only it has rounds
COMPARED_TODAY = {
    "harness/cv/plan/gear.py": 4,
    "harness/cv/plan/gear_work.py": 1,
    "harness/cv/plan/offers.py": 3,
    "harness/cv/plan/review.py": 1,
    "harness/cv/report/delivery.py": 1,
    "harness/cv/report/record.py": 5,
}
# The files of a gear outside skills/: the kinds of steps that a request for KHAI's own gears can name
GEAR_FILES_TODAY = {
    "core/cv/workflows/data_gear/deft.yaml",
    "core/cv/workflows/data_gear/deft_mining.yaml",
    "core/cv/workflows/hpo_gear/hpo.yaml",
    "core/cv/workflows/model_gear/compress.yaml",
    "core/cv/workflows/model_gear/quantize.yaml",
    "core/cv/workflows/steps/data_gear.yaml",
    "core/cv/workflows/steps/hpo_gear.yaml",
    "core/cv/workflows/steps/model_gear.yaml",
}

# <registry>/<repository>:<tag> or @<digest>; a digest alone; and an image of Docker Hub, as Docker writes it
_IMAGE = re.compile(
    r"(?<![\w/.:@-])(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?/[a-z0-9._/-]+(?::\w[\w.-]*|@sha256:)"
    r"|@sha256:[0-9a-f]{64}"
    r"|^[a-z][a-z0-9._-]*(?:/[a-z0-9._-]+)*:(?:v?\d[\w.-]*|latest)$"
)
IMAGES_TODAY = {
    "apps/config/app.py": {"python:3.12-slim-bookworm"},  # the sandbox of agents' code, KHAI_EXEC_IMAGE
    "integrations/sandbox/openshell.py": {"python:3.12-slim-bookworm"},
    "core/workflow/masters.py": {"ghcr.io/nvidia-tao/tao-pytorch:v1.0"},  # an example in an error message
}


def gears() -> dict[str, str]:
    """The folder of each gear of KHAI, with its name in a plan."""
    found = {}
    for path in sorted((KHAI / "skills").glob("*/SKILL.md")):
        name = re.search(r"^gear: *([\w-]+)", path.read_text(), re.MULTILINE)
        if name:
            found[path.parent.name] = name[1]
    return found


def strings(source: str) -> Iterator[tuple[int, str]]:
    """The strings of a Python file with their lines, without its docstrings and comments."""
    tree = ast.parse(source)
    texts = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in texts:
            yield node.lineno, node.value


def files(*places: str, suffixes: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    for place in places:
        top = KHAI / place
        for path in [top] if top.is_file() else sorted(top.rglob("*")):
            if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts:
                yield path.relative_to(KHAI).as_posix(), path.read_text()


def named_skills(source: str, folders: list[str]) -> set[str]:
    pattern = re.compile(rf"(?<![\w/-])(?:{'|'.join(folders)})(?:/[a-z][a-z_-]*)*(?![\w-])")
    return {name for _, text in strings(source) for name in pattern.findall(text)}


def compares_a_gear(source: str, names: set[str]) -> list[int]:
    """The lines that ask which gear it is, such as ``if run.gear == "data"``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        parts = [part for side in sides for part in ast.walk(side)]
        literal = any(isinstance(part, ast.Constant) and part.value in names for part in parts)
        constant = any(isinstance(part, ast.Name) and part.id.endswith("_GEAR") for part in parts)
        asked = any(
            "gear" in ast.unparse(side).lower() for side in sides if not isinstance(side, ast.Constant)
        )
        if asked and (literal or constant):
            lines.append(node.lineno)
    return lines


def images_in_python(source: str) -> set[str]:
    return {
        text if len(text) < 80 else found[0] for _, text in strings(source) if (found := _IMAGE.search(text))
    }


def images_in_settings(text: str) -> set[str]:
    found = set()
    for line in text.splitlines():
        words = re.split(r"[\s\"'=,]+", line.split("#")[0])
        found |= {word for word in words if _IMAGE.search(word)}
    return found


def image_keys(value: object, at: str = "") -> list[str]:
    if isinstance(value, list):
        return [key for item in value for key in image_keys(item, at)]
    if not isinstance(value, dict):
        return []
    here = [f"{at}{key}" for key in value if "image" in key.lower()]
    return here + [key for name, item in value.items() for key in image_keys(item, f"{at}{name}.")]


def test_the_harness_names_no_more_skills_than_today():
    found = {}
    for path, source in files("core", "harness", "apps", "integrations", suffixes=(".py",)):
        if path != KHAIS_OWN and (names := named_skills(source, list(gears()))):
            found[path] = names
    assert found == NAMED_TODAY, "put it into the skill; an entry that is gone leaves NAMED_TODAY too"


def test_no_code_asks_which_gear_it_is():
    names, found = set(gears().values()), {}
    for path, source in files("core", "harness", "apps", "integrations", suffixes=(".py",)):
        if lines := compares_a_gear(source, names):
            found[path] = len(lines)
    assert found == COMPARED_TODAY, "write a method in the gear.py of the gear"


def test_no_file_of_a_gear_is_outside_the_skills():
    words = re.compile(r"deft|(?:" + "|".join(name.removesuffix("-gear") for name in gears()) + r")[_-]gear")
    paths = {
        path.relative_to(KHAI).as_posix()
        for place in ("core", "harness", "apps", "integrations")
        for path in (KHAI / place).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert {path for path in paths if words.search(path)} == GEAR_FILES_TODAY, "it belongs in skills/<gear>/"


def test_no_image_address_is_outside_the_master_skills():
    found = {}
    for path, source in files(*CODE, suffixes=(".py",)):
        if images := images_in_python(source):
            found[path] = images
    assert found == IMAGES_TODAY, "an image address belongs in the front matter of a master skill"


def test_no_settings_file_names_an_image():
    found = {
        path: images
        for path, text in files("core", "harness", "apps", "integrations", suffixes=SETTINGS)
        if (images := images_in_settings(text))
    }
    assert found == {}, "an image address belongs in the front matter of a master skill"


def test_the_configuration_has_no_key_for_images():
    found = {
        path: keys
        for path, text in files("apps", suffixes=(".json",))
        if (keys := image_keys(json.loads(text)))
    }
    assert found == {}, "an image address belongs in the front matter of a master skill"


def test_these_checks_find_what_was_there_before():
    old = """
        '''The data-gear, in a docstring.'''
        IMAGES = {"pytorch": "ghcr.io/nvidia-tao/khai-pytorch@sha256:%s"}
        OPERATIONS = {"data-gear/mine": "pytorch"}
        def next_step(run):
            if run.gear == "data" or run.gear in ("hpo", "model"):
                return f"data-gear/route/{run.name}"
    """ % ("0" * 64)
    old = "\n".join(line[8:] for line in old.splitlines())
    assert named_skills(old, list(gears())) == {"data-gear/mine", "data-gear/route"}
    assert compares_a_gear(old, {"data", "hpo", "model"}) == [6, 6]
    assert len(images_in_python(old)) == 1
    config = {"gears": {"images": {"pytorch": "x"}, "operations": [{"image": "pytorch"}]}}
    assert image_keys(config) == ["gears.images", "gears.operations.image"]
    for image in (
        "ghcr.io/a/b:v1",
        "localhost.example:5000/b:latest",
        "nvidia/pytorch:24.10",
        "ubuntu:22.04",
    ):
        assert images_in_settings(f'  "pytorch": "{image}",  # why') == {image}
    for other in ("https://ghcr.io/a/b", "10:30", "a:b", "http://127.0.0.1:8651", "khai.cv.defaults.v1"):
        assert images_in_settings(f'  "value": "{other}"') == set()
