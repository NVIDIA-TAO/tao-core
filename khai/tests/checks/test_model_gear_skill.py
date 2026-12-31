# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skill ``model-gear`` and those in its folder: their form, their links, and that every step card fits
the operation, the method and the request that it names."""

import re
from pathlib import Path

import pytest
import yaml

from khai.core.cv.defaults import method_params
from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.components import DeploymentCheck, EngineMeasureRequest
from khai.core.cv.vocab import ArtifactSchema, ComponentId, ComponentKind, Module, Operation
from khai.harness.skills import load_skills

SKILL = Path(__file__).resolve().parents[2] / "skills" / "model-gear"
INSIDE = sorted(path.parent.name for path in SKILL.glob("*/SKILL.md"))
CARDS = {path.parent.name: yaml.safe_load(path.read_text()) for path in sorted(SKILL.glob("*/skill.yaml"))}
JOBS = [name for name, card in CARDS.items() if "job" in card["task"]]
KINDS = {
    "export": ComponentKind.EXPORTER,
    "quantize": ComponentKind.QUANTIZER,
    "edit_graph": ComponentKind.GRAPH_EDITOR,
    "build_plugin": ComponentKind.PLUGIN_BUILDER,
    "compile": ComponentKind.COMPILER,
    "run_engine": ComponentKind.ENGINE_RUNNER,
    "profile_engine": ComponentKind.ENGINE_PROFILER,
    "profile_kernels": ComponentKind.KERNEL_PROFILER,
}
JSON_FORMATS = {"khai.export.v1", "khai.engine-set", "khai.measurement"}  # results that a step hands on whole
OTHER_FORMATS = {"folder", "khai.sample-measurements"}  # what a user gives, and what `evaluate` compares with


def _front_matter(path):
    return yaml.safe_load(path.read_text().split("---\n")[1])


def _schemas(operation):
    if operation == "measure":  # its kind also takes requests on checkpoints
        return EngineMeasureRequest.model_json_schema(by_alias=True), DeploymentCheck.model_json_schema()
    return kind_schemas(KINDS[operation])


@pytest.mark.parametrize("name", INSIDE)
def test_a_skill_inside_has_its_folders_name_and_says_when_to_load_it(name):
    meta = _front_matter(SKILL / name / "SKILL.md")

    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert meta["name"] == name
    assert 0 < len(meta["description"].strip()) <= 1024


def test_the_gateway_loads_the_whole_skill_and_the_main_page_names_every_one_inside():
    skill = load_skills().skills["model-gear"]

    linked = set(re.findall(r"\]\(([a-z-]+)/SKILL\.md\)", skill.instructions))
    assert linked == set(INSIDE)
    table = re.findall(r"^\| \[([a-z-]+)\]", skill.instructions, re.MULTILINE)
    steps = [f"model-gear/{name}" for name in table if name in CARDS]
    assert _front_matter(SKILL / "SKILL.md")["steps"] == steps


def test_every_link_leads_to_a_file_and_none_needs_the_internet():
    for page in SKILL.rglob("*.md"):
        text = page.read_text()
        assert "http://" not in text and "https://" not in text, page
        for link in re.findall(r"\]\(([^)#]+)\)", text):
            assert (page.parent / link).exists(), f"{page}: {link}"


@pytest.mark.parametrize("image, script", [("pytorch_int8", "khai-pt"), ("deploy_jetson", "khai-deploy")])
def test_the_commands_run_in_the_images_of_the_front_matter(image, script):
    repository, digest = _front_matter(SKILL / "SKILL.md")["images"][image].split("@")
    text = (SKILL / "scripts" / "bin" / script).read_text()

    assert re.findall(r"^digest=(\S+)", text, re.MULTILINE) == [digest]
    assert f":-{repository}@$digest}}" in text


def test_every_op_has_a_step_card_and_only_the_scorer_is_a_command():
    """``test_model_gear_score`` runs that one."""
    table = re.findall(r"^\| \[([a-z-]+)\]", (SKILL / "SKILL.md").read_text(), re.MULTILINE)

    assert set(table) == set(CARDS)
    assert set(CARDS) - set(JOBS) == {"evaluate"}


@pytest.mark.parametrize("name", JOBS)
def test_a_step_card_fits_the_operation_that_it_runs(name):
    card = CARDS[name]
    job = card["task"]["job"]
    operation = job["operation"]
    request, result = _schemas(operation)

    assert (card["apiVersion"], card["name"]) == ("khai.skill/v1", name)
    assert operation == name.replace("-", "_") == Operation(operation).value
    if operation == "export":
        assert job["component"] == "export.${plan.model}"
    else:
        assert job["component"] in {component.value for component in ComponentId}
        [(module, method)] = job["method"].items()
        assert method_params(Module(module).value, method, None) is not None
    assert set(job["request"]) <= set(request["properties"])
    assert set(request["required"]) - {"schema_version"} <= set(job["request"])  # KHAI fills the version in
    for output in card["outputs"].values():
        field = output["from"].partition(".")[2]
        assert not field or field in result["properties"]


@pytest.mark.parametrize("name", CARDS)
def test_a_step_card_uses_what_it_takes_and_names_formats_that_exist(name):
    card = CARDS[name]
    taken = {f"inputs.{one}" for one in card["inputs"]} | {f"with.{one}" for one in card.get("params", {})}
    read = set(re.findall(r"\$\{((?:inputs|with)\.\w+)\}", str(card["task"])))
    values = (*card["inputs"].values(), *card["outputs"].values())
    formats = {one["format"] for one in values if "format" in one}

    assert read == taken
    assert formats <= JSON_FORMATS | OTHER_FORMATS | {schema.value for schema in ArtifactSchema}
    assert f"`model-gear/{name}`" in (SKILL / name / "SKILL.md").read_text()
