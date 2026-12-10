# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: tao-skill-bank conversion edges (fences, run lines, registry validity, odd skills)."""

import io
import json
import math
from pathlib import Path

import pytest
import yaml

from khai.apps.cli.main import main
from khai.core.cv.knowledge import load_registry
from khai.core.cv.knowledge.schema import RegistryDocument
from khai.integrations.knowledge.skillbank import convert_skill_bank

FIXTURE = Path(__file__).parents[1] / "fixtures" / "skillbank"

SKILL_FRONT = "---\nname: {name}\ndescription: A detector for tests.\n---\n"


def bank(tmp_path, skills, manifest=None, data_skills=()):
    """A minimal skill bank: ``skills`` maps a model skill folder to (SKILL.md body, train schema | None)."""
    root = tmp_path / "bank"
    models = root / "skills" / "models"
    models.mkdir(parents=True)
    (models / "schemas.manifest.json").write_text(json.dumps({"models": manifest or {}}))
    for name, (body, schema) in skills.items():
        folder = models / name
        folder.mkdir()
        if body is not None:
            (folder / "SKILL.md").write_text(SKILL_FRONT.format(name=name) + body)
        if schema is not None:
            (folder / "schemas").mkdir()
            (folder / "schemas" / "train.schema.json").write_text(
                schema if isinstance(schema, str) else json.dumps(schema)
            )
    for name, body in data_skills:
        folder = root / "skills" / "data" / name
        folder.mkdir(parents=True)
        if body is not None:
            (folder / "SKILL.md").write_text(SKILL_FRONT.format(name=name) + body)
    return root


def convert(root):
    return convert_skill_bank(root, revision="9.9.9", verified_at="2026-12-09")


def card(converted, source_id):
    return next(doc for doc in converted.documents if doc.source_id == source_id).markdown


# --- fences and run lines -------------------------------------------------------------------------------


def test_tilde_fences_are_stripped_like_backtick_fences(tmp_path):
    body = "## Hardware\n\nNeeds 16 GB.\n\n~~~bash\npython train.py --secret-command\n~~~\n\nA100 works.\n"
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "secret-command" not in text and "A100 works." in text and "~~~" not in text


def test_the_line_leading_into_a_dropped_block_is_dropped_with_it(tmp_path):
    """QA: deploy cards kept "Recommended starting overrides:" with nothing after it."""
    body = (
        "## Hardware\n\nNeeds 16 GB.\n\nRecommended starting overrides:\n\n```python\n{'batch': 4}\n```\n\n"
        "- Supported: FP16:\n\n```yaml\nx: 1\n```\n\nA100 works.\n"
    )
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "Recommended starting overrides" not in text and "Needs 16 GB." in text and "A100 works." in text
    assert "- Supported: FP16:" in text  # a list item keeps its text


def test_a_numbered_step_leading_into_a_dropped_block_is_dropped_and_run_sections_are_left_out(tmp_path):
    """QA2: "2. Validate the spec:" stayed with nothing after it; Preflight and Execution Order sections are
    run instructions, not knowledge."""
    body = "## Hardware\n\nNeeds 16 GB.\n\n2. Validate the spec:\n\n```bash\nx\n```\n\nA100 works.\n"
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "Validate the spec" not in text and "Needs 16 GB." in text and "A100 works." in text
    from khai.integrations.knowledge.skillbank import RUN_HEADING

    for heading in ("Preflight", "Execution Order", "Reference invocation", "Reference Python Recipe"):
        assert RUN_HEADING.search(heading)
    assert not any(RUN_HEADING.search(heading) for heading in ("Inputs", "Outputs", "Purpose", "Method"))


def test_indented_fence_inside_a_list_item_is_stripped(tmp_path):
    body = (
        "## Hardware\n\n- Check the GPU:\n\n   ```bash\n   python check_gpu.py --leak-me\n   ```\n\n"
        "- 16 GB memory.\n"
    )
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "--leak-me" not in text, text


def test_nested_four_backtick_fence_is_stripped_entirely(tmp_path):
    body = (
        "## Hardware\n\nExample:\n\n````markdown\n```bash\npython nested.py --leak-me\n```\n````\n\nA100.\n"
    )
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "--leak-me" not in text, text


def test_an_unterminated_fence_does_not_leak_its_command(tmp_path):
    body = "## Hardware\n\nA100.\n\n```bash\npython unterminated.py --leak-me\n"
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "--leak-me" not in text, text


def test_a_heading_inside_a_fence_does_not_open_a_section(tmp_path):
    body = "## Hardware\n\nA100.\n\n```md\n## Supported Actions\nrm -rf /\n```\n"
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert "rm -rf" not in text and "## Supported Actions" not in text


@pytest.mark.parametrize(
    "line",
    [
        "Run it with docker run nvcr.io/tao",
        "Submit with sbatch job.sh",
        "srun -N1 python x",
        "kubectl apply -f job.yaml",
        "Use the launcher script",
        "tao model rtdetr train -e spec.yaml",
        "torchrun --nproc 8 train.py",
        "pip install nvidia-tao",
    ],
)
def test_run_lines_are_dropped_from_fact_sections(tmp_path, line):
    body = f"## Hardware\n\n- 16 GB GPU.\n- {line}\n"
    text = card(convert(bank(tmp_path, {"m": (body, None)})), "skillbank:models/m")
    assert line not in text and "16 GB GPU." in text


def test_a_run_line_inside_a_wrapped_bullet_leaves_no_dangling_fragment(tmp_path):
    """The real tao-validate-dataset-format Prerequisites bullet wraps over two lines; dropping only the
    line naming ``pip install`` leaves the second half of the sentence in the card."""
    converted = convert_skill_bank(FIXTURE, revision="7.3.1", verified_at="2026-12-09")
    text = card(converted, "skillbank:data/tao-validate-dataset-format")
    assert "is enough, no source repo)" not in text, text


def test_data_skill_cards_carry_no_shell_commands(tmp_path):
    """The module promises the planner's knowledge never suggests a shell command; the data skill's
    'Instructions' section (not a RUN_HEADING) is kept with `tao-daft validate ...` invocations."""
    converted = convert_skill_bank(FIXTURE, revision="7.3.1", verified_at="2026-12-09")
    text = card(converted, "skillbank:data/tao-validate-dataset-format")
    assert "--help" not in text and "tao-daft validate <format>" not in text


@pytest.mark.parametrize("heading", ["Quick start", "QuickStart", "Commands", "Usage", "Setup", "Install"])
def test_run_headings_drop_whole_data_skill_sections(tmp_path, heading):
    body = f"## Purpose\n\nValidates COCO.\n\n## {heading}\n\nDo this and that.\n"
    root = bank(tmp_path, {}, data_skills=[("d", body)])
    text = card(convert(root), "skillbank:data/d")
    assert "Do this and that." not in text and "Validates COCO." in text


# --- odd skills -----------------------------------------------------------------------------------------


def test_skills_without_schemas_or_skill_info_still_convert(tmp_path):
    converted = convert(bank(tmp_path, {"plain": ("## Hardware\n\nA100.\n", None)}))
    text = card(converted, "skillbank:models/plain")
    assert "# TAO model plain (plain)" in text and "Tuned parameters" not in text
    assert converted.registry["hparam_findings"] == [] and converted.registry["deploy_support"] == []


def test_a_folder_without_skill_md_is_skipped_for_models_and_data(tmp_path):
    root = bank(tmp_path, {"empty": (None, {"properties": {}})}, data_skills=[("nodoc", None)])
    converted = convert(root)
    assert converted.documents == ()


def test_a_bank_without_data_folder_converts(tmp_path):
    converted = convert(bank(tmp_path, {"m": ("## Hardware\n\nA100.\n", None)}))
    assert [doc.collection for doc in converted.documents] == ["tao-models"]


def test_conversion_is_deterministic():
    first = convert_skill_bank(FIXTURE, revision="7.3.1", verified_at="2026-12-09")
    second = convert_skill_bank(FIXTURE, revision="7.3.1", verified_at="2026-12-09")
    assert first.documents == second.documents
    assert json.dumps(first.registry, sort_keys=True) == json.dumps(second.registry, sort_keys=True)


def test_not_a_skill_bank_is_a_value_error(tmp_path):
    with pytest.raises(ValueError):
        convert(tmp_path)


# --- registry validity ----------------------------------------------------------------------------------

TUNED = {
    "automl_default_parameters": ["train.lr", "train.fixed", "train.wild", "train.pick", "train.inf"],
    "properties": {
        "train": {
            "properties": {
                "lr": {"type": "number", "minimum": 1e-6, "maximum": 1e-2, "default": 1e-4},
                "fixed": {"type": "number", "minimum": 4, "maximum": 4, "default": 4},
                "wild": {"type": "number", "minimum": 0, "maximum": float("inf"), "default": 1},
                "pick": {"type": "integer", "enum": [1, 2.5, None, True], "default": 1},
                "inf": {"type": "number", "default": float("nan")},
            }
        }
    },
}


def registry_of(tmp_path, schema=TUNED, skills=None):
    converted = convert(bank(tmp_path, skills or {"m": ("## Hardware\n\nA100.\n", schema)}))
    return converted, converted.registry


def test_registry_ids_match_the_fact_id_pattern_and_the_document_checks(tmp_path):
    _, registry = registry_of(tmp_path, json.dumps(TUNED).replace("Infinity", "Infinity"))
    RegistryDocument.check(registry, "qa")
    ids = [entry["id"] for entry in registry["hparam_findings"]]
    assert all(len(value) <= 96 for value in ids)
    import re

    assert all(re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,95}", value) for value in ids)


def test_low_equal_high_and_infinite_bounds(tmp_path):
    _, registry = registry_of(tmp_path)
    by_parameter = {entry["parameter"]: entry for entry in registry["hparam_findings"]}
    assert by_parameter["train.fixed"]["range"] == {"low": 4.0, "high": 4.0}
    assert "range" not in by_parameter["train.wild"]  # an infinite bound is no range
    assert by_parameter["train.pick"]["range"] == {"choices": [1, 2.5, None, True]}


def test_the_written_layer_loads_as_a_site_registry(tmp_path):
    """What `khai knowledge skillbank` writes must load with load_registry (plain JSON, no NaN)."""
    _, registry = registry_of(tmp_path)
    layer = tmp_path / "layer"
    layer.mkdir()
    (layer / "tao-skill-bank.yaml").write_text(yaml.safe_dump(registry, sort_keys=False))
    loaded = load_registry(layer)
    assert loaded.get("tao_m_train.fixed") is not None


def test_two_skills_with_one_network_arch_give_a_loadable_registry(tmp_path):
    """tao-skill-bank can carry two skills (e.g. train and a variant) for one network_arch: the converted
    deploy ids `tao_<arch>_trt_<precision>` then repeat, which load_registry refuses."""
    body = "## Export / TRT Defaults\n\n- TRT data types: FP32, FP16, INT8\n"
    root = bank(
        tmp_path,
        {"tao-train-x": (body, None), "tao-finetune-x": (body, None)},
        manifest={
            "tao-train-x": {"network_arch": "x", "actions": ["train"]},
            "tao-finetune-x": {"network_arch": "x", "actions": ["train"]},
        },
    )
    layer = tmp_path / "layer"
    code, _, error = _cli("skillbank", "--path", str(root), "--ref", "1.0", "--registry-out", str(layer))
    assert code == 0, error
    load_registry(layer)  # ValueError: Duplicate knowledge fact id tao_x_trt_fp32


def test_parameters_differing_only_in_case_give_unique_ids(tmp_path):
    schema = {
        "automl_default_parameters": ["train.LR", "train.lr"],
        "properties": {
            "train": {
                "properties": {
                    "LR": {"type": "number", "minimum": 0, "maximum": 1},
                    "lr": {"type": "number", "minimum": 0, "maximum": 1},
                }
            }
        },
    }
    _, registry = registry_of(tmp_path, schema)
    ids = [entry["id"] for entry in registry["hparam_findings"]]
    assert len(ids) == len(set(ids)), ids


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("- TRT data types: FP32, FP16 only — **INT8 is NOT supported**", {"int8": False}),
        ("- TRT data types: FP32 only; FP16 and INT8 are not supported", {"fp16": False, "int8": False}),
        ("- TRT data types: FP32, FP16. INT8: not supported", {"int8": False}),
    ],
)
def test_trt_data_type_wording_marks_unsupported_precisions(tmp_path, line, expected):
    body = f"## Export / TRT Defaults\n\n{line}\n"
    _, registry = registry_of(tmp_path, skills={"m": (body, None)})
    supported = {entry["precision"]: entry["supported"] for entry in registry["deploy_support"]}
    for precision, value in expected.items():
        assert supported.get(precision) is value, (line, supported)


def test_a_malformed_skill_front_matter_is_an_invalid_skill_bank_not_a_traceback(tmp_path):
    root = bank(tmp_path, {"m": ("## Hardware\n\nA100.\n", None)})
    (root / "skills" / "models" / "m" / "SKILL.md").write_text(
        "---\nname: [unclosed\n---\n## Hardware\n\nA.\n"
    )
    code, _, error = _cli(
        "skillbank", "--path", str(root), "--ref", "1.0", "--registry-out", str(tmp_path / "layer")
    )
    assert code != 0 and "invalid_skill_bank" in error, error


def _cli(*args):
    out, err = io.StringIO(), io.StringIO()
    try:
        code = main(
            ["knowledge", *args], environment={"KHAI_ENV_FILE": "/absent.env"}, stdout=out, stderr=err
        )
    except Exception as error:  # noqa: BLE001 - a traceback is what this QA test reports
        return 99, None, f"raised {type(error).__name__}: {error}"
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


def test_finite_helper_rejects_nan():
    from khai.integrations.knowledge.skillbank import _finite

    assert not _finite(math.nan) and not _finite(math.inf) and not _finite(True) and _finite(0)
