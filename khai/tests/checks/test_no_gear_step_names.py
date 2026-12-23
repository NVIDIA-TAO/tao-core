# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under `khai/core`, `khai/harness` or `khai/op` declares a gear's step type or workflow:
they arrive in a gear's describe document (the installed declarations), never in tao-khai source.
The names below are every step type and workflow id the gear repositories declare (their
``gear/steps.yaml`` and ``gear/workflows/``). The check scans for them as the literals a
declaration takes — a quoted string in Python, a bare word in YAML — and allow-lists the files
that still name one for an engine reason, each with its reason, so a new file naming a gear's
step type or workflow fails."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = (ROOT / "khai" / "core", ROOT / "khai" / "harness", ROOT / "khai" / "op")

# Every step type and workflow id a gear declares (the describe fixtures' ``capabilities.gears``).
GEAR_NAMES = (
    # data gear steps and workflows
    "check_pool", "analyze", "route", "mine", "augment", "generate", "auto_label", "verify",
    "check", "deft", "deft_mining",
    # model gear steps and workflows (the deploy image's steps are filed model_gear)
    "fit", "search_student", "distill", "keep_pareto", "quantize", "measure_students",
    "student_eval", "check_deployment", "compile", "train", "evaluate", "predict", "infer",
    "export", "keep_best", "compress",
    # hpo gear
    "propose_trial", "hpo",
)

# Files (or directories) still naming one, with the reason — keep this list exact: a new hit
# fails the test until it is removed or added here with its reason.
ALLOW = {
    "khai/core/cv/defaults.py": (
        "site ``cv_defaults``: budget splits and method defaults name workflows and methods"
    ),
    "khai/core/cv/schema/packs.py": "pack stage constants share the names (``CHECK``)",
    "khai/core/cv/vocab.py": (
        "vocabulary enums name operation kinds and slots that coincide with step-type ids"
    ),
    "khai/harness/cv/loop/actions.py": "telemetry ``category`` label, not a workflow",
    "khai/harness/cv/loop/service/stages.py": "telemetry ``category`` label, not a workflow",
    "khai/harness/cv/runner/workspace.py": "telemetry ``category`` label, not a workflow",
    "khai/harness/runs/bridge.py": "telemetry ``category``/span labels, not a workflow",
    "khai/harness/cv/defaults.py": "a documented example request names the workflow",
    "khai/harness/cv/context.py": "a method contract's ``verify`` param, not the step type",
    "khai/harness/cv/execution/fake.py": "the scripted backend records step ids and outputs",
    "khai/harness/cv/extract.py": "signal extraction reads a finished step's result by id",
    "khai/harness/cv/loop/migrations.py": (
        "the schema 11 migration names the one workflow a schema 10 store's second stages ran"
    ),
    "khai/harness/cv/loop/run_record.py": (
        "report.json vocabulary (a remediation ``route``, a ``check`` function), not declarations"
    ),
    "khai/harness/cv/recipes.py": "recipe orchestration references step ids",
    "khai/harness/cv/runner/staging.py": "a model config section is named ``train``",
    "khai/op/container.py": "``__all__`` exports a ``check`` function (not the step type)",
    "khai/harness/cv/registries/bindings.py": (
        "``LEGACY_BINDING_OPERATIONS`` reads a pre-migration site's four-operation permission list"
    ),
    "khai/harness/cv/registries/models.py": (
        "``EVALUATE_OPERATION`` names the operation the model gear publishes under ``model.evaluate``"
    ),
    "khai/harness/cv/registries/tasks.py": (
        "the analyzer operation's fallback name (the data gear's ``analyze``)"
    ),
    "khai/harness/cv/gears.py": "a model config section is named ``train``",
    "khai/harness/cv/loop/service/run_records.py": (
        "the record's ``trains`` flag reads the composed workflow's step kinds"
    ),
    "khai/harness/cv/planner/compose.py": (
        "the plan policy composes a request's workflow from intent: it emits the step types"
        " and workflow ids it composes"
    ),
    "khai/harness/cv/registries/workflows.py": (
        "the classifier and the deliverables read a declared workflow's step ids"
    ),
    "khai/harness/cv/sessions/sessions.py": (
        "a method contract's ``verify`` param, not the step type"
    ),
    "khai/harness/cv/site/site.py": (
        "the gap analysis' operation name, which the VLM check's Job runs under"
    ),
    "khai/harness/cv/task.py": "a method contract's ``verify`` param, not the step type",
}

_PY = re.compile(r"""["'](""" + "|".join(sorted(set(GEAR_NAMES), key=len, reverse=True)) + r""")["']""")
_YAML = re.compile(r"(?<![\w.])(" + "|".join(sorted(set(GEAR_NAMES), key=len, reverse=True)) + r")(?![\w.])")


def _allowed(path: Path) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    return any(
        relative == allowed or relative.startswith(allowed)
        for allowed in ALLOW
    )


def test_no_source_declares_a_gears_step_type_or_workflow():
    offenders = []
    for source in SOURCES:
        for path in sorted(source.rglob("*")):
            if "__pycache__" in path.parts or _allowed(path):
                continue
            pattern = _YAML if path.suffix in (".yaml", ".yml") else (
                _PY if path.suffix == ".py" else None
            )
            if pattern is None:
                continue
            for line in path.read_text().splitlines():
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}: {line.strip()[:60]}")
    assert offenders == []
