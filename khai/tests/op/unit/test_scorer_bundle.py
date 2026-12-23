# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer bundle (``khai/op/scorer_bundle.py``): a deterministic build of the declaring stack's
scoring package, its allowlist enforced, the compatibility rule, in-memory loading by digest and
``evaluate_predictions``' refusals before it touches a dataset."""


import sys

import pytest

from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.schema.scorers import (
    SCORER_BUNDLE_SCHEMA,
    ScorerBundle,
    compatible,
    scorer_bundle_digest,
)
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.validation import canonical_json
from khai.core.errors import ValidationError
from khai.op import plugins, scorer_bundle
from khai.op.scorer_bundle import _relativize


@pytest.fixture(scope="module")
def built():
    """The fixture stack's scoring package's bundle (``plugins.active()``'s)."""
    plugins.active()
    bundles = scorer_bundle.build_bundle()
    assert bundles, "no plug-in declares a scoring_package"
    return bundles


def test_the_build_is_deterministic_and_covers_every_registered_scorer(built):
    again = scorer_bundle.build_bundle()
    for name, bundle in built.items():
        assert scorer_bundle_digest(bundle) == scorer_bundle_digest(again[name])
        assert set(bundle.entries) == {
            task for task, cls in plugins.registries().scorers.items()
            if cls.__module__ == name or cls.__module__.startswith(name + ".")
        }
        assert bundle.schema_ == SCORER_BUNDLE_SCHEMA


def test_self_imports_are_rewritten_relative_at_each_depth():
    rewritten = _relativize("from pkg.sub.mod import X\n", "pkg", "__init__.py")
    assert rewritten == "from .sub.mod import X\n"
    rewritten = _relativize("from pkg.common import m\n", "pkg", "a/b.py")
    assert rewritten == "from ..common import m\n"
    rewritten = _relativize("from pkg import X\n", "pkg", "a/b.py")
    assert rewritten == "from .. import X\n"
    with pytest.raises(ValueError, match="plain-imports"):
        _relativize("import pkg.common\n", "pkg", "a/b.py")


def _document(files, entries, requires=None, api=1):
    return {"schema": SCORER_BUNDLE_SCHEMA, "files": files, "entries": entries,
            "requires": requires or {"python": "3.12", "numpy": ">=2,<3"}, "api": api}


def test_an_import_outside_the_allowlist_is_refused():
    with pytest.raises(ValueError, match="imports torch"):
        ScorerBundle.parse(_document({"s.py": "import torch\n", "__init__.py": ""},
                                     {"t": "s:S"}), "bundle")
    with pytest.raises(ValueError, match="imports khai_pytorch"):
        ScorerBundle.parse(_document({"s.py": "from khai_pytorch.scoring import x\n"},
                                     {"t": "s:S"}), "bundle")


def test_entries_must_name_bundled_modules_and_requires_python_and_numpy():
    with pytest.raises(ValueError, match="none of the bundle's files"):
        ScorerBundle.parse(_document({"s.py": "class S:\n    pass\n"}, {"t": "other:S"}), "bundle")
    with pytest.raises(ValueError, match="requires misses"):
        ScorerBundle.parse(_document({"s.py": "class S:\n    pass\n"}, {"t": "s:S"},
                                     requires={"python": "3.12"}), "bundle")


def test_the_compatibility_rule():
    requires = {"python": "3.12", "numpy": ">=2.0,<3", "api": 1}
    assert compatible(requires, {"python": "3.12.9", "numpy": "2.5.1", "api": 1})
    assert not compatible(requires, {"python": "3.11.9", "numpy": "2.5.1", "api": 1})
    assert not compatible(requires, {"python": "3.12.9", "numpy": "1.26", "api": 1})
    assert not compatible(requires, {"python": "3.12.9", "numpy": "3.1", "api": 1})
    assert not compatible(requires, {"python": "3.12.9", "numpy": "2.5.1", "api": 2})


def test_load_scorer_serves_the_entries_task_and_refuses_others(built):
    bundle = next(iter(built.values()))
    sha256 = scorer_bundle_digest(bundle)
    task_id = sorted(bundle.entries)[0]
    cls = scorer_bundle.load_scorer(bundle, sha256, task_id)
    assert issubclass(cls, scorer_bundle.Scorer)
    assert cls.__module__.startswith(f"khai_bundle_{sha256[:16]}.")
    with pytest.raises(ValidationError, match="serves no task"):
        scorer_bundle.load_scorer(bundle, sha256, "no.such.v1")


def test_load_scorer_imports_the_named_module_without_the_bundles_init():
    """A scoring package's ``__init__.py`` re-exports every scorer; running it on an image that
    installed only the scored task's contract fails inside the sibling scorers' module-level
    ``task_profile_of``. ``load_scorer`` imports just the module the entry names."""
    sha256 = "c" * 64
    document = _document(
        {"__init__.py": "raise RuntimeError('the bundle init ran')\n",
         "good.py": "from khai.op.api import Scorer\nclass S(Scorer):\n    pass\n",
         "other.py": "raise RuntimeError('a sibling module ran')\n"},
        {"t.v1": "good:S"},
    )
    bundle = ScorerBundle.parse(document, "bundle")
    package = f"khai_bundle_{sha256[:16]}"
    try:
        cls = scorer_bundle.load_scorer(bundle, sha256, "t.v1")
        assert cls.__name__ == "S"
        assert cls.__module__ == f"{package}.good"
    finally:
        for name in [name for name in sys.modules if name == package or name.startswith(package + ".")]:
            sys.modules.pop(name, None)


def test_evaluate_refuses_a_missing_or_tampered_bundle_before_any_dataset(tmp_path):
    job = {"operation": "evaluate_predictions"}
    request = {"task": "detection.boxes.v1"}
    with pytest.raises(ValidationError, match="staged scorer bundle"):
        scorer_bundle.evaluate_predictions(job, {"request": request}, None, tmp_path, tmp_path)
    sha256 = "a" * 64
    job["scorer_bundle"] = {"sha256": sha256, "path": sha256}
    with pytest.raises(ValidationError, match=f"is not {sha256}"):
        scorer_bundle.evaluate_predictions(job, {"request": request}, None, tmp_path, tmp_path)


def test_the_staged_task_contract_resolves_inside_the_inputs_dir(tmp_path, monkeypatch):
    """The Job's ``task_contract.path`` is relative to its staged inputs, not the process cwd:
    ``evaluate_predictions`` re-runs ``install_task_contract`` on the Job's payload and must reach
    the staged file there (a cwd-relative read answered ENOENT on the worker)."""
    document = {
        "id": "detection.probe.v1", "category": "detection", "title": "Probe",
        "description": "A staged task.",
        "annotation": {"data_format": "detection.probe", "description": "rows",
                       "prediction": "{}", "row_schema": {"type": "object"}},
        "metrics": [{"id": "score", "description": "s", "direction": "maximize",
                     "unit": "fraction", "aggregation": "mean"}],
        "protocol": "probe.v1",
    }
    sha256 = task_digest(TaskProfile.parse(document))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / sha256).write_text(canonical_json(document))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    job = {"operation": "evaluate_predictions",
           "task_contract": {"sha256": sha256, "path": sha256}}
    # past the contract install the refusal must be the scorer bundle's, not ENOENT on the path
    with pytest.raises(ValidationError, match="staged scorer bundle"):
        scorer_bundle.evaluate_predictions(
            job, {"request": {"task": "detection.probe.v1"}}, None, inputs, tmp_path)


def test_evaluate_refuses_an_incompatible_runtime(built, tmp_path):
    bundle = next(iter(built.values()))
    document = bundle.model_dump(mode="json", by_alias=True)
    document["requires"]["python"] = "9.99"  # no image runs it
    sha256 = scorer_bundle_digest(ScorerBundle.parse(document, "bundle"))
    staged = tmp_path / sha256
    staged.write_text(canonical_json(document))
    job = {"operation": "evaluate_predictions",
           "scorer_bundle": {"sha256": sha256, "path": sha256}}
    request = {"task": sorted(document["entries"])[0]}
    with pytest.raises(ValidationError, match="scorer_runtime"):
        scorer_bundle.evaluate_predictions(job, {"request": request}, None, tmp_path, tmp_path)


def test_export_scorer_writes_the_bundle_document(built, capsys):
    document = scorer_bundle.export_scorer()
    assert document["schema"] == SCORER_BUNDLE_SCHEMA
    assert scorer_bundle_digest(ScorerBundle.parse(document, "bundle")) == scorer_bundle.installed_digest()
