# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task layers (DESIGN §7e): ``scorer.py`` — the scorer interface — imports only the modules
the layers share (``tasks.codecs``, ``tasks.contract``, ``op.context``), never the codec classes or
the plug-in registries; the task's ``Task`` façade is built by ``khai.op.tasks`` from the declared
or installed profile, with the codec looked up by task id. The task scorers are the model stack's
(``khai_pytorch.scoring``), registered through ``plugins.registries().scorers``.
"""
import ast
import subprocess
import sys
import unittest
from pathlib import Path
from sys import stdlib_module_names

from khai.op import plugins, tasks
from khai.op.context import UnsupportedOperation
from khai.op.tasks.codec import TaskCodec
from khai.op.tasks.detection.grounding.codec import GroundingCodec
from khai.op.tasks.segmentation.referring.codec import ReferringCodec

LAYER_MODULES = (
    "khai.op.tasks.contract",
    "khai.op.tasks.codecs",
    "khai.op.tasks.scorer",
    "khai.op.context",
    "khai.op.resolved",
    "numpy",
    "jsonschema",
)
TASKS = Path(__file__).parents[3] / "op" / "tasks"
_STDLIB = set(stdlib_module_names)


def _imports(path: Path) -> set[str]:
    """Every module ``path`` imports from, as dotted roots (``a.b`` -> ``a.b``)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class ScorerLayerTests(unittest.TestCase):
    """``scorer.py`` — the interface the model stack's scorers implement — stays inside the allowed imports."""

    def _check(self, path: Path) -> None:
        for name in _imports(path):
            top = name.partition(".")[0]
            allowed = name.startswith("khai.op.tasks.") and any(
                name == m or name.startswith(m + ".") for m in LAYER_MODULES
            )
            self.assertTrue(
                allowed or top in _STDLIB or name in LAYER_MODULES or top == "numpy",
                f"{path.name} imports {name}, which is not a scorer-layer import",
            )

    def test_the_scorer_interface_imports_only_its_shared_modules(self):
        self._check(TASKS / "scorer.py")

    def test_task_facades_expose_the_layers_and_the_registered_scorer(self):
        """``TASK.contract``/``.codec`` behind the task's historical surface; ``.scorer`` the registry's."""
        for profile, task in tasks.TASKS.items():
            with self.subTest(profile):
                self.assertIs(task.contract.profile, task.profile)
                self.assertIs(task.codec.contract, task.contract)
                self.assertEqual(task.metric_ids, task.contract.metric_ids)
                if profile in plugins.registries().scorers:   # an image with the model stack
                    self.assertIs(task.scorer.contract, task.contract)

    def test_the_codec_is_looked_up_by_task_id(self):
        """Grounding and referring keep their codec overrides; every other id gets the plain codec."""
        self.assertIs(tasks.codec_for("detection.grounding.v1"), GroundingCodec)
        self.assertIs(tasks.codec_for("segmentation.referring.v1"), ReferringCodec)
        for profile in tasks.TASKS:
            if profile in ("detection.grounding.v1", "segmentation.referring.v1"):
                continue
            with self.subTest(profile):
                self.assertIs(tasks.codec_for(profile), TaskCodec)
        self.assertIs(tasks.codec_for("custom.task.v1"), TaskCodec)

    def test_a_task_without_a_registered_scorer_fails_the_job(self):
        """``score`` on an image whose registries have no scorer for the profile: ``UnsupportedOperation``."""
        scorers = plugins.registries().scorers
        saved = scorers.pop("detection.boxes.v1", None)
        try:
            task = tasks.get("detection.boxes.v1")
            with self.assertRaisesRegex(UnsupportedOperation, "has no scorer in this image"):
                task.score({"image_id": 1, "file_name": "x"}, {})
        finally:
            if saved is not None:
                scorers["detection.boxes.v1"] = saved

    def test_install_registers_a_task_contract_document(self):
        """``install`` adds a Job-staged profile for the image's run: digest-verified, id-conflict-refusing."""
        profile = next(iter(tasks.TASKS.values())).profile.model_copy(
            update={"id": "custom.probe.v1"})
        document = profile.model_dump(mode="json")
        digest = tasks.task_digest(profile)
        try:
            installed = tasks.install(document, digest)
            self.assertEqual(installed.id, "custom.probe.v1")
            self.assertIn("custom.probe.v1", tasks.TASKS)
            task = tasks.get("custom.probe.v1")
            self.assertIsInstance(task.codec, TaskCodec)   # an installed id scores with the plain codec
            self.assertEqual(task.contract.profile.id, "custom.probe.v1")
            # Installing the same document again is idempotent; another profile of the same id is refused.
            tasks.install(document, digest)
            with self.assertRaisesRegex(ValueError, "does not match"):
                tasks.install(document, "0" * 64)
            other = profile.model_copy(update={"title": "Different"})
            with self.assertRaisesRegex(ValueError, "different profile"):
                tasks.install(other.model_dump(mode="json"), tasks.task_digest(other))
        finally:
            tasks._INSTALLED.pop("custom.probe.v1", None)
            tasks._BUILT.pop("custom.probe.v1", None)

    def test_a_data_image_resolves_a_task_only_after_install(self):
        """No declared ``tasks`` package (the data gear's image): ``khai.op.tasks`` imports with an
        empty table and a task resolves only once its Job's staged contract is ``install``ed."""
        script = """
from khai.core.cv.config.spec import plugin_specs
plugin_specs(())   # no stack plug-in declarations: the data image's world
from khai.op import tasks
assert dict(tasks.TASKS) == {}, tasks.TASKS
try:
    tasks.get("detection.probe.v1")
except ValueError as error:
    assert "No task profile" in str(error)
else:
    raise AssertionError("get() resolved an undeclared task")
document = {
    "id": "detection.probe.v1", "category": "detection", "title": "Probe",
    "description": "A staged task.",
    "annotation": {"data_format": "detection.probe", "description": "rows",
                   "prediction": "{}", "row_schema": {"type": "object"}},
    "metrics": [{"id": "score", "description": "s", "direction": "maximize",
                 "unit": "fraction", "aggregation": "mean"}],
    "protocol": "probe.v1",
}
from khai.core.cv.schema.tasks import TaskProfile
profile = tasks.install(document, tasks.task_digest(TaskProfile.parse(document)))
assert tasks.get("detection.probe.v1").contract.profile.id == "detection.probe.v1"
assert tasks.get("detection.probe.v1").metric_ids == ("score",) or "score" in tasks.get("detection.probe.v1").metric_ids
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_an_unknown_profile_fails_the_same_way_as_before(self):
        with self.assertRaisesRegex(ValueError, "No task profile unknown.probe.v1"):
            tasks.get("unknown.probe.v1")


if __name__ == "__main__":
    unittest.main()
