# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ownership check: modules of ``khai.core.cv``, ``khai.op`` and ``khai.harness.cv`` that a
single gear repo owns must be listed in ``ownership_pending.txt`` (and only those), and no gear repo's
source may import another gear repo's package.

Skips when a sibling checkout (``../tao-data-services``, ``../tao-pytorch``,
``../tao-deploy``, ``../tao-automl``) is absent. Runs with the default tier (``khai/tests/checks``)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ownership  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PENDING = Path(__file__).with_name("ownership_pending.txt")
SIBLINGS = {name: ROOT.parent / name for name in ownership.GEAR_REPOS}


def _pending_modules() -> dict[str, str]:
    """module name -> owner repo, parsed from ``ownership_pending.txt``."""
    pending = {}
    for line in PENDING.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        pending[fields[0].strip()] = fields[1].strip() if len(fields) > 1 else ""
    return pending


def _missing() -> list[str]:
    return [name for name, path in SIBLINGS.items() if not path.is_dir()]


@unittest.skipUnless(not _missing(), f"missing sibling checkout(s): {', '.join(_missing())}")
class OwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repos = {"tao-khai": ROOT, **SIBLINGS}
        cls.report = ownership.build_report(repos)

    def test_every_move_out_module_is_pending_with_its_owner(self):
        pending = _pending_modules()
        computed = self.report.move_out
        unlisted = sorted(set(computed) - set(pending))
        self.assertEqual(
            unlisted, [],
            "move-out modules missing from ownership_pending.txt: " + ", ".join(unlisted),
        )
        wrong_owner = sorted(
            module for module, owner in computed.items()
            if pending.get(module) and pending[module] != owner
        )
        self.assertEqual(wrong_owner, [], f"pending owner mismatch: {wrong_owner}")

    def test_no_pending_line_applies_to_a_module_that_stayed(self):
        pending = _pending_modules()
        stale = sorted(set(pending) - set(self.report.move_out))
        self.assertEqual(
            stale, [],
            "ownership_pending.txt lines that no longer apply (remove them): " + ", ".join(stale),
        )

    def test_packaged_commands_and_composed_schema_fields_have_runtime_readers(self):
        self.assertIn("khai/pyproject.toml [khai-op]", self.report.readers["khai.op.cli"]["opsvc"])
        for gear in ("deploy", "pytorch"):
            self.assertTrue(self.report.readers["schema.deploy"][gear], gear)

    def test_no_gear_repo_source_imports_another_gear_package(self):
        self.assertEqual(self.report.cross_gear, [])


if __name__ == "__main__":
    unittest.main()
