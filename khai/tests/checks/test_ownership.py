# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ownership check: no gear repo's source may import another gear repo's package — except
``tao-pytorch``'s ops importing ``khai_data_services.ops``.

Skips when a sibling checkout (``../tao-data-services``, ``../tao-pytorch``,
``../tao-deploy``, ``../tao-automl``) is absent. Runs with the default tier (``khai/tests/checks``)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ownership  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SIBLINGS = {name: ROOT.parent / name for name in ownership.GEAR_REPOS}


def _missing() -> list[str]:
    return [name for name, path in SIBLINGS.items() if not path.is_dir()]


@unittest.skipUnless(not _missing(), f"missing sibling checkout(s): {', '.join(_missing())}")
class OwnershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repos = {"tao-khai": ROOT, **SIBLINGS}
        cls.report = ownership.build_report(repos)

    def test_no_gear_repo_source_imports_another_gear_package(self):
        self.assertEqual(self.report.cross_gear, [])


if __name__ == "__main__":
    unittest.main()
