# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Core publishes catalog data without loading policy or consumer dependencies."""

import subprocess
import sys


def test_catalog_resources_are_accessible_without_loading_libraries():
    """Consumers can locate YAML resources without YAML, schemas, config or a registry import."""
    script = """
import importlib.abc
from importlib.resources import files
import sys
from pathlib import Path
from unittest.mock import patch
class RejectLoaders(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('khai.core.cv.config', 'khai.core.cv.schema', 'khai.core.cv.workflows')):
            raise AssertionError(fullname)
        parts = fullname.split('.')
        top2 = '.'.join(parts[:2])
        if parts[0] in {'yaml', 'pydantic', 'torch'} or top2 in {'khai.op', 'khai.harness'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectLoaders())
with patch.object(Path, 'read_text', side_effect=AssertionError('Import must not read data')):
    import khai.core.cv.catalog
root = files('khai.core.cv.catalog')
assert not root.joinpath('tasks').is_dir()  # task profiles are the declaring gear's package data
assert not root.joinpath('models').is_dir()
assert sorted(p.name for p in root.iterdir() if p.name.endswith('.py')) == ['__init__.py', 'reader.py']
assert 'khai.core.cv.catalog.reader' not in sys.modules
assert not hasattr(khai.core.cv.catalog, 'model_metadata')
assert not hasattr(khai.core.cv.catalog, 'task_profiles')
"""
    subprocess.run([sys.executable, "-c", script], check=True)
