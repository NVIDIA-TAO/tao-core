# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``read_source`` (``khai.op.source``): the engine's source read — ``khai`` and the active
stacks' modules only, refused otherwise, capped at ``MAX_SOURCE_BYTES``."""

import pytest

from khai.core.errors import ValidationError
from khai.op.plugins import StackPlugin, installed
from khai.op.source import MAX_SOURCE_BYTES, read_source

BIG = "big_source_pkg"


def _register(_tables):
    return None


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / BIG
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "small.py").write_text("X = 1\n")
    (root / "big.py").write_text("# " + "x" * MAX_SOURCE_BYTES + "\nX = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    plugin = StackPlugin(
        name="fake", operations=frozenset(), packs_root=None,
        register=_register, packs_package=BIG,
        khai_api={"op": 1, "core": 1},
    )
    with installed(plugin):
        yield


def test_the_image_reads_khai_and_its_stacks_modules(package):
    own = read_source({"module": f"{BIG}.small"})
    assert (own["module"], own["path"], own["source"]) == (f"{BIG}.small", "small.py", "X = 1\n")
    assert isinstance(own["versions"], dict)
    khai = read_source({"module": "khai.core.cv.vocab"})
    assert khai["path"] == "core/cv/vocab.py"
    assert "ErrorCode" in khai["source"]


def test_a_module_outside_khai_and_the_stacks_is_refused(package):
    for module in ("os", "json.decoder", f"{BIG}.nothere", "with-dash.x", ""):
        with pytest.raises(ValidationError, match="module"):
            read_source({"module": module})


def test_a_source_over_the_cap_is_refused(package):
    with pytest.raises(ValidationError, match="cap"):
        read_source({"module": f"{BIG}.big"})
