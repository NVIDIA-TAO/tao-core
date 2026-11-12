# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear packages' steps against the catalog and the merged tables (needs every khai.gears EP)."""
import importlib.metadata
from types import SimpleNamespace

import pytest

from khai.core.cv.vocab import ErrorCode
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.errors import KhaiError
from khai.harness.cv.runner import gears


def test_each_packages_steps_are_the_core_step_types_of_that_gear():
    catalog = catalog_steps()
    for gear_name, packages in gears.gears_by_name().items():
        expected = {
            name
            for name, step_type in catalog.items()
            if (str(step_type.gear) if step_type.gear else None)
            == (gear_name.value if gear_name else None)
        }
        assert {name for pkg in packages for name in pkg.STEPS} == expected, gear_name
    assert set(catalog) == set(gears.steps())

def test_entry_points_list_and_load_the_gear_packages():
    eps = {e.name: e for e in importlib.metadata.entry_points(group=gears.ENTRY_POINT_GROUP)}
    assert {"data_gear", "model_gear"} <= set(eps)
    loaded = {p.__name__ for p in gears.packages()}
    assert {"khai_data_services.gear", "khai_pytorch.gear"} <= loaded

def test_a_step_type_without_a_builder_is_not_built(monkeypatch):
    monkeypatch.delitem(gears.steps(), "mine")
    with pytest.raises(KhaiError) as raised:
        gears.builder("mine")(object(), "i1_mine", {})
    assert raised.value.code == ErrorCode.NOT_IMPLEMENTED
    assert "mine" in str(raised.value)

def test_every_catalog_step_type_has_a_builder_in_at_most_one_package():
    seen = {}
    for pkg in gears.packages():
        for name in pkg.STEPS:
            assert name not in seen, f"{name} in {seen[name]} and {pkg.__name__}"
            seen[name] = pkg.__name__
    # calling a builder tells a real one from a not_built stub
    not_built = {
        name for name in catalog_steps()
        if _fails_not_implemented(gears.builder(name))
    }
    assert not_built == {"augment", "auto_label", "fit", "generate", "measure_students", "verify"}


def _fails_not_implemented(fn):
    try:
        fn(SimpleNamespace(slots={}), "i", {})
    except KhaiError as e:
        return e.code == ErrorCode.NOT_IMPLEMENTED
    except Exception:
        return False
    return False
