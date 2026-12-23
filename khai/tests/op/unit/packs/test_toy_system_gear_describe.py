# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tests/fixtures/toy_gear_system/describe.json`` is the document ``khai-op describe`` publishes
for the fixture's ``gear/`` folder: the second gear of the gear plug-in acceptance test
(``tests/harness/cv/test_cv_gear_plugin_acceptance.py``) is installed from a document an image of
that folder would write. ``test_container.py`` checks the same for ``tests/fixtures/toy_gear``.
"""
import json
import os
from pathlib import Path
from unittest import mock

from khai.core.cv.workflows.declarations import Declarations
from khai.op import container, plugins
from khai.op.plugins import StackPlugin

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "toy_gear_system"
GEAR = "toy_system_gear"


def published() -> dict:
    """``capabilities.gears`` of ``describe()`` with the fixture's folder as the one active
    plug-in's gear root (gear packages installed here stay inactive)."""
    plugin = StackPlugin(name="toy_system", operations=frozenset(), packs_root=None,
                             khai_api={"op": 1, "core": 1},
                         register=lambda tables: None, gear_root=FIXTURE / "gear")
    # the patch exits before the plug-in does, so its teardown reload looks for no stack that left
    with plugins.installed(plugin), mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "toy_system"}):
        plugins.active.cache_clear()  # re-read KHAI_STACK for this block
        return container.describe()["capabilities"]["gears"]


def fixture() -> dict:
    return json.loads((FIXTURE / "describe.json").read_text())["capabilities"]["gears"]


def test_the_fixture_document_is_what_describe_publishes_for_the_gear_folder():
    assert published() == fixture()


def test_the_fixture_declares_a_gear_that_addresses_the_system():
    declared = Declarations.model_validate({"gears": fixture()}).gears[GEAR]

    assert (declared.gear.addresses, declared.gear.workflow) == (["system"], "toy_system_flow")
    assert sorted(declared.components) == ["toy.fitted", "toy.measure"]
