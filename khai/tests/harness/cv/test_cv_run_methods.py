# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Method choices are persistent run input, never mutable runner-wide state."""

from copy import deepcopy
from types import SimpleNamespace

from harness_cv_support import deft_runner

from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas
from khai.core.cv.schema.plan import RUN_DIGEST_FIELDS, run_digest
from khai.core.cv.validation import digest
from khai.harness.cv.methods import merge_stage_settings
from khai.harness.cv.runner.engine.components import ComponentRegistry


def test_resuming_one_run_delivers_its_own_choices_and_does_not_change_another_run(tmp_path):
    registry = ComponentRegistry()
    registry.register(
        SimpleNamespace(
            descriptor=ComponentDescriptor(id="inspect-methods", version="1", kind="test"),
            invoke_with_context=lambda request, context: {"methods": dict(context.methods)},
        ),
        ComponentSchemas({"type": "object"}, {"type": "object"}),
    )
    choices = {"plugin-module": {"name": "custom", "params": {"limit": 8}}}
    graph = {
        "schema_version": 1,
        "methods": deepcopy(choices),
        "steps": [{"id": "inspect", "component": "inspect-methods", "version": "1", "input": {}}],
    }
    with deft_runner(registry, tmp_path) as runner:
        first = runner.create(graph)
    choices["plugin-module"]["params"]["limit"] = 100
    with deft_runner(registry, tmp_path) as resumed:
        assert resumed.resume(first)["status"] == "succeeded"
        assert resumed.result(first, "inspect") == {"methods": graph["methods"]}
        other = resumed.create({key: value for key, value in graph.items() if key != "methods"})
        assert resumed.resume(other)["status"] == "succeeded"
        assert resumed.result(other, "inspect") == {"methods": {}}


def test_stage_method_overrides_merge_only_with_the_same_method():
    base = {"epochs": 3, "methods": {"mining": {"name": "one", "params": {"a": 1, "b": 2}}}}
    same = merge_stage_settings(
        base, {"methods": {"mining": {"name": "one", "params": {"a": 5}}}}
    )
    changed = merge_stage_settings(
        base, {"methods": {"mining": {"name": "two", "params": {"c": 4}}}}
    )
    assert same["methods"]["mining"]["params"] == {"a": 5, "b": 2}
    assert changed == {"epochs": 3, "methods": {"mining": {"name": "two", "params": {"c": 4}}}}
    assert base["methods"]["mining"]["params"] == {"a": 1, "b": 2}


def test_run_methods_are_identifying_without_changing_the_digest_of_legacy_specs():
    spec = {"workflow": "custom", "settings": {}}
    legacy = digest({key: spec.get(key) for key in RUN_DIGEST_FIELDS})
    assert run_digest(spec) == run_digest({**spec, "methods": None}) == legacy
    assert run_digest({**spec, "methods": {"mining": {"name": "custom", "params": {}}}}) != legacy
