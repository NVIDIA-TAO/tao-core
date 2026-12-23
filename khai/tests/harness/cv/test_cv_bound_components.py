# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model components come from image declarations, not an engine operation table."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from describe_fixtures import declarations, documents, model_registry, offers

from khai.core.cv.defaults import load
from khai.core.cv.workflows.declarations import ComponentDeclaration, Declarations, installed
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner.compose import default_registry, register_model


def test_an_undeclared_manifest_operation_is_refused_naming_operation_and_model():
    declared = declarations().model_dump()
    for entry in declared["gears"].values():
        entry["components"] = {
            name: spec for name, spec in entry["components"].items()
            if not (spec.get("bound") == "binding" and spec["operation"] == "train")
        }
    models = model_registry()
    model = models.ids()[0]
    with installed(declared):
        registry = default_registry(models)
        with pytest.raises(ValueError) as raised:
            register_model(registry, BindingRequest(model=model), models)
    assert "train" in str(raised.value) and model in str(raised.value)
    assert not registry.registered(f"predict.{model}")


def test_duplicate_bound_operations_name_both_images_even_under_different_component_names():
    spec = declarations().components()["model.train"]
    declared = Declarations.model_validate({
        "gears": {"first-image": {"components": {"a": spec}}, "second-image": {"components": {"b": spec}}}
    })
    with pytest.raises(ValueError, match=r"train.*binding.*first-image and second-image"):
        declared.components()


@pytest.mark.parametrize("bound", ["pack", "task", "other"])
def test_only_binding_and_model_are_bound_modes(bound):
    spec = {**declarations().components()["model.train"], "bound": bound}
    with pytest.raises(ValueError):
        ComponentDeclaration.parse(spec)


def test_a_bound_declaration_needs_an_operation():
    spec = {**declarations().components()["model.train"], "operation": None}
    with pytest.raises(ValueError, match="needs an operation"):
        ComponentDeclaration.parse(spec)


def test_expanded_bound_jobs_route_to_the_declaring_image():
    site = offers()
    model = next(iter(documents()["pytorch"]["capabilities"]["catalog"]))
    for operation, image, pack, component in [
        ("train", "pytorch", model, f"train.{model}"),
        ("analyze", "data_services", "", model_registry().get(model).analyzer),
    ]:
        job = {
            "operation": operation,
            "payload": {"model": model, "pack": pack, "options": {"component": component}},
        }
        assert site.image_for(job) == image


@pytest.mark.parametrize(("step", "component", "expected_method", "image"), [
    ("checkpoint_measure", "checkpoint.measure", "local_gpu", "pytorch"),
    ("check_deployment", "student.check-deployment", "trt_latency", "deploy"),
])
def test_both_guard_branches_route_under_shipped_defaults(step, component, expected_method, image):
    site = offers()
    with installed(site.declarations()):
        branches = declarations().step_types()[step][1]["build"]
        registry = default_registry(model_registry())
        operations = Mock(defaults=load(), methods=site.methods())
        operations.run.return_value.document.return_value = {"schema_version": 1, "holds": False}
        context = SimpleNamespace(operations=operations, artifacts=Mock(references=lambda _: ()))
        ref = {"uri": "file:///objects/checkpoint", "sha256": "a" * 64, "schema": "checkpoint"}
        hardware = {
            "gpu": "NVIDIA A100", "compute_capability": "8.0", "memory_mb": 81920,
            "driver": "615", "cuda": "13", "tensorrt": "10", "arch": "x86_64", "platform": "discrete",
        }
        compiled = {
            "schema_version": 1, "checkpoint": ref, "precision": "fp16", "hardware": hardware,
            "engines": [{"graph": "vision", "engine": ref, "metadata": ref}], "provenance": {},
        }
        assert len(branches) == 2
        for branch in branches:
            assert branch["component"] == component
            request = dict(branch["request"])
            request.update(model="m", deployment={"device": "local", "runtime": "trt"},
                           guards=[{"task": "system", "metric": "latency_ms", "max": 12}]
                           if request["guards"]
                           else [])
            if "compiled" in request:
                request["compiled"] = compiled
            else:
                request.update(checkpoint=ref, dataset=ref, dataset_role="proxy", pack="m", config={})
            registry.invoke(component, request, context)
            job = operations.run.call_args.args[0]
            assert job.payload["options"]["methods"]["measure"]["name"] == expected_method
            assert site.image_for({"payload": job.payload}) == image
