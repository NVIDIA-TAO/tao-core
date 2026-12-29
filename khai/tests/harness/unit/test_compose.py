# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow that KHAI composes when a user only wants synthetic images."""

import pytest

from khai.core.errors import ValidationError
from khai.harness.cv.planner.compose import compose
from khai.harness.cv.registries.workflows import load_workflow

SHOES = "shoe color=grey"


def test_images_are_one_step_that_reads_no_evaluation():
    workflow = load_workflow(compose({"generate": [SHOES]}))
    assert workflow.steps() == ({"step": "make_images", "id": "images", "groups": [SHOES]},)
    assert (workflow.title, workflow.dataset_roles) == ("Image generation (composed)", ("proxy",))
    assert workflow.description == f"Round: make synthetic images of {SHOES}."
    assert workflow.profile().delivers == ("generated_images",)
    assert (workflow.operations, workflow.profile().requires) == ((), ())


def test_a_field_that_asks_for_nothing_does_not_matter():
    nothing = {"evaluate": False, "train": "none", "mine": False, "keep": "trained"}
    assert compose({"generate": [SHOES], **nothing})["round"] == compose({"generate": [SHOES]})["round"]


@pytest.mark.parametrize(
    "more", [{"evaluate": True}, {"analyze": True}, {"mine": True}, {"train": "training", "epochs": 2}]
)
def test_images_are_never_made_together_with_other_steps(more):
    with pytest.raises(ValidationError) as error:
        compose({"generate": [SHOES], **more})
    [issue] = error.value.info.details["issues"]
    assert issue.startswith(f"workflow/intent/generate: not together with {', '.join(more)}")


@pytest.mark.parametrize("groups", [[], [SHOES, SHOES], SHOES], ids=["none", "one twice", "no list"])
def test_the_groups_are_a_list_of_different_names(groups):
    with pytest.raises(ValidationError):
        compose({"generate": groups})
