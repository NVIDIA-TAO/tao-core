# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Job of an operation component that an image declares runs in that image
(``Offers.image_for``): two gears may each declare a component of the same operation, and the
operation alone cannot tell their Jobs apart. The documents are the toy fixtures
(``toy_site_support``); here both toy gears' components are ``profile`` Jobs. The golden routing
of the shipped images' documents is ``test_cv_offers.GoldenRoutingTests``.
"""

from collections.abc import Mapping
from typing import Any

import pytest
from toy_site_support import MODEL, MODELS, TOY, TOY_SYSTEM

from khai.core.errors import ValidationError
from khai.harness.cv.offers import ImageRouting, Offers

SHARED = "profile"  # the operation both toy gears' components run as
COUNT, MEASURE = "toy.count", "toy.measure"
ORDER = (MODELS.key, TOY.key, TOY_SYSTEM.key)


def system_document() -> dict[str, Any]:
    """The toy system gear's document with its component declared as a ``SHARED`` Job, which its
    image offers."""
    document = TOY_SYSTEM.document()
    document["operations"][SHARED] = 1
    document["capabilities"]["gears"]["toy_system_gear"]["components"][MEASURE]["operation"] = SHARED
    return document


def offers(routing: ImageRouting) -> Offers:
    """The model image and both toy gears' images, each described."""
    documents = {MODELS.key: MODELS.document(), TOY.key: TOY.document(), TOY_SYSTEM.key: system_document()}
    return Offers.from_documents(documents, routing)


def job(component: str, **payload: Any) -> dict[str, Any]:
    """A ``SHARED`` Job of ``component``; ``payload``: more of its PackJob (``model``, ``pack``)."""
    return {"operation": SHARED, "payload": {"options": {"component": component}, **payload}}


def routed(routing: ImageRouting) -> Mapping[str, str]:
    """The image each toy component's Job runs in under ``routing``."""
    site = offers(routing)
    return {component: site.image_for(job(component)) for component in (COUNT, MEASURE)}


EACH_IN_ITS_DECLARER = {COUNT: TOY.key, MEASURE: TOY_SYSTEM.key}


def test_each_gears_component_runs_in_the_image_that_declares_it():
    assert routed(ImageRouting(MODELS.key, ORDER)) == EACH_IN_ITS_DECLARER


@pytest.mark.parametrize("default_image", [TOY.key, TOY_SYSTEM.key])
def test_the_default_image_does_not_move_a_declared_components_job(default_image):
    assert routed(ImageRouting(default_image, ORDER)) == EACH_IN_ITS_DECLARER


@pytest.mark.parametrize("order", [ORDER, ORDER[::-1]])
def test_the_image_order_does_not_move_a_declared_components_job(order):
    assert routed(ImageRouting(MODELS.key, order)) == EACH_IN_ITS_DECLARER


@pytest.mark.parametrize("override", [TOY.key, TOY_SYSTEM.key])
def test_an_operation_override_does_not_move_a_declared_components_job(override):
    assert routed(ImageRouting(MODELS.key, ORDER, {SHARED: override})) == EACH_IN_ITS_DECLARER


def test_a_component_no_image_declares_is_routed_by_its_operation():
    """An undeclared component runs wherever the operation does: the override, else the first
    image that offers it."""
    plain = offers(ImageRouting(MODELS.key, ORDER))
    overridden = offers(ImageRouting(MODELS.key, ORDER, {SHARED: TOY_SYSTEM.key}))

    assert plain.image_for(job("not.declared")) == TOY.key
    assert overridden.image_for(job("not.declared")) == TOY_SYSTEM.key


def test_a_job_bound_to_a_model_is_routed_by_its_model():
    """A Job on an image's built-in pack needs the image that has the model, whatever component
    it names: here no image has both the model and the operation."""
    bound = job(COUNT, model=MODEL, pack=MODEL)

    with pytest.raises(ValidationError) as refused:
        offers(ImageRouting(MODELS.key, ORDER)).image_for(bound)

    assert refused.value.code == "no_image_for_operation"
    assert sorted(refused.value.info.details["offers"]) == sorted(ORDER)  # every image was asked
    assert "declarer" not in refused.value.info.details


def test_a_declarer_that_does_not_offer_the_operation_is_refused_naming_it():
    """The component's image is the only one asked: another image that offers the operation
    does not run a component it never declared."""
    documents = {TOY.key: TOY.document(), TOY_SYSTEM.key: system_document()}
    del documents[TOY_SYSTEM.key]["operations"][SHARED]
    site = Offers.from_documents(documents, ImageRouting(TOY.key, (TOY.key, TOY_SYSTEM.key)))

    with pytest.raises(ValidationError) as refused:
        site.image_for(job(MEASURE))

    details = refused.value.info.details
    assert refused.value.code == "no_image_for_operation"
    assert (details["component"], details["declarer"]) == (MEASURE, TOY_SYSTEM.key)
    assert sorted(details["offers"]) == [TOY_SYSTEM.key]
    assert f"component {MEASURE!r} runs only in image {TOY_SYSTEM.key}" in refused.value.message
