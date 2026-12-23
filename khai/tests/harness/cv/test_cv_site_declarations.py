# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a site's offers say about its gear declarations, and what ``load_site`` installs from
them. "No declarations" has two meanings: a configured image has no describe document yet (the
site's gears are unknown: what the process holds stays), or every image is described and none
declares a gear (the site has no gear: the process holds none either). The documents are the toy
fixtures (``toy_site_support``): an image with a model and no gear, and the toy gear's image.
"""

import json
from pathlib import Path

import pytest
from toy_site_support import MODELS, TOY

from khai.core.cv.workflows.declarations import Declarations, declarations
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.harness.cv.loop.session import load_site
from khai.harness.cv.offers import ImageRouting, Offers

BOTH = (MODELS.key, TOY.key)
TOY_GEAR = "toy_gear"
MODEL_DECLARATIONS = Declarations.model_validate({"gears": MODELS.document()["capabilities"]["gears"]})
DECLARED_KEYS = sorted([*MODEL_DECLARATIONS.gears, TOY_GEAR])


def offers_of(*described: str) -> Offers:
    """A site that configures the model image and the toy gear's, with a describe document for
    the ``described`` ones."""
    images = {image.key: image for image in (MODELS, TOY)}
    documents = {key: images[key].document() for key in described}
    return Offers.from_documents(documents, ImageRouting(MODELS.key, BOTH))


def gearless() -> Offers:
    """A site that configures the model image alone, with its describe document."""
    routing = ImageRouting(MODELS.key, (MODELS.key,))
    return Offers.from_documents({MODELS.key: MODELS.document()}, routing)


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """A site file with no binding."""
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"bindings": []}))
    return path


@pytest.fixture
def toy_installed():
    """The toy gear's declarations installed, as a site that offered the toy gear left them."""
    with install_declarations(offers_of(*BOTH).declarations()):
        yield


def test_the_declarations_are_the_described_images_gears():
    assert sorted(offers_of(*BOTH).declarations().gears) == DECLARED_KEYS


def test_the_declarations_are_unknown_while_a_configured_image_has_no_document():
    assert offers_of(MODELS.key).declarations() is None


def test_a_site_without_a_gear_keeps_its_model_operation_declarations():
    assert gearless().declarations() == MODEL_DECLARATIONS


def test_loading_a_site_without_a_gear_keeps_only_its_model_operation_declarations(site, toy_installed):
    context = load_site(site, offers=gearless())

    assert (declarations(), context.workflows.ids()) == (MODEL_DECLARATIONS, [])


def test_loading_a_site_with_an_undescribed_image_keeps_what_is_installed(site, toy_installed):
    context = load_site(site, offers=offers_of(MODELS.key))

    assert sorted(declarations().gears) == DECLARED_KEYS
    assert "toy_flow" in context.workflows.ids()


def test_loading_a_site_installs_its_gears_declarations(site):
    with install_declarations(Declarations()):
        context = load_site(site, offers=offers_of(*BOTH))

        assert sorted(declarations().gears) == DECLARED_KEYS
        assert "toy_flow" in context.workflows.ids()
