# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear declarations of the described images' fixtures (``cv/fixtures/describe/``): the join of
every fixture's ``capabilities.gears`` — what ``Offers.declarations()`` reports for the configured
site — for the suites that install declarations without a gear package (the same path the host's
``Offers`` documents take)."""

import json
from functools import lru_cache
from pathlib import Path

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.workflows.declarations import Declarations
from khai.harness.cv.context import CvContext
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.registries.workflows import default_workflows

DESCRIBE = Path(__file__).resolve().parent / "cv" / "fixtures" / "describe"
IMAGES = ("pytorch", "data_services", "deploy", "automl")


@lru_cache(maxsize=1)
def documents() -> dict[str, dict]:
    """Every describe fixture's document by image key."""
    return {
        name: json.loads((DESCRIBE / f"{name}.json").read_text()) for name in IMAGES
    }


@lru_cache(maxsize=1)
def declarations() -> Declarations:
    """The joined ``capabilities.gears`` of the four describe fixtures as a ``Declarations``: what
    ``Offers.declarations()`` gives (each image describes only its own repo's declarations; a name
    two fixtures declare is refused ``duplicate_declaration``)."""
    return offers().declarations()


@lru_cache(maxsize=1)
def offers() -> Offers:
    """The four describe fixtures as one ``Offers`` — the host's joined view of the configured
    images, built without a gear package (``capabilities.catalog``, ``configurations`` and
    ``methods`` included)."""
    return Offers.from_documents(documents(), ImageRouting("pytorch", IMAGES, {}))


@lru_cache(maxsize=1)
def methods() -> dict[str, dict]:
    """The joined ``capabilities.methods`` of the describe fixtures — what ``Offers.methods()``
    reports (``{"<module>.<method>": {"operation", "schema", "defaults"}}``)."""
    return offers().methods()


SYNTHETIC = DESCRIBE / "synthetic"
SYNTHETIC_IMAGES = ("model", "deploy")


def synthetic_documents() -> dict[str, dict]:
    """The hand-written describe documents of ``describe/synthetic/`` (one model-stack-like image
    and one deploy-like image), by image key — fresh copies, free to tamper with."""
    return {
        name: json.loads((SYNTHETIC / f"{name}.json").read_text())
        for name in SYNTHETIC_IMAGES
    }


def synthetic_offers(**capabilities: list[str]) -> Offers:
    """The synthetic documents as one ``Offers`` (model first). ``capabilities``: per image, the
    capability keys to drop — ``{"model": ["scoring"]}`` is a site no model image scores on."""
    documents = synthetic_documents()
    for image, keys in capabilities.items():
        for key in keys:
            documents[image]["capabilities"].pop(key, None)
    return Offers.from_documents(documents, ImageRouting("model", SYNTHETIC_IMAGES, {}))


@lru_cache(maxsize=1)
def model_registry() -> ModelRegistry:
    """The ``ModelRegistry`` the describe fixtures' catalog and configurations give — the offers
    path of ``catalog_specs``, for the suites that bind a real model with no gear package."""
    return ModelRegistry(catalog_specs(offers=offers()), defaults=load_defaults())


SYNTHETIC_MODEL = "toy.model"
SYNTHETIC_TASK = "toy.detection.v1"
SYNTHETIC_METRIC = "toy_ap"
SYNTHETIC_SYSTEM_METRIC = "toy_latency_ms"
SYNTHETIC_BINDINGS = (
    {"id": "toy", "model": SYNTHETIC_MODEL,
     "checkpoint": {"uri": "s3://ckpt/toy.pt", "sha256": "c" * 64, "schema": "model-checkpoint"}},
)


def synthetic_declarations() -> Declarations:
    """The joined ``capabilities.gears`` of the synthetic documents — install it
    (``install_declarations``) for a suite whose requests name the toy gear's workflow."""
    return synthetic_offers().declarations()


def synthetic_context(documents: dict[str, dict] | None = None,
                      **capabilities: list[str]) -> CvContext:
    """A ``CvContext`` over the synthetic documents — the construction ``site()`` uses, with
    ``synthetic_offers`` for the offers and the synthetic catalog's one binding. ``documents``:
    a suite's own (tampered) copies of the synthetic documents; ``capabilities``: per image,
    capability keys stripped (``{"model": ["scoring"]}``)."""
    defaults = load_defaults()
    docs = documents if documents is not None else synthetic_documents()
    for image, keys in capabilities.items():
        for key in keys:
            docs[image]["capabilities"].pop(key, None)
    offers = Offers.from_documents(docs, ImageRouting("model", tuple(docs), {}))
    tasks = TaskRegistry(offers=offers)
    models = ModelRegistry(catalog_specs(offers=offers), defaults=defaults, tasks=tasks)
    catalog = BindingCatalog(models, [dict(binding) for binding in SYNTHETIC_BINDINGS],
                             defaults=defaults)
    return CvContext(catalog, tasks=tasks, defaults=defaults, offers=offers,
                     workflows=default_workflows(offers))
