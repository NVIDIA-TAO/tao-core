# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gear session's model files, prepared from the catalog's sources before the session stages its data.

With stores, the base weights of the variant the session runs (``sources.weights``) are ensured in the
models store and their folder set at the entry's ``config`` key, unless the configuration already names
one; a ``{source, file?}`` checkpoint is ensured and copied into the artifact store.
"""

from collections.abc import Callable, Mapping
from typing import Any

from khai.core.cv.config.tuning import as_config
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.bindings import weight_source
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import merged

Report = Callable[[str, int, int | None], None]


def prepare_models(
    context: CvContext,
    store: Any,
    providers: WorkspaceProviders,
    job: Mapping[str, Any],
    report: Report,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The job with its model files prepared in the site's models ``store`` (khai.integrations
    ``ModelFiles``: ``ensure(uri, report)``) and a summary for the session record (empty when it needs
    none); ``model_source_missing`` when it needs files but the site has no stores or providers."""
    weights = (
        weight_source(context.host(job["binding"]), job.get("config"))
        if context.stores and job.get("binding")
        else None
    )
    checkpoint = job.get("checkpoint")
    from_source = isinstance(checkpoint, Mapping) and "source" in checkpoint
    if weights is None and not from_source:
        return dict(job), {}
    if context.stores is None or store is None:
        fail(
            ErrorCode.MODEL_SOURCE_MISSING,
            "The candidate needs model files from its catalog sources, but the site declares no stores"
            " or this process has no model-source providers",
        )
    job, models = dict(job), {}
    prepared: dict[str, Any] = {"models": models}

    def ensure(uri: str) -> Any:
        release = store.ensure(uri, report)
        models[uri] = {"pinned": release.pinned, "folder": str(release.folder)}
        return release

    if weights is not None:
        uri, key = weights
        job["config"] = merged(job.get("config") or {}, as_config({key: str(ensure(uri).folder)}))
    if from_source:
        path = ensure(checkpoint["source"]).file(checkpoint.get("file"))
        prepared["checkpoint"] = providers.artifacts.put_file(path, ArtifactSchema.CHECKPOINT)
        job["checkpoint"] = prepared["checkpoint"]
    return job, prepared
