# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gear session's model files, prepared from the catalog's sources before the session stages its data.

With stores, the base weights of the variant the session runs (``sources.weights``) are ensured in the
models store and their folder set at the entry's ``config`` key, unless the configuration already names
one; a ``{source, file?}`` checkpoint is ensured and copied into the artifact store. When the plan can
generate (``sdg_detector``), the person detector of its synthetic method (a ``{source, file?}``: NVIDIA
TAO PeopleNet on NGC) is ensured too and its file's path replaces it in the method's params, which the
Job sees under the containers' models root.
"""

from collections.abc import Callable, Mapping
from typing import Any

from khai.core.cv.config.tuning import as_config
from khai.core.cv.defaults import with_methods
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Method, Module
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
    weights = weight_source(context.host(job["binding"]), job.get("config")) if context.stores else None
    checkpoint = job.get("checkpoint")
    from_source = isinstance(checkpoint, Mapping) and "source" in checkpoint
    detector = sdg_detector(context, job)
    if weights is None and not from_source and detector is None:
        return dict(job), {}
    if context.stores is None or store is None:
        fail(
            ErrorCode.MODEL_SOURCE_MISSING,
            "The plan needs model files from their catalog sources (its teacher's, or the person detector"
            " of its synthetic method), but the site declares no stores or this process has no"
            " model-source providers",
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
    if detector is not None:
        path = ensure(detector["source"]).file(detector.get("file"))
        synthetic = job["methods"][Module.SYNTHETIC.value]
        params = {**(synthetic.get("params") or {}), "detector": str(path)}
        job["methods"] = {**job["methods"], Module.SYNTHETIC.value: {**synthetic, "params": params}}
    return job, prepared


def sdg_detector(context: CvContext, job: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The catalog source (``{source, file?}``) of the person detector the job's generate steps need: its
    synthetic method is ``zimage_t2i_v2`` with a generator and a verifier (``pin_sdg``: what lets a round
    generate) and a detector not yet a file path; None otherwise."""
    methods = job.get("methods")
    if not isinstance(methods, Mapping) or Module.SYNTHETIC.value not in methods:
        return None
    synthetic = with_methods(context.defaults, methods)["methods"][Module.SYNTHETIC.value]
    params = synthetic.get(synthetic["default"]) or {}
    generates = params.get("generator") and params.get("verifier")
    if synthetic["default"] != Method.ZIMAGE_T2I_V2 or not generates:
        return None
    detector = params.get("detector")
    return detector if isinstance(detector, Mapping) else None
