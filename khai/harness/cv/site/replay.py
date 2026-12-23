# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registered-execution replay adapter: one locked evaluation turn, rerun blind.

``RegisteredReplay`` is trusted host configuration, mounted on an already-configured
``ExecutionSite`` (its warm projects are never opened or released here). A call runs the
study trial's exact approved request — the code bundle's staged document, the held
``features.json``, CPU resources — as one fresh ``run_code`` Job on a ``Stage.RUN`` scope
(never a sealed grant), checks the Job's own publication word for word, and returns the
terminal report with which Job ran it. Nothing is scored here; labels and approvals are
never read or forwarded.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.cv.container import Stage
from khai.core.cv.schema.code import check_variants
from khai.core.cv.validation import digest
from khai.core.cv.vocab import ArtifactSchema, Operation
from khai.core.cv.workflows.engine import RUN_CODE_COMPONENT
from khai.core.errors import ValidationError
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.job_client import (
    Job,
    OperationScope,
    Submission,
    job_id,
    job_placements,
    job_timings,
)
from khai.harness.cv.runner.operations import (
    Target,
    code_result,
    component_payload,
    failure,
)

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_SHA = re.compile(r"[0-9a-f]{64}")
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
_BUNDLE = ArtifactSchema.CODE_BUNDLE.value
_WORKSPACE = ArtifactSchema.CODE_FILES.value
_FEATURES = ArtifactSchema.DATASET_FILE.value
_FEATURES_NAME = "features.json"


def _digest(value: Any, where: str) -> str:
    """A lowercase sha256 ``value`` or ``invalid_arguments``."""
    if not (isinstance(value, str) and _SHA.fullmatch(value)):
        raise ValidationError("invalid_arguments", f"{where} is a sha256 digest")
    return value


def _reference(value: Any, schema: str, where: str) -> str:
    """``value`` as exactly ``{sha256, schema}`` — a digest never a URI — or
    ``invalid_arguments``; the digest it names."""
    if not (
        isinstance(value, Mapping)
        and set(value) == {"sha256", "schema"}
        and value["schema"] == schema
    ):
        raise ValidationError(
            "invalid_arguments", f"{where} is exactly a {schema} digest reference"
        )
    return _digest(value["sha256"], where)


@dataclass(frozen=True)
class RegisteredReplay:
    """A pinned blind replay of one locked ``run_code`` turn on ``site``.

    ``plan_id``/``revision`` scope its Jobs, ``bundle_dir`` holds the approved bundle
    documents by digest (``<sha256>.json``), ``image`` is the image digest the lock ran
    under (``sha256:<digest>`` — the site's pinned reference for the Job's image key must
    end in it) and ``control`` carries the run's cancellation.
    """

    site: "ExecutionSite"
    plan_id: str
    revision: int
    bundle_dir: Path
    image: str
    control: Any = None

    def __post_init__(self) -> None:
        if not (isinstance(self.image, str) and _IMAGE.fullmatch(self.image)):
            raise ValidationError(
                "invalid_arguments", "image is a pinned digest: sha256:<64 hex>"
            )

    def read_artifact(self, sha: str, limit: int) -> bytes:
        """At most ``limit`` bytes of the held dataset file ``sha`` names — the store's own
        verified path, never a worker-supplied URI."""
        _digest(sha, "sha")
        if not (type(limit) is int and limit >= 0):
            raise ValidationError(
                "invalid_arguments", "limit is a nonnegative integer"
            )
        providers = self.site.providers
        cache = providers.artifacts
        reference = cache.held(sha, _FEATURES)
        if reference is None:
            raise failure("The evaluation set is not a held artifact")
        with cache.path(reference).open("rb") as stream:
            return stream.read(limit)

    def __call__(self, lock_digest: str, request: dict) -> dict:
        """Run the locked request once, fresh, and return its verified report.

        ``request`` is exactly ``{schema_version: 1, bundle: {sha256, schema}, input:
        {features.json: {sha256, schema}}, resources: {gpu: 0, time_s}}`` plus at most one
        ``variants`` settings object — ``invalid_arguments`` for anything else. The bundle
        is materialized from ``bundle_dir`` and checked by digest; a Job this lock already
        submitted or whose folder exists is never rerun. ``op_failed`` when the pinned
        image, the staged inputs or the Job's own publication disagree."""
        return self._execute(lock_digest, request, recover=False)

    def recover(self, lock_digest: str, request: dict) -> dict:
        """The lock's verified report from its Job's collected outcome alone — read-only: no Job
        submits, re-attaches or runs, a host that crashed between collection and receipt picks up
        where it stopped. ``op_failed`` when no verified collected outcome exists for the lock."""
        return self._execute(lock_digest, request, recover=True)

    def _execute(self, lock_digest: str, request: dict, recover: bool) -> dict:
        """The fresh run (``__call__``) or the collected-outcome read (``recover``) of the lock's
        one Job — every request, staging, image and publication check identical."""
        _digest(lock_digest, "lock_digest")
        providers = self.site.providers
        client = self.site.client(providers)
        cache = providers.artifacts
        resolved, bundle_sha, features_sha = self._resolve(request, cache)
        scope = OperationScope(
            self.plan_id,
            self.revision,
            f"replay-{digest({'replay': lock_digest})}",
            Stage.RUN,
        )
        submission = Submission(scope, "blind-replay", control=self.control)
        payload = component_payload(
            Target(Operation.RUN_CODE.value), resolved, RUN_CODE_COMPONENT
        )
        job = Job(
            payload,
            shallow=(resolved["bundle"], resolved["input"][_FEATURES_NAME]),
            timeout_s=resolved["resources"]["time_s"],
        )
        wire, staged = client.request(submission, job)
        if wire["stage"] != Stage.RUN.value or wire["payload"].get("sealed_grant"):
            raise failure("a replay never runs a sealed stage")
        image_key = self.site.image_for(wire)
        pinned = self.site.execution.images.get(image_key)
        if not (isinstance(pinned, str) and pinned.endswith("@" + self.image)):
            raise failure(
                "the replay's image is not the locked one", image=pinned
            )
        if set(staged) != {bundle_sha, features_sha}:
            raise failure("a replay stages exactly its bundle and features")
        # resolve features locally before the run: a remote fetch during staging never
        # silently rewrites what was locked
        cache.path(resolved["input"][_FEATURES_NAME])
        if recover:
            outcome = client.collected(wire)
            if outcome is None:
                raise failure("No verified collected outcome for this replay")
        else:
            if client.jobs(scope.run_id, submission.step_id):
                raise failure("the locked replay already submitted its Job")
            if self.site.folder(wire).exists():
                raise failure("the replay's Job folder is not fresh")
            outcome = client.run(submission, job)
        report = code_result(outcome.document(client.cache), resolved, client.cache)
        self._check_report(report, outcome, resolved, client.cache)
        report["worker_job"] = {
            "plan_id": self.plan_id,
            "revision": self.revision,
            "run_id": scope.run_id,
            "job_id": job_id(wire),
            "project_id": wire["project_id"],
        }
        timing = job_timings(client.work, scope.run_id).get(submission.step_id)
        placement = job_placements(client.work, scope.run_id).get(submission.step_id)
        if timing is not None:
            report["worker_job"]["timing"] = timing
        if placement is not None:
            report["worker_job"]["placement"] = placement
        return report

    def _resolve(self, request: Any, cache: Any) -> tuple[dict[str, Any], str, str]:
        """The exact request the Job runs, every artifact named by the store's own held
        references — ``(resolved, bundle_sha, features_sha)``."""
        if not (
            isinstance(request, Mapping)
            and type(request.get("schema_version")) is int
            and request["schema_version"] == 1
            and set(request) <= {"schema_version", "bundle", "input", "resources", "variants"}
        ):
            raise ValidationError(
                "invalid_arguments", "a replay request is schema_version 1"
            )
        bundle_sha = _reference(request.get("bundle"), _BUNDLE, "bundle")
        inputs = request.get("input")
        if not (isinstance(inputs, Mapping) and set(inputs) == {_FEATURES_NAME}):
            raise ValidationError(
                "invalid_arguments", "a replay's input is exactly features.json"
            )
        features_sha = _reference(inputs[_FEATURES_NAME], _FEATURES, "input.features.json")
        resources = request.get("resources")
        if not (
            isinstance(resources, Mapping)
            and set(resources) == {"gpu", "time_s"}
            and type(resources["gpu"]) is int
            and resources["gpu"] == 0
            and type(resources["time_s"]) is int
            and resources["time_s"] > 0
        ):
            raise ValidationError(
                "invalid_arguments", "a replay's resources are {gpu: 0, time_s: int>0}"
            )
        variants = None
        if "variants" in request:
            variants = request["variants"]
            if not isinstance(variants, list) or len(variants) != 1:
                raise ValidationError(
                    "invalid_arguments", "a replay runs at most one turn's settings"
                )
            try:
                variants = check_variants(variants)
            except ValueError as error:
                raise ValidationError("invalid_arguments", str(error)) from None
        path = self.bundle_dir / f"{bundle_sha}.json"
        if not path.is_file():
            raise ValidationError(
                "invalid_arguments", "the locked bundle is not on disk"
            )
        bundle = cache.put_file(path, _BUNDLE)
        if bundle["sha256"] != bundle_sha:
            raise ValidationError(
                "invalid_arguments", "the locked bundle's bytes do not match its digest"
            )
        features = cache.held(features_sha, _FEATURES)
        if features is None:
            raise ValidationError(
                "invalid_arguments", "the locked features are not a held artifact"
            )
        resolved = {
            "schema_version": 1,
            "bundle": bundle,
            "input": {_FEATURES_NAME: features},
            "resources": {"gpu": 0, "time_s": resources["time_s"]},
            **({"variants": variants} if variants is not None else {}),
        }
        return resolved, bundle_sha, features_sha

    def _check_report(
        self, report: dict, outcome: Any, resolved: Mapping, cache: Any
    ) -> None:
        """The report is this Job's own word: the pinned image, the workspace and
        predictions files among the Job's published outputs, and the workspace manifest
        agreeing on bundle, files and execution (URIs never trusted)."""
        published = {ref["sha256"] for ref in outcome.files.values()}
        execution = report.get("execution")
        if not (
            isinstance(execution, Mapping)
            and execution.get("image") == self.image
            and report.get("purpose") == "analysis"
            and "session_id" not in report
        ):
            raise failure("the replay's report is no analysis run under the locked image")
        workspace = report.get("workspace")
        files = report.get("files")
        name = (
            "variant-0/predictions.json"
            if resolved.get("variants") is not None
            else "predictions.json"
        )
        predictions = files.get(name) if isinstance(files, Mapping) else None
        if not (
            is_reference(workspace)
            and workspace["schema"] == _WORKSPACE
            and workspace["sha256"] in published
            and is_reference(predictions)
            and predictions["schema"] == _FEATURES
            and predictions["sha256"] in published
        ):
            raise failure("the replay's report names files its Job did not publish")
        manifest = cache.read_json(workspace)
        manifest_files = manifest.get("files") if isinstance(manifest, Mapping) else None
        manifest_file = manifest_files.get(name) if isinstance(manifest_files, Mapping) else None
        if not (
            isinstance(manifest, Mapping)
            and manifest.get("schema") == _WORKSPACE
            and manifest.get("bundle") == resolved["bundle"]["sha256"]
            and manifest.get("purpose") == "analysis"
            and "session_id" not in manifest
            and manifest.get("execution") == execution
            and isinstance(manifest_file, Mapping)
            and manifest_file.get("sha256") == predictions["sha256"]
            and manifest_file.get("schema") == predictions["schema"]
        ):
            raise failure("the replay's workspace manifest disagrees with its report")


__all__ = ["RegisteredReplay"]
