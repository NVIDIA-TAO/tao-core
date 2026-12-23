# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operations: the one place the host turns work into Jobs (contract, ``khai.core.cv.container``); the
planner runs none.

Every step that touches data or a model, and every planning-time dataset read, is one Job whose
``job.json`` is a ``JobRequest`` with a ``khai.core.cv.schema.packs.PackJob`` payload (``payload_type``
``OPERATION_TYPE``):

    OperationClient.run(submission, job)
      1. key the Job: idempotency_key = digest(payload, input digests, plan / revision / run / step); the
         Job id is derived from it, so a retry finds the same Job
      2. an earlier intent for that key? -> the Job's ``status`` first; never a blind second
         submit. A planning Job whose earlier attempt ended without succeeding is the next attempt
         instead (``attempt`` in the key): a later check sees data or worker code changed since. A run's
         Job keeps its one attempt.
      3. a cancelled run submits no new Job (``control.check_cancelled``); otherwise persist the
         submission intent (``work/<run_id>/operations/<sha256(key)>.json``), stage every cache
         object the Job reads as its ``inputs/<sha256>``, then submit it
      4. poll its status every ``execution.poll_s`` until the Job ends (``execution.timeout_s``, or the
         call's own timeout: then cancel); a run cancel is forwarded as a cancel and waits for the
         Job's terminal state
      5. the Job's usage is kept on the submission record (the run's cost receipts): its GPU-seconds
         (``job_usage``) and the time it counts against the plan's execution budget (``job_execution``);
         a failure raises ``OperationFailed`` with the worker's error (its ``result.json``); a success
         copies every output the Job's ``manifest.json`` lists into the cache (verified by sha256) and
         opens ``result.json``

``OperationComponent`` is a runner component whose work is one Job (analyzers, mining, the pool check,
model operations, the model gear's pack-backed work); ``DatasetOperations`` are the dataset services
(probe, profile, snapshot, check_disjoint, check_embeddings) that staging and graph building read
data through. Each Job carries the decision values its work uses, resolved here from the
client's defaults (``khai.core.cv.resolved``): the worker decides nothing from its own.

A gear's decision is a Job too (operation ``decide``; ``decide_payload``): its ``options`` are the
decide request, it names no model and stages no file (a decision reads its input only), and it
runs in the image that registers the component (``Offers.image_for``). ``DecisionOperations`` are
the decide Jobs graph building runs (a step type's ``layout``); a run's decision steps send theirs
through ``runner.decisions.RemoteDecision``.

Every Job runs on a GPU worker through ComputeController, in a container of the gear site
(``site.site.ExecutionSite``, over the gateway's injected khai.integrations ``RegisteredCompute``): the
client never starts a process.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Any

from khai.core.cv.container import Stage
from khai.core.cv.payloads import SERVICE_TYPE
from khai.core.cv.resolved import DATASETS, Uses, resolve, with_values
from khai.core.cv.schema import CONTRACT_VERSION
from khai.core.cv.schema.decisions import DecideRequest, DecideResult
from khai.core.cv.schema.packs import IMAGES_DIR, LABEL_MAP_FILE
from khai.core.cv.schema.service_job import service_job
from khai.core.cv.vocab import ArtifactSchema, IdPrefix, Operation
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.engine import RUN_CODE_COMPONENT
from khai.harness.cv.ids import new_id
from khai.harness.cv.runner.cache import is_reference
from khai.harness.cv.runner.job_client import (
    LOGGED_LIST_ITEMS,
    LOGGED_STRING_CHARS,
    LOGGED_VALUE_CHARS,
    Job,
    OperationClient,
    OperationFailed,
    OperationScope,
    Outcome,
    Submission,
    failure,
    job_execution,
    job_id,
    job_timings,
    job_usage,
    loggable,
    mask_secrets,
    masked_json,
    masked_tail,
)
from khai.harness.cv.runner.job_client import (
    OPERATIONS_DIR as OPERATIONS_DIR,
)
from khai.harness.cv.schema import merged

COMPONENT_OPTION, REQUEST_OPTION = "component", "request"  # PackJob.options of a component Job


@dataclass(frozen=True)
class RevisionOperations:
    """One plan revision's Jobs: the client and the plan / revision identities and stage the engine
    scopes each step with.
    """

    client: OperationClient
    plan_id: str
    revision: int
    stage: Stage = Stage.RUN

    def step(self, run_id: str, step_id: str, attempt: int, control: Any) -> "StepOperations":
        """The Jobs of one step of one run, on the step's ``attempt``."""
        return StepOperations(
            self.client,
            Submission(
                OperationScope(self.plan_id, self.revision, run_id, self.stage),
                step_id,
                attempt,
                control,
            ),
        )

    def jobs(self, run_id: str, step_id: str) -> list[dict[str, Any]]:
        """The requests a step's submission records hold (for a host reconciling an abandoned run)."""
        return self.client.jobs(run_id, step_id)

    def cancel_jobs(self, run_id: str, step_id: str) -> bool:
        """Cancel every Job a step's submission records name and confirm each terminal; False when
        any stop stays unconfirmed (for a host reconciling an abandoned run).
        """
        return self.client.cancel_jobs(run_id, step_id)

    def datasets(self) -> "DatasetOperations":
        """The dataset services a revision's graph is built with: its inputs are checked before its
        run exists, so they carry ``runner.default_run_id``.
        """
        return DatasetOperations(self.client, self._build_scope())

    def decisions(self) -> "DecisionOperations":
        """The decide Jobs a revision's graph is built with (a step type's ``layout``), in the
        same scope as its dataset checks.
        """
        return DecisionOperations(self.client, self._build_scope())

    def _build_scope(self) -> OperationScope:
        """The scope of the Jobs that run while the revision's graph is built: its run does not
        exist yet, so they carry ``runner.default_run_id``.
        """
        run_id = self.client.defaults["runner"]["default_run_id"]
        return OperationScope(self.plan_id, self.revision, run_id, self.stage)


@dataclass(frozen=True)
class StepOperations:
    """A step's handle on the client (``InvocationContext.operations``)."""

    client: OperationClient
    submission: Submission

    def run(self, job: Job) -> Outcome:
        """Run ``job`` for this step and wait for its outcome."""
        return self.client.run(self.submission, job)

    @property
    def defaults(self) -> Mapping[str, Any]:
        """The CV defaults the Jobs' decision values are resolved from (the composition root's)."""
        return self.client.defaults

    @property
    def methods(self) -> Mapping[str, Any]:
        """The described method contracts the Jobs' ``options.methods`` resolve against
        (``Offers.methods()``); a method no contract declares fails ``unknown_method``."""
        return self.client.methods


@dataclass(frozen=True)
class Target:
    """What an operation component runs on: the operation, the model binding whose pack runs it (a
    ``registries.models.ModelBinding``; ``None`` when no model code runs), the task profiles it
    serves, the model it serves without running its code (an analyzer) and the decision values its
    work uses (``khai.core.cv.resolved.Uses``).
    """

    operation: str
    binding: Any = None
    task_profiles: tuple = ()
    model: str = ""
    uses: Uses = Uses()


def component_payload(target: Target, request: Mapping[str, Any], component: str) -> dict[str, Any]:
    """The PackJob of one component Job: the component and its request travel as options; the model's
    checkpoint is named by its sha256 inside the staged inputs.
    """
    binding = target.binding
    checkpoint = request.get("checkpoint")
    options = {
        COMPONENT_OPTION: component,
        REQUEST_OPTION: dict(request),
        "task_profiles": list(target.task_profiles),
    }
    if binding is not None:
        options["binding_digest"] = binding.fingerprint
    return {
        "contract_version": CONTRACT_VERSION,
        "operation": str(target.operation),
        "model": binding.model if binding is not None else target.model,
        "pack": binding.pack if binding is not None else "",
        "checkpoint": checkpoint["sha256"] if isinstance(checkpoint, dict) else "",
        "config": dict(binding.config) if binding is not None else {},
        "output": ".",
        "options": options,
    }


class OperationComponent:
    """A runner component whose work is one Job: the request (and every artifact it references) goes
    to the worker, the worker's result document comes back as the component's result. ``descriptor``
    and the registered schemas are the component's khai.core contract; ``target`` says what runs it.
    """

    def __init__(self, descriptor: Any, target: Target) -> None:
        self.descriptor, self.target = descriptor, target

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Run the request as one Job on the target's binding and return the Job's result document.
        ``ValueError`` when the runner has no Jobs or the binding's pack changed since it was
        registered.
        """
        if context.operations is None:
            raise ValueError(f"{self.descriptor.id} runs as a Job: compose the runner with its Jobs")
        binding = self.target.binding
        if binding is not None and (
            not binding.is_fresh() or binding.fingerprint != self.descriptor.binding_digest
        ):
            raise ValueError("Model pack changed after registration; create a new binding")
        timeout = binding.timeout_seconds if binding is not None else None
        inputs = tuple(context.artifacts.references(request))
        # Once, from the host's defaults and the described method contracts
        values = resolve(
            context.operations.defaults,
            self.target.uses,
            request,
            methods=getattr(context.operations, "methods", None),
            choices=getattr(context, "methods", None),
        )
        target = self.target
        if not target.task_profiles and getattr(context, "run_context", None) is not None:
            # A declared (unbound) operation component serves the run's bound task: its Job names it
            # so an image that does not publish it gets the contract staged (``_stage_task_contract``).
            facts = (context.artifacts.read_json(context.run_context) or {}).get("binding") or {}
            if facts.get("task_profile"):
                target = replace(target, task_profiles=(facts["task_profile"],))
        payload = with_values(component_payload(target, request, self.descriptor.id), values)
        if binding is not None:
            payload["config"] = merged(binding.config, getattr(context, "config", None) or {})
        outcome = context.operations.run(Job(payload, inputs, timeout))
        document = outcome.document(context.artifacts)
        if self.descriptor.id == RUN_CODE_COMPONENT:
            document = code_result(document, request, context.artifacts)
        return document


def _held_reference(artifacts: Any, reference: Any, where: str) -> dict[str, str]:
    """The store's own reference for the artifact ``reference`` names — the collected object's
    digest, verified held — ``op_failed`` when the run does not hold it. A worker's URI names its
    job-local files; it never stands for a published artifact here."""
    if not is_reference(reference):
        raise failure(f"The run_code Job's {where} is no artifact reference")
    held = artifacts.held(reference["sha256"], reference["schema"])
    if held is None:
        raise failure(
            f"The run_code Job's {where} names an artifact the run does not hold",
            sha256=reference["sha256"],
        )
    artifacts.verify_held(held)
    return held


def code_result(document: Any, request: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """The ``run_code`` result document with its published references as this store's verified
    ones: ``workspace`` (the files manifest) and every ``files`` entry held by digest, never a
    URI the worker named. A ``variants`` request whose Job returned no workspace manifest fails —
    an image without the batch contract must never pass a lone run for it."""
    if not isinstance(document, Mapping):
        raise failure("The run_code Job returned no result document")
    workspace = document.get("workspace")
    if (request or {}).get("variants") is not None and not is_reference(workspace):
        raise failure("The run_code Job ran a variants batch but published no workspace manifest")
    session = (request or {}).get("interactive") or {}
    if session and document.get("session_id") != session.get("session_id"):
        raise failure("The run_code Job's result names no session the request opened")
    result = dict(document)
    if workspace is not None:
        result["workspace"] = _held_reference(artifacts, workspace, "workspace")
    files = document.get("files")
    if files is not None:
        if not isinstance(files, Mapping):
            raise failure("The run_code Job's files are no name-to-reference mapping")
        result["files"] = {
            name: _held_reference(artifacts, reference, f"files.{name}")
            for name, reference in files.items()
        }
    return result


def decide_payload(request: Mapping[str, Any]) -> dict[str, Any]:
    """Build a model-free decision payload from the validated request."""
    return service_job(Operation.DECIDE.value, DecideRequest.check(request, "decide request"))


def decide_result(outcome: Outcome, cache: Any) -> dict[str, Any]:
    """The result document of a succeeded ``decide`` Job: a ``DecideResult`` (the decision with
    its reason, or the pending question); ``OperationFailed`` when the Job wrote anything else.
    """
    document = outcome.document(cache)
    try:
        return dict(DecideResult.check(document, "decide result"))
    except ValueError as error:
        raise failure(f"The decide Job returned no decide result: {error}") from None


@dataclass(frozen=True)
class DecisionOperations:
    """The decide Jobs of ``scope`` that run while a graph is built (a step type's ``layout``):
    each is one Job in the image that registers the component, re-attached when the same request
    is built again.
    """

    client: OperationClient
    scope: OperationScope

    def decide(
        self, request: Mapping[str, Any], step_id: str, inputs: tuple = ()
    ) -> dict[str, Any]:
        """Run the decide ``request`` (a ``DecideRequest``) for the workflow step ``step_id`` and
        return its result document (``DecideResult``). The Job's step id is
        ``<stage>.decide.<step_id>``; ``inputs`` stage its files (the run context the request's
        ``context`` names).
        """
        name = f"{self.scope.stage.value}.{Operation.DECIDE.value}.{step_id}"
        outcome = self.client.run(
            Submission(self.scope, name),
            Job(decide_payload(request), inputs, payload_type=SERVICE_TYPE),
        )
        return decide_result(outcome, self.client.cache)


def _task_profiles(task_profiles: Sequence[str]) -> dict[str, list[str]]:
    """``options.task_profiles`` of a Job the bound task's contract rides on (empty: nothing staged)."""
    return {"task_profiles": list(task_profiles)} if task_profiles else {}


def _documents(bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """A snapshot bundle's manifest and, when it has one, its label map."""
    return [
        bundle["files"][name] for name in (bundle["manifest"], LABEL_MAP_FILE) if name in bundle["files"]
    ]


def _outside_images(bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """Every file of a snapshot bundle outside ``images/``: its manifest, label map and file-backed
    embeddings.
    """
    return [ref for name, ref in bundle["files"].items() if PurePosixPath(name).parts[0] != IMAGES_DIR]


@dataclass(frozen=True)
class Reads:
    """What a dataset service's Job reads: ``inputs`` (staged with everything they nest) and
    ``shallow`` containers.
    """

    inputs: tuple = ()
    shallow: tuple = ()


@dataclass(frozen=True)
class DatasetOperations:
    """The dataset services as Jobs in ``scope`` (stage ``planning`` for staging, the
    revision's stage while its graph is built): the host reads data only through these. Each answers the
    worker's small report; none returns rows. A snapshot is read from its bundle and manifest, so these
    Jobs are staged without the images (the Jobs that read the images verify them).
    """

    client: OperationClient
    scope: OperationScope
    control: Any = None  # a cancel of the work these Jobs serve (``check_cancelled``)

    def _run(self, operation: str, options: Mapping[str, Any], reads: Reads = Reads()) -> Any:
        """Run ``operation`` as one Job of this scope (no model, no pack; its step id is
        ``<stage>.<operation>``) and return its result document.
        """
        payload = service_job(str(operation), options)
        job = Job(payload, reads.inputs, shallow=reads.shallow, payload_type=SERVICE_TYPE)
        outcome = self.client.run(
            Submission(self.scope, f"{self.scope.stage.value}.{operation}", control=self.control),
            job,
        )
        return outcome.document(self.client.cache)

    def _snapshots(
        self, references: Iterable[Mapping[str, Any]], select: Callable[[Mapping[str, Any]], list]
    ) -> Reads:
        """Snapshot bundles read without their images: each bundle and the files ``select`` picks from
        it.
        """
        bundles = tuple(dict(reference) for reference in references)
        picked = tuple(ref for bundle in bundles for ref in select(self.client.cache.read_json(bundle)))
        return Reads(picked, bundles)

    def probe(self, uri: str) -> dict[str, Any]:
        """A location's profile, read where the data is: reachability, layout, counts, size, transfer
        mode and its listing digest (the image suffixes are the client's
        ``planner.datasets.image_extensions``, resolved into the Job). A location may change, so each
        call is its own Job (``call_id``), never an earlier one.
        """
        values = resolve(self.client.defaults, Uses(values=(DATASETS,)))
        return self._run(
            Operation.PROBE, {"uri": uri, "call_id": new_id(IdPrefix.COMMAND), **values["options"]}
        )

    def profile(
        self, reference: Mapping[str, Any], task_profiles: Sequence[str] = ()
    ) -> dict[str, Any]:
        """A snapshot's facts: role, format, counts, classes, embedding coverage."""
        return self._run(
            "profile",  # the data gear's pool-profile Job (tao-data-services)
            {"dataset": dict(reference), **_task_profiles(task_profiles)},
            self._snapshots((reference,), _documents),
        )

    def snapshot(
        self, location: str, kind: Mapping[str, Any], task_profiles: Sequence[str] = ()
    ) -> dict[str, Any]:
        """A prepared dataset directory made a content-addressed snapshot (``kind``: ``{role,
        format}``, and the location's ``listing`` from ``probe``: the same listing re-attaches the
        same Job, a changed one snapshots again); returns ``{dataset: <reference, in the cache>,
        profile}``. ``task_profiles`` names the bound task's contract, staged when the image does
        not publish it.
        """
        return self._run(
            Operation.SNAPSHOT,
            {"location": location, **dict(kind), **_task_profiles(task_profiles)},
        )

    def check_disjoint(
        self,
        datasets: Mapping[str, Any],
        data_format: str | None = None,
        task_profiles: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Every role snapshot indexed (in ``data_format`` when given) and no two roles sharing a
        sample or an image (by content digest); returns each role's profile. Fails ``dataset`` (path:
        the role) or ``role_overlap``. ``task_profiles`` names the bound task's contract, staged
        when the image does not publish it.
        """
        return self._run(
            Operation.CHECK_DISJOINT,
            {
                "datasets": dict(datasets),
                "format": data_format,
                **_task_profiles(task_profiles),
            },
            self._snapshots(datasets.values(), _documents),
        )

    def check_embeddings(
        self, datasets: tuple, space: str, task_profiles: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Every row of ``datasets`` carries a finite, nonzero vector in ``space``, all of one
        dimension.
        """
        return self._run(
            Operation.CHECK_EMBEDDINGS,
            {
                "datasets": [dict(ref) for ref in datasets],
                "space": space,
                **_task_profiles(task_profiles),
            },
            self._snapshots(datasets, _outside_images),
        )

    def service(
        self,
        operation: str,
        options: Mapping[str, Any],
        task_profiles: Sequence[str] = (),
    ) -> Any:
        """Run a declared layout preparation with its validated options and verified inputs
        (``task_profiles``: the bound task's contract, staged when the image does not publish it).
        """
        declarations().check_preparation(operation, options)
        references = tuple(self.client.cache.references(options))
        bundles = tuple(ref for ref in references if ref["schema"] == ArtifactSchema.DATASET)
        documents = [self.client.cache.read_json(bundle) for bundle in bundles]
        inside = {entry["sha256"] for document in documents for entry in document["files"].values()}
        others = tuple(
            ref
            for ref in references
            if ref["schema"] != ArtifactSchema.DATASET and ref["sha256"] not in inside
        )
        picked = tuple(ref for document in documents for ref in _outside_images(document))
        return self._run(
            operation,
            {**options, **_task_profiles(task_profiles)},
            Reads((*others, *picked), bundles),
        )


__all__ = [
    "DatasetOperations",
    "DecisionOperations",
    "Job",
    "OperationClient",
    "OperationComponent",
    "OperationFailed",
    "OperationScope",
    "LOGGED_LIST_ITEMS",
    "LOGGED_STRING_CHARS",
    "LOGGED_VALUE_CHARS",
    "Outcome",
    "RevisionOperations",
    "Reads",
    "failure",
    "job_execution",
    "job_id",
    "job_timings",
    "job_usage",
    "loggable",
    "mask_secrets",
    "masked_json",
    "masked_tail",
    "StepOperations",
    "Submission",
    "Target",
    "code_result",
    "component_payload",
    "decide_payload",
    "decide_result",
]
