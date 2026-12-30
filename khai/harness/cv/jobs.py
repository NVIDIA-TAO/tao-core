# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``job:`` on a step card: one Job of the CV worker images (``khai-op run``).

The card says which inputs and settings of the step make the Job's ``request``. When a workflow file is
compiled, KHAI adds what a card cannot know (``khai.harness.cv.kit``):

- ``model``, ``pack``, ``config``, ``binding``: the approved model with all its settings, for a Job that
  runs it
- ``task_profiles``: the task that the model does
- ``settings``: ``{module: [name, …]}``, the settings of the step that belong to the Job's own method; by
  the name of the method when the step chooses it while the plan runs
- ``configuration``: those of them that the request itself has to carry (mining)
- ``values``: the other values that the work decides with (``khai.core.cv.resolved``)
- ``stage``: ``final_benchmark`` for the score of the test set

``JobTask`` writes ``job.json`` from them (a ``khai.core.cv.container.JobRequest``) and reads the Job's
answer. The worker decides nothing itself: every value it uses is in the Job.
"""

import json
import logging
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.config.tuning import as_config
from khai.core.cv.container import (
    CANCEL_FILE,
    ENTRYPOINT,
    IMAGE_DIGEST_ENV,
    JOB_FILE,
    LOG_FILE,
    MANIFEST_FILE,
    PROGRESS_FILE,
    RESULT_FILE,
    Exit,
    JobRequest,
    Stage,
)
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.resolved import METHODS, with_values
from khai.core.cv.schema.methods import params_model
from khai.core.cv.schema.packs import CONTRACT_VERSION, LABEL_MAP_FILE, PackJob, PackResult, WorkerVerb
from khai.core.cv.validation import atomic_json, digest
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Operation
from khai.core.errors import KhaiError
from khai.core.workflow.cards import NO_NETWORK
from khai.core.workflow.names import Cause
from khai.core.workflow.references import fill, look_up
from khai.harness.cv.contracts import Contract, check_json, contract, without_empty
from khai.harness.cv.documents import SCHEMA_VERSION, plain
from khai.harness.cv.methods import VISION_MODEL, as_service, called_servers
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.registries.models import ModelSource
from khai.harness.cv.schema import merged
from khai.harness.masking import mask_secrets, masked_json
from khai.harness.workflow.files import INPUTS, StepFiles, output_file
from khai.harness.workflow.objects import bare, is_artifact
from khai.harness.workflow.services import Service, Services
from khai.harness.workflow.steps import StepCall, StepFailed
from khai.harness.workflow.steps.docker import Program

_LOGGER = logging.getLogger(__name__)

COMPONENT, REQUEST = "component", "request"  # in the options of a Job that runs a component
JOB_FOLDER = "job"  # in a try's folder: the Job, its result and its log
# In a section of a model's settings that can run on several GPUs: how many, and which ones. A model that has
# none of them runs on one GPU
GPU_FIELDS = ("num_gpus", "gpu_ids")
# Why a Job failed, where its own error or its exit code says more than that the program failed
_CAUSE_OF_ERROR = {ErrorCode.VLM_RATE_LIMITED.value: Cause.RATE_LIMITED}
_CAUSE_OF_EXIT = {Exit.USAGE: Cause.BAD_REQUEST, Exit.NOT_IMPLEMENTED: Cause.BAD_REQUEST}
_TEXTS = {"type": "string", "minLength": 1}
_LISTING = {
    "type": "object",
    "required": ["files"],
    "properties": {
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["path", "sha256", "schema"],
                "properties": {"path": _TEXTS, "sha256": _TEXTS, "schema": _TEXTS},
            },
        }
    },
}


@dataclass(frozen=True)
class JobTracing:
    """Where a gap analysis exports the NeMo Relay trace of its vision model calls, as the gateway exports its
    own: the OTLP ``endpoint``, the ``service_name``, and ``key``, the environment variable that holds the
    credential. The image does the tracing; one that cannot runs the Job without it."""

    endpoint: str
    service_name: str
    key: str

    def told(
        self, plan_id: str, services: Services, worker: WorkerRegistration
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        """The environment variables of a Job, and the names of the keys that it needs. The plan is the
        trace's session. Nothing when the worker does not reach the endpoint: no Job fails for its trace."""
        try:
            endpoint = services.reached(self.endpoint, worker)
        except StepFailed:
            _LOGGER.warning("The worker %s does not reach the trace endpoint: no trace", worker.worker_id)
            return {}, ()
        return {
            "KHAI_NEMO_RELAY": "true",
            "KHAI_NEMO_RELAY_OTLP_ENDPOINT": endpoint,
            "KHAI_NEMO_RELAY_SERVICE_NAME": self.service_name,
            "KHAI_NEMO_RELAY_SESSION_ID": plan_id,
        }, (self.key,)


class JobTask:
    """Runs the Job of a card. ``store``: where the steps' files are. ``services``: the servers that a plan
    calls, by its id. ``models``: the models that the site knows. ``tracing``: where a gap analysis exports
    the trace of its vision model calls; None: nowhere."""

    report = RESULT_FILE

    def __init__(
        self,
        store: ObjectStore,
        services: Callable[[str], Services],
        models: ModelSource,
        tracing: JobTracing | None = None,
    ) -> None:
        self.store, self.services, self.models, self.tracing = store, services, models, tracing

    # ---- what the program gets ---------------------------------------------------------------------------
    def program(self, call: StepCall, files: StepFiles, worker: WorkerRegistration) -> Program:
        """``khai-op run`` on the step's ``job.json``, with every file that the Job reads."""
        with _failing_as(Cause.BAD_REQUEST):
            request = self._request(call)
            payload, keys = self._payload(call, request, worker)
            read = self._read(call.step.task["job"]["operation"], request)
            document = _document(call, files, payload, read)
            for sha256, reference in read.items():
                files.add(sha256, self.store.path(reference), sha256)
        atomic_json(call.folder / JOB_FOLDER / JOB_FILE, document)
        job = files.document(JOB_FILE, document)
        argv = (ENTRYPOINT, WorkerVerb.RUN.value, "--job", job)
        argv += ("--inputs", str(files.folder / INPUTS), "--outputs", files.outputs)
        traced, trace_keys = self._traced(call, worker)
        return Program(
            argv,
            {IMAGE_DIGEST_ENV: call.step.task["image"].rsplit("@", 1)[1], **traced},
            tuple(dict.fromkeys((*keys, *trace_keys))),
            progress=str(files.folder / PROGRESS_FILE),
            cancel=str(files.folder / CANCEL_FILE),
        )

    def _traced(self, call: StepCall, worker: WorkerRegistration) -> tuple[dict[str, str], tuple[str, ...]]:
        """What a gap analysis that calls the vision model is told about tracing; nothing for another Job."""
        analyzes = call.step.task["job"]["operation"] == Operation.ANALYZE
        if self.tracing is None or not analyzes or VISION_MODEL not in _network(call.step.requirements):
            return {}, ()
        return self.tracing.told(call.plan_id, self.services(call.plan_id), worker)

    def _request(self, call: StepCall) -> dict[str, Any]:
        """What the Job is asked: the card's lines with their values, on top of the ready request that the
        card names, if it names one."""
        job, scope = call.step.task["job"], self._scope(call)
        request = fill(job.get("request", {}), scope)
        if "request_from" in job:
            ready = fill(job["request_from"], scope)
            if ready is None:
                raise ValueError(f"{job['request_from']} is empty, so there is no request to start from")
            options = {**(ready.get("options") or {}), **request.pop("options", {})}
            request = {**ready, **request}
            request.pop("options", None)
            if options:
                request["options"] = options
        if COMPONENT in job:
            request.setdefault("schema_version", SCHEMA_VERSION)
        if "configuration" in job:
            request["configuration"] = {name: call.settings.get(name) for name in job["configuration"]}
        request = bare(request)
        check_json(request, self._contract(job).request, f"request of {job.get(COMPONENT, job['operation'])}")
        return request

    def _scope(self, call: StepCall) -> dict[str, Any]:
        """What the card's lines read."""
        inputs = {name: self._with_role(value) for name, value in call.inputs.items()}
        return {**call.scope, "inputs": inputs, "with": call.settings}

    def _with_role(self, value: Any) -> Any:
        """A data set with its role beside it. The program of another skill gives only the file, which says
        it."""
        if is_artifact(value) and value["schema"] == ArtifactSchema.DATASET and not value.get("role"):
            return {**value, "role": self.store.read_json(bare(value)).get("role")}
        return value

    def _contract(self, job: Mapping[str, Any]) -> Contract:
        spec = self.models.get(job["model"]) if job.get("model") else None
        found = contract(job["operation"], job.get(COMPONENT), spec)
        if found is None:
            raise ValueError(f"No CV worker runs {job.get(COMPONENT)} as {job['operation']}")
        return found

    def _payload(
        self, call: StepCall, request: Mapping[str, Any], worker: WorkerRegistration
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """The Job's ``PackJob``, and the names of the keys that it needs."""
        job, options = call.step.task["job"], dict(request)
        if COMPONENT in job:
            options = {
                COMPONENT: job[COMPONENT],
                REQUEST: request,
                "task_profiles": list(job.get("task_profiles", ())),
            }
            if "binding" in job:
                options["binding_digest"] = job["binding"]
        methods, keys = self._methods(call, worker)
        payload = {
            "contract_version": CONTRACT_VERSION,
            "operation": job["operation"],
            "model": job.get("model", ""),
            "pack": job.get("pack", ""),
            "checkpoint": (request.get("checkpoint") or {}).get("sha256", ""),
            "config": _config(call),
            "output": ".",
            "options": options,
        }
        payload = with_values(payload, job.get("values", {}))
        if methods:
            payload["options"][METHODS] = {**payload["options"].get(METHODS, {}), **methods}
        return payload, keys

    def _methods(self, call: StepCall, worker: WorkerRegistration) -> tuple[dict[str, Any], tuple[str, ...]]:
        """The Job's own methods with the settings of the step, and the names of the keys that they need."""
        job, chosen, keys = call.step.task["job"], {}, []
        for module in job.get("settings", {}):
            name, names = method_of(job, module, call.settings)
            model = params_model(module, name)
            if model is None:
                raise ValueError(f"KHAI does not know the {module} method {name}")
            params = model.check({one: call.settings.get(one) for one in names}, f"settings of {name}")
            params, needed = self._reached(call, module, params, worker)
            chosen[module] = {"name": name, "params": params}
            keys += needed
        return chosen, tuple(dict.fromkeys(keys))

    def _reached(
        self, call: StepCall, module: str, params: Mapping[str, Any], worker: WorkerRegistration
    ) -> tuple[dict[str, Any], list[str]]:
        """``params`` with every server that the method calls at the address where the container reaches it,
        and the names of their keys. A key goes only to the server that the user knows from the approval: a
        method that names another one does not run."""
        wanted, params, keys = call.step.requirements, dict(params), []
        servers = self.services(call.plan_id)
        for server, (name, endpoint) in called_servers(module, params).items():
            service = servers.services.get(server) if server in _network(wanted) else None
            named = as_service(endpoint)
            if service is None or not _same_server(service, named):
                raise ValueError(
                    f"The step calls the {server} {named.model or ''} at {named.url}, but the plan was"
                    f" approved with {_shown(service)}. Create a new plan"
                )
            address = {**endpoint, "base_url": servers.reached(service.url, worker)}
            params.update(address if name is None else {name: address})
            if service.key and server in wanted.get("secrets", ()):
                keys.append(service.key)
        return params, keys

    def _read(self, operation: str, request: Mapping[str, Any]) -> dict[str, dict[str, str]]:
        """Every stored file that the Job reads, by its checksum: those that the request names, and those that
        a data set names. Whether data sets share an image is seen from their lists, so that check gets no
        image."""
        if operation != Operation.CHECK_DISJOINT:
            return {one["sha256"]: one for one in self.store.references(dict(request))}
        found = {}
        for dataset in request["datasets"].values():
            bundle = self.store.read_json(dataset)
            lists = [bundle["files"].get(name) for name in (bundle["manifest"], LABEL_MAP_FILE)]
            found.update({one["sha256"]: one for one in (dataset, *lists) if one is not None})
        return found

    # ---- what the program gives --------------------------------------------------------------------------
    def outputs(self, call: StepCall, folder: Path) -> dict[str, Any]:
        """The card's outputs from the Job's answer."""
        job = call.step.task["job"]
        with _failing_as(Cause.BAD_OUTPUT):
            _keep(call, folder)
            files = self._collected(folder)
            if RESULT_FILE not in files:
                raise ValueError(f"The Job wrote no {RESULT_FILE}")
            result = PackResult.check(self.store.read_json(files[RESULT_FILE]), RESULT_FILE)
            if result.get("report") not in files:
                raise ValueError("The Job wrote no answer")
            form = self._contract(job).result
            answer = without_empty(self.store.read_json(files[result["report"]]), form)
            check_json(bare(answer), form, f"answer of {job['operation']}")
            answer = self.store.located(answer)
        answer = _with_facts(job["operation"], answer, self._request(call))
        return {
            name: look_up({"result": answer}, tuple(rule["from"].split(".")))
            for name, rule in call.step.outputs.items()
        }

    def _collected(self, folder: Path) -> dict[str, dict[str, str]]:
        """Every file that the Job lists, by its path, in the file store."""
        listing = output_file(folder, MANIFEST_FILE)
        if listing is None:
            raise ValueError(f"The Job wrote no {MANIFEST_FILE}")
        listed = json.loads(listing.read_bytes())
        check_json(listed, _LISTING, MANIFEST_FILE)
        files = {}
        for one in listed["files"]:
            held = self.store.held(one["sha256"], one["schema"])
            if held is None:
                file = output_file(folder, one["path"])
                if file is None:
                    raise ValueError(f"The Job lists {one['path']}, which it did not write")
                held = self.store.put_file(file, one["schema"])
                if held["sha256"] != one["sha256"]:
                    raise ValueError(f"{one['path']} is not the file that the Job lists")
            files[one["path"]] = held
        return files

    def failure(self, call: StepCall, report: Path | None, exit_code: int) -> StepFailed | None:
        """What the Job itself says about its failure."""
        try:
            error = json.loads(report.read_bytes()).get("error") if report is not None else None
        except (OSError, ValueError, AttributeError):
            return None
        if not isinstance(error, Mapping) or not error.get("code") or not error.get("message"):
            return None
        _keep(call, report.parent)
        code = str(error["code"])
        cause = _CAUSE_OF_ERROR.get(code) or _CAUSE_OF_EXIT.get(exit_code, Cause.PROGRAM_ERROR)
        details = masked_json(error.get("details") or {})
        return StepFailed(
            cause, mask_secrets(f"{error['message']} ({code})"), {"code": code, "error": details}
        )


def method_of(job: Mapping[str, Any], module: str, settings: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The method of ``module`` that the ``job`` of a compiled step runs, and which of the step's ``settings``
    belong to it."""
    name, names = fill(job["method"][module], {"with": settings}), job["settings"][module]
    if isinstance(names, Mapping):  # the plan has several of them
        if name not in names:
            raise ValueError(f"The approved plan has the {module} method {' or '.join(names)}, not {name}")
        names = names[name]
    return name, list(names)


def pin_gpus(config: Mapping[str, Any], count: int) -> dict[str, Any]:
    """``config`` for a container that sees ``count`` GPUs, which it numbers from 0: each section that has
    settings for them (``GPU_FIELDS``) runs on all of them. ``config`` is a whole configuration, so a section
    without such settings belongs to a model that does not take them."""
    pinned = dict(config)
    for name, section in config.items():
        if isinstance(section, Mapping) and not section.keys().isdisjoint(GPU_FIELDS):
            pinned[name] = {**section, "num_gpus": count, "gpu_ids": list(range(count))}
    return pinned


def trains_on_several_gpus(config: Mapping[str, Any]) -> bool:
    """Whether the model with this whole configuration can train on more than one GPU."""
    return not (config.get("train") or {}).keys().isdisjoint(GPU_FIELDS)


def _config(call: StepCall) -> dict[str, Any]:
    """The model's settings with the step's runtime settings, on the GPUs that are booked for the step."""
    job, gpus = call.step.task["job"], call.placement.gpus
    if "config" not in job:
        return {}
    config = merged(job["config"], as_config(call.runtime))
    return pin_gpus(config, len(gpus)) if gpus else config


def _document(
    call: StepCall, files: StepFiles, payload: Mapping[str, Any], read: Mapping[str, Mapping[str, str]]
) -> dict[str, Any]:
    """``job.json``: the payload with the paths that the container sees, and whose Job it is."""
    key, stage = call.key, call.step.task["job"].get("stage", Stage.RUN.value)
    if stage == Stage.FINAL_BENCHMARK:
        payload = {**payload, "sealed_grant": True}
    whose = {
        "plan_id": call.plan_id,
        "run_id": key.run_id,
        "step_id": f"{key.step}.r{key.round}",
        "attempt": key.attempt,
    }
    name = digest({"payload": plain(payload), "inputs": sorted(read), **whose})
    payload = PackJob.check({**files.translated(payload), "op_key": name}, "operation payload")
    document = {
        "operation": payload["operation"],
        "payload_type": OPERATION_TYPE,
        "payload": payload,
        **whose,
        "project_id": files.name,
        "stage": stage,
        "idempotency_key": name,
        "inputs": [{"sha256": sha256, "schema": read[sha256]["schema"]} for sha256 in sorted(read)],
    }
    return plain(JobRequest.check(document, JOB_FILE))


def _with_facts(operation: str, answer: Any, request: Mapping[str, Any]) -> Any:
    """``answer`` with what later steps read beside it: the role of a data set, and the model of a score."""
    if operation == Operation.SNAPSHOT:
        return {**answer, "dataset": {**answer["dataset"], "role": request["role"]}}
    if operation == Operation.EVALUATE:
        return {**answer, "checkpoint": request["checkpoint"]}
    return answer


def _keep(call: StepCall, folder: Path) -> None:
    """Save the Job's result and its log with the plan: the step's own folder on the worker is deleted."""
    kept = call.folder / JOB_FOLDER
    kept.mkdir(parents=True, exist_ok=True)
    for name in (RESULT_FILE, LOG_FILE):
        file = output_file(folder, name)
        if file is not None:
            shutil.copyfile(file, kept / name)


def _network(requirements: Mapping[str, Any]) -> tuple[str, ...]:
    listed = requirements.get("network", NO_NETWORK)
    return () if listed == NO_NETWORK else tuple(listed)


def _same_server(service: Service, named: Service) -> bool:
    """Whether a server of the plan is the one that a method names. It has no key when the gateway has none
    for it."""
    same = (service.url.rstrip("/"), service.model) == (named.url, named.model)
    return same and service.key in (None, named.key)


def _shown(service: Service | None) -> str:
    return "none" if service is None else f"{service.model or 'one'} at {service.url}"


@contextmanager
def _failing_as(cause: Cause) -> Iterator[None]:
    """An error in what a step gets or gives, as the engine knows it."""
    try:
        yield
    except KhaiError as error:
        raise StepFailed(cause, mask_secrets(error.message)) from error
    except json.JSONDecodeError as error:
        raise StepFailed(cause, f"A file of the Job is no JSON: {error}") from error
    except (OSError, ValueError) as error:
        raise StepFailed(cause, mask_secrets(str(error))) from error


__all__ = ["GPU_FIELDS", "JOB_FOLDER", "JobTask", "method_of", "pin_gpus", "trains_on_several_gpus"]
