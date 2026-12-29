# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV operation container (``khai.core.cv.container``): what ``khai-op run`` / ``idle`` / ``check``
/ ``describe`` do in the khai.op image.

The image starts as the Project's long-lived container (``khai-op idle``: a ready line, then it waits for SIGTERM).
Each Job is one ``khai-op run --job <dir>/job.json --inputs <dir>/inputs --outputs <dir>/outputs`` inside it: the
directory of ``job.json`` is the Job's, so ``progress.jsonl`` and ``cancel`` sit beside it. ``job.json`` is the
``JobRequest``; its payload is a ``PackJob`` (``payload_type`` ``khai.core.cv.payloads.OPERATION_TYPE``) whose
relative paths resolve against ``--inputs`` (inputs staged by sha256) and ``--outputs``; every data path must sit
under a mounted root (``packs.container.roots``; ``sealed`` only for a final benchmark Job) or the Job's own
directories. One of three things runs:

* a runner component (``options.component``): its request goes to the component (``runtime.jobs``), its result
  document is written as an object and named by ``result.json``'s ``report``;
* a dataset service (a plug-in's, ``plugins.registries().services``: probe, profile, snapshot, check_disjoint,
  check_embeddings), the same way;
* a native flow (``flows``, the model's own operation) on the job's paths.

While it runs, the work's loops tick the Job's ``runtime.progress.Progress``: rate-limited lines in ``progress.jsonl``,
and a cooperative stop once ``cancel`` exists or the request's ``deadline`` passed (exit ``Exit.CANCELLED``).

Every decision value the work uses comes from the Job (``resolved``: ``options.methods`` ..., ``scoring``),
resolved by the host; the image's khai.core defaults are read only for worker-local settings that describe this image
(``settings``: the mount roots, the progress rate, the cancel poll; ``check``'s timeouts), lazily. ``describe`` reports
the khai.core version and the CV contract version (``capabilities.versions``) so the host can refuse an incompatible
image before any Job.

Into ``--outputs`` it writes ``result.json`` (``PackResult``; otherwise ``JobFailure``: status ``failed`` or
``cancelled`` and the typed error; both with the container contract, ``usage`` and, when the host set
``KHAI_IMAGE_DIGEST``, the image digest), ``operation.log`` and, last, ``manifest.json``: the idempotency key, the exit
code and every complete output file (path, kind, size, sha256, schema). A repeated run of the same key finds the
manifest and returns its exit code without running again, unless that run was cancelled.
"""
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import khai.core
import khai.op
from khai.core.cv.container import (
    CONTRACT_VERSION,
    CV_CONTRACT,
    DOMAIN,
    ENTRYPOINT,
    EXIT_CODES,
    IMAGE_DIGEST_ENV,
    JOB_FILE,
    JOB_STATES,
    LOG_FILE,
    MANIFEST_FILE,
    MANIFESTS,
    RESULT_FILE,
    VERBS,
    VERSIONS,
    CheckResult,
    Describe,
    Exit,
    JobFailure,
    JobRequest,
    Root,
    Stage,
    parse_time,
)
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.loading import optional_module
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema import CONTRACT_VERSION as PACK_CONTRACT_VERSION
from khai.core.cv.schema.packs import WORKER_MODULE, OutputFile, PackJob, PackResult, WorkerVerb
from khai.core.cv.validation import PENDING_PREFIX, READ_CHUNK_BYTES, atomic_json
from khai.core.cv.vocab import OPERATION_MODULE, ArtifactSchema, Device, ErrorCode, Operation, OpStatus
from khai.core.errors import KhaiError, ValidationError
from khai.op import flows, plugins, registry
from khai.op.environment import nvidia_gpus
from khai.op.jobs import JobArtifacts, JobContext, invoke
from khai.op.jobs.jobs import OBJECTS_DIR, pack_directory
from khai.op.loader import discover, load_manifest
from khai.op.progress import Cancelled, Pace, Progress, active
from khai.op.resolved import Resolved

COMPONENT_OPTION = "component"                 # PackJob.options: the runner component a Job runs
DATA_FIELDS = ("dataset", "training", "validation", "pool")   # PackJob fields holding {manifest, images} paths
COMPONENT_OPERATIONS = (Operation.ANALYZE, Operation.MINE, Operation.PROFILE, Operation.MEASURE, Operation.DISTILL,
                        Operation.QUANTIZE, Operation.EDIT_GRAPH, Operation.COMPILE, Operation.RUN_ENGINE,
                        Operation.BUILD_PLUGIN, Operation.PROFILE_ENGINE,
                        Operation.PROFILE_KERNELS, Operation.GENERATE)  # the operations runner components run as
KINDS = {ArtifactSchema.CHECKPOINT: "checkpoint", ArtifactSchema.TRAINING_STATE: "checkpoint", ArtifactSchema.ONNX_MODEL: "model",
         ArtifactSchema.ONNX_DATA: "model", ArtifactSchema.DATASET: "dataset", ArtifactSchema.DATASET_FILE: "dataset",
         ArtifactSchema.PREDICTIONS: "predictions", ArtifactSchema.OPERATION_LOG: "log",
         ArtifactSchema.TRACKING: "log"}   # schema -> ArtifactRef.kind
NAMED_SCHEMAS = {LOG_FILE: ArtifactSchema.OPERATION_LOG, OutputFile.CHECKPOINT.value: ArtifactSchema.CHECKPOINT,
                 OutputFile.TRAINING_STATE.value: ArtifactSchema.TRAINING_STATE}   # output file name -> schema
SUFFIX_SCHEMAS = ((".onnx", ArtifactSchema.ONNX_MODEL), (".onnx.data", ArtifactSchema.ONNX_DATA),
                  (".json", ArtifactSchema.JSON), (".jsonl", ArtifactSchema.JSON))   # else a dataset file
REQUEST_VERSION = 1                            # the JobRequest version this image reads
EXIT_STATUS = {Exit.SUCCEEDED: OpStatus.SUCCEEDED, Exit.CANCELLED: OpStatus.CANCELLED}   # else: failed
ALL_DEVICES, NO_DEVICES = "all", frozenset({"", "none", "void", "-1"})   # *_VISIBLE_DEVICES: every GPU / none
LOG = logging.getLogger(__name__)
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"  # a Job's log records on its stderr (the worker adds the time)


@dataclass(frozen=True)
class JobPaths:
    """``khai-op run``'s arguments: the job file, the staged inputs and the outputs directory. The job file's directory
    is the Job's: its ``progress.jsonl`` and ``cancel`` sit there.
    """

    job: Path
    inputs: Path
    outputs: Path

    @property
    def directory(self) -> Path:
        """The Job's directory (the job file's): its ``progress.jsonl`` and ``cancel`` sit there."""
        return self.job.parent


def settings() -> Mapping[str, Any]:
    """This image's container settings (``packs.container`` of its khai.core defaults): the mount roots, the progress
    rate, the cancel poll and the idle heartbeat.
    """
    return load_defaults()["packs"]["container"]


def places(paths: JobPaths, request: JobRequest, roots: Mapping[str, str]) -> tuple[Path, ...]:
    """Where a Job's data paths may point: the mounted ``roots`` (``sealed`` only for a final benchmark Job) and the
    Job's own directories.
    """
    mounts = [Path(roots[name]) for name in Root.values() if name != Root.SEALED or request.stage == Stage.FINAL_BENCHMARK]
    return (*mounts, paths.directory, paths.inputs, paths.outputs)


def require_inside(job: Mapping[str, Any], allowed: Sequence[Path]) -> None:
    """A usage error unless every data path of the native ``job`` (checkpoint, output, datasets) sits under one of
    ``allowed``.
    """
    values = [job["checkpoint"], job["output"], *(value for field in DATA_FIELDS if field in job for value in job[field].values())]
    for value in filter(None, values):
        if not any(Path(value).resolve().is_relative_to(place.resolve()) for place in allowed):
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"{value} is outside the mounted roots and the Job's directories")


def _resolve(value: str, root: Path) -> str:
    """A job path: relative ones resolve against ``root``."""
    return value if not value or Path(value).is_absolute() else str((root / value).resolve())


def native_job(job: Mapping[str, Any], paths: JobPaths) -> dict[str, Any]:
    """The PackJob with its paths resolved: ``pack`` to a pack folder, data and the checkpoint against the inputs, the
    output against the outputs.
    """
    resolved = {**job, "pack": str(pack_directory(job)), "checkpoint": _resolve(job["checkpoint"], paths.inputs),
                "output": _resolve(job["output"], paths.outputs)}
    for field in DATA_FIELDS:
        if field in job:
            resolved[field] = {key: _resolve(value, paths.inputs) for key, value in job[field].items()}
    return resolved


def _answer(job: Mapping[str, Any], artifacts: JobArtifacts, document: Any) -> dict[str, Any]:
    """Write a component's or a service's result document as an object; ``result.json`` names it (``report``)."""
    reference = artifacts.put_json(document, ArtifactSchema.RESULT)
    profiles = (job.get("options") or {}).get("task_profiles") or [""]
    return {"contract_version": PACK_CONTRACT_VERSION, "operation": job["operation"], "model": job["model"],
            "task_profile": profiles[0], "status": OpStatus.SUCCEEDED.value, "report": f"{OBJECTS_DIR}/{reference['sha256']}"}


def execute(job: Mapping[str, Any], paths: JobPaths, allowed: Sequence[Path]) -> tuple[dict[str, Any], dict[str, str]]:
    """Run one PackJob whose data paths sit under ``allowed``; returns ``(PackResult, {sha256: schema} of the objects
    it wrote)``.
    """
    options = job.get("options") or {}
    artifacts = JobArtifacts(paths.inputs, paths.outputs)
    active_operations = {operation for plugin in plugins.active() for operation in plugin.operations}
    if Operation(job["operation"]) not in active_operations:
        stacks = ", ".join(plugin.name for plugin in plugins.active())
        raise ValidationError(ErrorCode.UNSUPPORTED_OPERATION.value,
                              f"Operation {job['operation']} is not offered by the active stacks ({stacks})")
    if COMPONENT_OPTION in options:
        with tempfile.TemporaryDirectory() as workspace:
            context = JobContext(artifacts, Path(workspace), resolved=Resolved.of(job))
            result = _answer(job, artifacts, invoke(job, context))
    elif job["operation"] in plugins.registries().services:
        result = _answer(job, artifacts, plugins.registries().services[Operation(job["operation"])](options, artifacts))
    else:
        resolved = native_job(job, paths)
        require_inside(resolved, allowed)
        if Path(resolved["output"]) != paths.outputs.resolve():
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, "A native Job writes into --outputs (output: \".\")")
        result = flows.run(resolved)
    return result, artifacts.schemas


def _schema(relative: str, objects: Mapping[str, str]) -> str:
    """The ``ArtifactSchema`` of one output file: an object's recorded schema, else the operation log, the experiment
    tracker's files, the checkpoint, the training state, an ONNX graph or its external data, JSON (``.json`` /
    ``.jsonl``) or a dataset file.
    """
    name = Path(relative).name
    if relative.startswith(f"{OBJECTS_DIR}/") and name in objects:
        return objects[name]
    if relative.startswith(f"{OutputFile.TRACKING.value}/"):
        return ArtifactSchema.TRACKING.value
    if name in NAMED_SCHEMAS:
        return NAMED_SCHEMAS[name].value
    return next((schema.value for suffix, schema in SUFFIX_SCHEMAS if name.endswith(suffix)), ArtifactSchema.DATASET_FILE.value)


@dataclass(frozen=True)
class JobOutcome:
    """How a Job ended: its exit code and the schema of every object it wrote (by sha256)."""

    exit_code: Exit
    objects: Mapping[str, str]


def _sha256(path: Path) -> str:
    """The sha256 of a file, read in chunks (exported graphs and checkpoints are large)."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(paths: JobPaths, request: JobRequest, outcome: JobOutcome) -> dict[str, Any]:
    """``manifest.json``: every complete output file (path, kind, size, sha256, schema), written last."""
    files = []
    for path in sorted(p for p in paths.outputs.rglob("*") if p.is_file()):
        relative = path.relative_to(paths.outputs).as_posix()
        if relative == MANIFEST_FILE or path.name.startswith(PENDING_PREFIX):
            continue
        schema = _schema(relative, outcome.objects)
        files.append({"path": relative, "kind": KINDS.get(schema, "report"), "size": path.stat().st_size,
                      "sha256": _sha256(path), "schema": schema})
    manifest = {"idempotency_key": request.idempotency_key, "operation": request.operation,
                "exit_code": int(outcome.exit_code), "files": files}
    atomic_json(paths.outputs / MANIFEST_FILE, manifest)
    return manifest


def _failure(error: KhaiError) -> Exit:
    """The exit code of a typed failure: cancelled, not implemented, usage (``invalid_arguments``), else failed."""
    if isinstance(error, Cancelled):
        return Exit.CANCELLED
    if error.code == ErrorCode.NOT_IMPLEMENTED:
        return Exit.NOT_IMPLEMENTED
    return Exit.USAGE if error.code == ErrorCode.INVALID_ARGUMENTS else Exit.FAILED


def visible_gpus() -> int:
    """The GPUs this process may use: ``CUDA_VISIBLE_DEVICES``, else ``NVIDIA_VISIBLE_DEVICES`` (``all``: every GPU
    torch counts); none when neither names one.
    """
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("NVIDIA_VISIBLE_DEVICES", "")).strip()
    if devices in NO_DEVICES:
        return 0
    if devices == ALL_DEVICES:
        try:
            torch = optional_module("torch")
            if torch is None:
                raise ImportError("torch is not installed")
            return torch.cuda.device_count()
        except ImportError:   # no torch here: ask the driver
            return len(nvidia_gpus()[0])
        except Exception:   # no driver: nothing to count on
            return 0
    return len([device for device in devices.split(",") if device.strip()])


def _stamp(document: Mapping[str, Any], started: float) -> dict[str, Any]:
    """``document`` with the container contract, what the Job used since ``started`` (monotonic seconds: wall time,
    GPU-seconds = wall time x visible GPUs) and, when the host set it, the image digest.
    """
    wall = time.monotonic() - started
    image = os.environ.get(IMAGE_DIGEST_ENV)
    return {**document, "container_contract": CONTRACT_VERSION, **({"image": image} if image else {}),
            "usage": {"gpu_seconds": round(wall * visible_gpus(), 3), "wall_seconds": round(wall, 3)}}


def _write_failure(paths: JobPaths, error: KhaiError, started: float) -> None:
    """``result.json`` of a Job that did not succeed (``JobFailure``)."""
    status = OpStatus.CANCELLED if isinstance(error, Cancelled) else OpStatus.FAILED
    failure = _stamp({"status": status.value, "error": error.info.to_dict()}, started)
    atomic_json(paths.outputs / RESULT_FILE, JobFailure.check(failure, "result"))


def _pace(request: JobRequest, values: Mapping[str, Any]) -> Pace:
    """The Job's progress rate (the request's, else the image's), cancel poll and deadline."""
    deadline = None if request.deadline is None else parse_time(request.deadline)
    return Pace(request.progress_every_s or values["progress_every_s"], values["cancel_poll_s"], deadline)


def _previous(paths: JobPaths, request: JobRequest) -> Exit | None:
    """The exit code of an earlier run of the same key (None: none, or it was cancelled and runs again)."""
    manifest = paths.outputs / MANIFEST_FILE
    if not manifest.is_file():
        return None
    written = json.loads(manifest.read_text())
    same = written["idempotency_key"] == request.idempotency_key and written["exit_code"] != Exit.CANCELLED
    return Exit(written["exit_code"]) if same else None


def run(paths: JobPaths, values: Mapping[str, Any]) -> Exit:
    """``khai-op run``: one operation, its outputs and their manifest, its progress beside its job file. Idempotent by
    the request's key. ``values``: this image's container settings (``settings()``).

    Returns the exit code. Any failure becomes a typed ``result.json`` (``JobFailure``); a job file that cannot be read
    or parsed exits ``Exit.USAGE`` before any progress or manifest is written. The root logger writes
    ``operation.log`` while the operation runs, and the same records to the process's own stderr (``LOG_FORMAT``), which
    the worker reads as the Job's output and writes to its log (``journalctl -u khai-worker``).
    """
    paths.outputs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        request = JobRequest.parse(json.loads(paths.job.read_text()), JOB_FILE)
    except (OSError, ValueError) as error:
        _write_failure(paths, ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)), started)
        return Exit.USAGE
    previous = _previous(paths, request)
    if previous is not None:
        return previous
    progress = Progress(paths.directory, _pace(request, values))
    handler, root = logging.FileHandler(paths.outputs / LOG_FILE), logging.getLogger()
    root.addHandler(handler)
    # sys.__stderr__: a native operation redirects sys.stderr into its own log while it runs
    echo = logging.StreamHandler(sys.__stderr__) if sys.__stderr__ is not None else None
    if echo is not None:
        echo.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(echo)
    root.setLevel(logging.INFO)                   # one Job per process: its log is the operation's
    objects, code = {}, Exit.SUCCEEDED
    try:
        LOG.info("operation %s (%s), key %s", request.operation, request.stage, request.idempotency_key)
        if request.payload_type != OPERATION_TYPE or request.version != REQUEST_VERSION:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"Unsupported payload {request.payload_type} v{request.version}")
        job = PackJob.check(request.payload, "operation payload")
        with active(progress):
            progress.check()
            result, objects = execute(job, paths, places(paths, request, values["roots"]))
        atomic_json(paths.outputs / RESULT_FILE, PackResult.check(_stamp(result, started), "result"))
    except KhaiError as error:
        code = _failure(error)
        _write_failure(paths, error, started)
    except Exception as error:   # the Job's boundary: any failure in pack code becomes a typed result and an exit code
        code = Exit.FAILED
        _write_failure(paths, KhaiError(ErrorCode.OP_FAILED.value, str(error)), started)
    finally:
        LOG.info("exit %s", int(code))
        root.removeHandler(handler)
        handler.close()
        if echo is not None:
            root.removeHandler(echo)
    progress.finish(EXIT_STATUS.get(code, OpStatus.FAILED).value)
    write_manifest(paths, request, JobOutcome(code, objects))
    return code


class _Stop(Exception):
    """SIGTERM or SIGINT reached ``idle``."""


def _stop(signum: int, frame: Any) -> None:
    """The SIGTERM / SIGINT handler of ``idle``: end its wait."""
    raise _Stop


def idle(heartbeat: Path | None, values: Mapping[str, Any]) -> Exit:
    """``khai-op idle``: the Project container's startup command. One JSON ready line, then it waits (touching
    ``heartbeat`` every ``values["heartbeat_s"]`` seconds when given) until SIGTERM or SIGINT and exits 0. It runs no
    work: Jobs are ``khai-op run`` processes beside it.
    """
    try:
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        if heartbeat is not None:
            heartbeat.touch()
        print(json.dumps({"ready": True, "contract": CONTRACT_VERSION, "image": os.environ.get(IMAGE_DIGEST_ENV)}), flush=True)
        while True:
            time.sleep(values["heartbeat_s"])
            if heartbeat is not None:
                with suppress(OSError):   # a heartbeat that cannot be touched is the host's to notice
                    heartbeat.touch()
    except _Stop:
        return Exit.SUCCEEDED
    except OSError as error:
        print(json.dumps({"ready": False, "error": str(error)}), file=sys.stderr, flush=True)
        return Exit.USAGE


def operations() -> dict[str, int]:
    """The operations this image runs (native flows, dataset services, component operations), each at the CV
    contract version (``khai.core.cv.schema.CONTRACT_VERSION``).
    """
    names = {operation for plugin in plugins.active() for operation in plugin.operations}
    return {name.value: PACK_CONTRACT_VERSION for name in sorted(names)}


def stacks() -> dict[str, Any]:
    """The active plug-ins: ``{stack name: {operation: [method names]}}`` — the methods registered for each
    operation's module (``vocab.OPERATION_MODULE``; operations without a module list ``[]``).
    """
    def stack_methods(plugin):
        package = plugin.register.__module__.rpartition(".")[0]
        return {(method.module, method.name) for method in registry.methods()
                if method.__module__ == package or method.__module__.startswith(package + ".")}
    return {plugin.name: {operation.value: sorted(name for module, name in stack_methods(plugin)
                                                if module == OPERATION_MODULE.get(operation))
                          for operation in sorted(plugin.operations, key=lambda op: op.value)}
            for plugin in plugins.active()}


def versions() -> dict[str, Any]:
    """What this image was built from: the khai.core version and the CV contract version
    (``khai.core.cv.schema``); the khai.op version is the document's ``version``.
    """
    versions = {"khai.core": khai.core.__version__, CV_CONTRACT: PACK_CONTRACT_VERSION}
    return {**versions, **plugins.active_distributions()}


def describe() -> dict[str, Any]:
    """``khai-op describe``: the ``Describe`` document of this image (its models, its exit codes and versions
    under ``capabilities``).
    """
    manifests = {model: load_manifest(pack) for model, pack in sorted(discover().items())}
    document = {"container_contract": CONTRACT_VERSION, "domain": DOMAIN, "entrypoint": ENTRYPOINT,
                "version": khai.op.__version__, "verbs": dict(VERBS), "operations": operations(),
                "capabilities": {"payload_type": OPERATION_TYPE, "models": list(manifests), MANIFESTS: manifests,
                                 "stacks": stacks(), VERSIONS: versions(),
                                 "exit_codes": {str(int(code)): meaning for code, meaning in EXIT_CODES.items()},
                                 "job_states": dict(JOB_STATES)}}
    return dict(Describe.check(document, "describe"))


def _worker(verb: WorkerVerb, options: Mapping[str, str], timeout: float) -> tuple[dict[str, Any] | None, str]:
    """``(JSON answer, error)`` of one ``khai-op <verb>`` in a child process (an import or device crash stays there).
    The error tail length is worker-local (``runner.environment.error_tail_chars`` of the image's defaults).
    """
    argv = [sys.executable, "-m", WORKER_MODULE, verb.value, *(item for key, value in options.items() for item in (f"--{key}", value))]
    tail = load_defaults()["runner"]["environment"]["error_tail_chars"]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if completed.returncode != 0:
        return None, completed.stderr.strip()[-tail:] or f"exit {completed.returncode}"
    return json.loads(completed.stdout), ""


def check() -> tuple[CheckResult, ...]:
    """``khai-op check``: this image here — its runtime, the GPU, and each built-in model's self-check (in child
    processes, within ``runner.environment`` timeouts); the worker's half of the host's preflight. ``khai-op check``
    exits 0 when every required check passed, else 40 (``Exit.NOT_READY``). The timeouts are worker-local settings of
    this image (its defaults, read here).
    """
    settings = load_defaults()["runner"]["environment"]

    def result(name: str, problems: list[str], remediation: str) -> CheckResult:
        """The check ``name``: passed without ``problems``, else failed with them and the ``remediation``."""
        return CheckResult(name=name, ok=not problems, detail="; ".join(problems) or "ready",
                           remediation=remediation if problems else None)

    checks = [CheckResult(name="runtime", ok=True,
                          detail=f"python {sys.version.split()[0]}, khai.op {khai.op.__version__}")]
    probed, error = _worker(WorkerVerb.PROBE, {"requirements": json.dumps({"modules": [], "device": Device.CUDA.value})},
                            settings["probe_timeout_s"])
    blockers = [b["remediation"] for b in (probed or {}).get("blockers", [])] or ([error] if error else [])
    checks.append(result(f"device.{Device.CUDA.value}", blockers, "Check the driver and GPU access of this worker"))
    for model in sorted(discover()):
        answer, error = _worker(WorkerVerb.SELFCHECK, {"model": model}, settings["selfcheck_timeout_s"])
        problems = (answer or {}).get("blockers", []) or ([error] if error else [])
        checks.append(result(f"model.{model}", problems, "Install the model's runtime requirements in the image"))
    return tuple(checks)


__all__ = ["COMPONENT_OPERATIONS", "JobOutcome", "JobPaths", "check", "describe", "execute", "idle", "native_job",
           "operations", "places", "require_inside", "run", "settings", "versions", "visible_gpus", "write_manifest"]
