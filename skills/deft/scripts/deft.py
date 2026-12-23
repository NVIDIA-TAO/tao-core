#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the DEFT loop one step at a time, outside the KHAI gateway.

Every op step is one ``khai-op run`` Job in its gear image (``images.json``). Building a Job and the
host steps (route, keep-best, and the accumulate before train) run KHAI's own code in the pytorch
image, which ships the whole ``khai`` package, so a Job built here is the Job KHAI builds. One work
folder holds everything; every container sees it at /khai/jobs:

    deft.json            settings (init)
    binding.json         the bound model and the checked KPI (init)
    cas/<sha256>         every object a Job reads or wrote: the Jobs' --inputs
    jobs/<step>/         spec.json, job.json, progress.jsonl and outputs/ of one Job
    results/<step>.json  each step's result document; later steps name the step

Needs Python 3.10+ and Docker with the NVIDIA Container Toolkit. ``deft.py <command> -h`` for usage.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSIDE = "/khai/jobs"  # the work folder in every container
SCRIPTS = "/deft"  # this folder in the helper container
STEP = re.compile(r"^[a-z][a-z0-9-]{0,47}$")
NAMESPACE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")  # a generate namespace (KHAI: the segment name)
ROLES = ("proxy", "mining_pool", "benchmark", "training")
NO_GPU = ("data_services",)  # images whose ops use no GPU
CPU_OPS = ("generate",)  # ops of the other images that use no GPU (zimage_t2i_v2 runs its detector on the CPU)
REFERENCE = {"uri", "sha256", "schema"}


# --- files


def read(path):
    """The JSON value in ``path``."""
    return json.loads(Path(path).read_text())


def write(path, value):
    """``value`` as JSON in ``path``, written atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


def link(source, target):
    """``source`` as ``target``: a hard link, or a copy across filesystems."""
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def file_sha256(path):
    """The sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(text):
    """A JSON option: inline JSON, or ``@file``."""
    return read(text[1:]) if text.startswith("@") else json.loads(text)


# --- the work folder


def settings(work):
    """The work folder's settings (``init``)."""
    path = work / "deft.json"
    if not path.is_file():
        sys.exit(f"{work} has no deft.json: run `deft.py init` first")
    return read(path)


def result(work, step):
    """The result document of an earlier step."""
    path = work / "results" / f"{step}.json"
    if not path.is_file():
        sys.exit(f"no result for step {step!r}: {path} is missing")
    return read(path)


def data_step(role):
    """The step that snapshots a data role: ``data-proxy``, ``data-mining-pool``, ..."""
    return "data-" + role.replace("_", "-")


def has_data(work, role):
    """Whether a data role is snapshotted."""
    return (work / "results" / f"{data_step(role)}.json").is_file()


def dataset(work, role):
    """The snapshot reference of a data role (``deft.py data``)."""
    return result(work, data_step(role))["dataset"]


def checkpoint(work, step):
    """The checkpoint a step gives: a registered file (``checkpoint``), a train step or a keep-best
    step (the kept one)."""
    value = result(work, step).get("checkpoint")
    if not isinstance(value, dict):
        sys.exit(f"step {step!r} gives no checkpoint")
    return value


def evaluation(work, step):
    """The evaluation a step gives: an evaluate step's, or the one a keep-best step kept."""
    value = result(work, step)
    return value["evaluation"] if "accepted" in value else value


def new_step(work, s, step, force):
    """A new step's checked name; with ``force``, an earlier step of that name is removed first."""
    if not STEP.fullmatch(step):
        sys.exit(f"step name {step!r}: lowercase letters, digits and hyphens, from a letter, at most 48")
    folder, done = work / "jobs" / step, work / "results" / f"{step}.json"
    if folder.exists() or done.exists():
        if not force:
            sys.exit(f"step {step!r} exists: name the retry anew (e.g. {step}b) or pass --force")
        docker("rm", "-f", container(s, step), capture_output=True)
        shutil.rmtree(folder, ignore_errors=True)
        done.unlink(missing_ok=True)
    return step


# --- docker


def docker(*argv, **options):
    """Run the docker CLI (never through a shell)."""
    return subprocess.run(["docker", *argv], text=True, **options)


def mounts(work, s):
    """The work folder read-write at /khai/jobs; the data and models stores read-only."""
    argv = ["-v", f"{work}:{INSIDE}", "-v", f"{s['data']}:/khai/data:ro"]
    if s.get("models"):
        argv += ["-v", f"{s['models']}:/khai/models:ro"]
    return argv


def helper(work, s, *argv):
    """``deft.py in-image <argv>`` in the pytorch image (KHAI's code; no network, no GPU): the JSON
    answer it prints last."""
    process = docker(
        "run", "--rm", "--network", "none", "--user", s["user"], "-e", "HOME=/tmp", *mounts(work, s),
        "-v", f"{HERE}:{SCRIPTS}:ro", "--entrypoint", "python3", s["images"]["pytorch"],
        "-I", f"{SCRIPTS}/deft.py", "in-image", *argv, capture_output=True,
    )
    if process.returncode:
        sys.exit(f"in-image {argv[0]} failed:\n{process.stderr.strip()[-3000:]}")
    return json.loads(process.stdout.strip().splitlines()[-1])


def container(s, step):
    """The container name of a step's Job."""
    return f"deft-{s['work_id']}-{step}"


def host_gpus():
    """This machine's GPU indices as ``0,1,...`` (``nvidia-smi``), or None without it."""
    try:
        process = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                 capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return ",".join(process.stdout.split()) or None


def gpu_flags(gpus):
    """``--gpus`` for a device list, numbered 0..n-1 inside with ``CUDA_VISIBLE_DEVICES`` as KHAI
    does: the worker counts GPUs (``usage.gpu_seconds``) from it. With plain ``--gpus all`` the
    container sees ``NVIDIA_VISIBLE_DEVICES=void`` and the Jobs report no GPU seconds."""
    if gpus == "all":
        return ["--gpus", "all"]
    devices = [device for device in gpus.split(",") if device]
    visible = ",".join(str(index) for index in range(len(devices)))
    return ["--gpus", f'"device={",".join(devices)}"', "-e", f"CUDA_VISIBLE_DEVICES={visible}"]


CALLS = {"analyze": "gap_analysis", "generate": "synthetic"}  # the ops whose method may call endpoints


def endpoints(methods):
    """The ``api_key_env`` names a method's params give, and the endpoints (``base_url``) it names."""
    names, urls = set(), []

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "api_key_env" and child:
                    names.add(child)
                elif key == "base_url" and child:
                    urls.append(child)
                else:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(methods)
    return sorted(names), urls


def start(work, s, step, detach):
    """Run the prepared Job of ``step`` in its op's image; wait for it unless ``detach``."""
    job = read(work / "jobs" / step / "job.json")
    operation = job["operation"]
    key = s["operation_images"].get(operation, s["default_image"])
    image = s["images"][key]
    module = CALLS.get(operation)  # mine also carries gap_analysis params, but given a report it calls nothing
    methods = job["payload"].get("options", {}).get("methods", {})
    names, urls = endpoints(methods.get(module, {})) if module else ([], [])
    argv = ["run", "-d", "--name", container(s, step), "--init", "--user", s["user"], "-e", "HOME=/tmp",
            "--shm-size", s["shm_size"], "-e", f"KHAI_IMAGE_DIGEST={image.rsplit('@', 1)[-1]}"]
    if key not in NO_GPU and operation not in CPU_OPS and s["gpus"] != "none":
        argv += gpu_flags(s["gpus"])
    argv += ["--add-host", "host.docker.internal:host-gateway"] if urls else ["--network", "none"]
    for name in names:
        if name in os.environ:
            argv += ["-e", name]  # docker copies the value from this environment: never on the command line
        else:
            print(f"note: {name} is not set here: if the Job calls {', '.join(sorted(set(urls)))}, it sends no key")
    argv += [*mounts(work, s), "--entrypoint", "khai-op", image, "run",
             "--job", f"{INSIDE}/jobs/{step}/job.json", "--inputs", f"{INSIDE}/cas",
             "--outputs", f"{INSIDE}/jobs/{step}/outputs"]
    process = docker(*argv, capture_output=True)
    if process.returncode:
        sys.exit(f"docker could not start {step}:\n{process.stderr.strip()}")
    print(f"{step}: {operation} Job started in the {key} image (container {container(s, step)})", flush=True)
    if detach:
        print(f"{step}: wait for it with `deft.py wait --work {work} {step}`")
        return None
    return wait(work, s, step, None)


def progress(work, step):
    """The last progress line of a running Job, readable."""
    try:
        line = (work / "jobs" / step / "progress.jsonl").read_text().strip().splitlines()[-1]
        record = json.loads(line)
    except (OSError, IndexError, ValueError):
        return f"{step}: running"
    parts = [record.get("phase"),
             f"{record.get('step')}/{record.get('of')}" if record.get("of") else None,
             f"epoch {record['epoch']}" if record.get("epoch") is not None else None,
             json.dumps(record["metrics"]) if record.get("metrics") else None,
             record.get("message")]
    return f"{step}: " + " ".join(str(part) for part in parts if part)


def wait(work, s, step, timeout):
    """Wait for the Job of ``step`` (at most ``timeout`` seconds; None: until it ends), printing its
    progress each minute, then collect it. None while it still runs."""
    name = container(s, step)
    end = None if timeout is None else time.monotonic() + timeout
    while True:
        left = 60.0 if end is None else min(60.0, end - time.monotonic())
        try:
            process = docker("wait", name, capture_output=True, timeout=max(left, 1.0))
        except subprocess.TimeoutExpired:
            print(progress(work, step), flush=True)
            if end is not None and time.monotonic() >= end:
                print(f"{step}: still running; `deft.py wait` again or `deft.py cancel` it")
                return None
            continue
        if process.returncode:
            if (work / "results" / f"{step}.json").is_file():
                return show(step, result(work, step))
            if (work / "jobs" / step / "outputs" / "result.json").is_file():
                return collect(work, step, None)
            sys.exit(f"{step}: no container {name}: {process.stderr.strip()}")
        code = int(process.stdout.strip())
        logs = docker("logs", name, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (work / "jobs" / step / "container.log").write_text(logs.stdout or "")  # a method's own output is only here
        docker("rm", name, capture_output=True)
        return collect(work, step, code)


def collect(work, step, code):
    """An ended Job's outputs into ``cas/`` and, when it succeeded, its result document into
    ``results/<step>.json``."""
    outputs = work / "jobs" / step / "outputs"
    objects = outputs / "objects"
    for item in sorted(objects.iterdir()) if objects.is_dir() else ():
        link(item, work / "cas" / item.name)
    if not (outputs / "result.json").is_file():
        sys.exit(f"{step}: the Job exited {code} without result.json\n{log_tail(work / 'jobs' / step)}")
    ended = read(outputs / "result.json")
    if ended.get("status") != "succeeded":
        error = ended.get("error") or {}
        sys.exit(f"{step}: {ended.get('status')} (exit {code}) {error.get('code')}: {error.get('message')}\n"
                 f"{log_tail(work / 'jobs' / step)}")
    document = read(outputs / ended["report"]) if ended.get("report") else ended
    write(work / "results" / f"{step}.json", document)
    print(f"{step}: succeeded in {ended.get('usage', {}).get('wall_seconds', 0):.1f} s")
    return show(step, document)


def log_tail(folder, lines=25):
    """The last lines of a Job's log: the container's output (``container.log``, which holds
    operation.log and a method's own output), else ``outputs/operation.log``."""
    for path in (folder / "container.log", folder / "outputs" / "operation.log"):
        if path.is_file() and path.stat().st_size:
            return f"{path.relative_to(folder.parent.parent)} ends:\n" + "\n".join(
                path.read_text(errors="replace").splitlines()[-lines:])
    return "(no log)"


def compact(value, depth=0):
    """``value`` shortened for reading: references as ``<schema sha256[:12]>``, long lists cut."""
    if isinstance(value, dict):
        if set(value) == REFERENCE:
            return f"<{value['schema']} {value['sha256'][:12]}>"
        if depth >= 4:
            return f"{{{len(value)} keys}}"
        return {key: compact(child, depth + 1) for key, child in value.items()}
    if isinstance(value, list):
        if len(value) > 6:
            return [compact(child, depth + 1) for child in value[:3]] + [f"... {len(value)} items"]
        return [compact(child, depth + 1) for child in value]
    if isinstance(value, str) and len(value) > 160:
        return value[:160] + "..."
    return value


def show(step, document):
    """Print a step's result, shortened."""
    print(f"results/{step}.json:")
    print(json.dumps(compact(document), indent=1)[:8000])
    return document


def run_step(work, s, step, spec, detach=False):
    """Prepare one Job step with KHAI's code (``spec.json`` -> ``job.json``) and run it. A mine or
    generate step the routing sends nothing gets KHAI's empty result, without a Job."""
    write(work / "jobs" / step / "spec.json", spec)
    answer = helper(work, s, "prepare", step)
    if answer.get("unrouted"):
        print(f"{step}: no Job: {answer['reason']}")
        return show(step, result(work, step))
    print(f"{step}: job.json ready ({answer['inputs']} inputs in cas/)")
    return start(work, s, step, detach)


def step_method(args, module):
    """A step's method override ``{module: {name, params}}`` (``--method``, ``--params``)."""
    if not args.method and not args.params:
        return {}
    return {module: {"name": args.method, "params": json_value(args.params) if args.params else {}}}


def inside_data(s, path):
    """A dataset folder as the containers see it, under /khai/data."""
    root = Path(s["data"])
    folder = Path(path) if Path(path).is_absolute() else root / path
    folder = folder.resolve() if folder.exists() else folder
    try:
        relative = folder.relative_to(root)
    except ValueError:
        sys.exit(f"{path} is not under the data root {root}")
    if not (root / relative).is_dir():
        sys.exit(f"{root / relative} is not a folder")
    return f"/khai/data/{relative.as_posix()}"


# --- commands


def cmd_init(args):
    work = Path(args.work).resolve()
    (work / "cas").mkdir(parents=True, exist_ok=True)
    pins = read(args.images) if args.images else read(HERE / "images.json")
    work_id = hashlib.sha256(str(work).encode()).hexdigest()[:8]
    gpus = args.gpus
    if gpus == "all":
        gpus = host_gpus() or "all"
        if gpus == "all":
            print("note: nvidia-smi not found: the Jobs see every GPU but report no GPU seconds; pass --gpus 0,1,...")
    s = {
        "work_id": work_id,
        "plan_id": f"deft-{work_id}",
        "images": pins["images"],
        "operation_images": pins["operation_images"],
        "default_image": pins["default_image"],
        "data": str(Path(args.data).resolve()),
        "models": str(Path(args.models).resolve()) if args.models else None,
        "user": args.user or f"{os.getuid()}:{os.getgid()}",
        "gpus": gpus,
        "shm_size": args.shm_size,
        "model": args.model,
        "config": json_value(args.config) if args.config else {},
        "methods": json_value(args.methods) if args.methods else {},
        "kpi": json_value(args.kpi) if args.kpi else None,
    }
    write(work / "deft.json", s)
    print(json.dumps(helper(work, s, "bind"), indent=1))
    print(f"work folder ready: {work}")


def cmd_checkpoint(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    path = Path(args.path).resolve()
    digest = file_sha256(path)
    link(path, work / "cas" / digest)
    reference = {"uri": f"file://{INSIDE}/cas/{digest}", "sha256": digest, "schema": "model-checkpoint"}
    write(work / "results" / f"{step}.json", {"checkpoint": reference})
    print(f"{step}: {path.name} is checkpoint {digest[:12]} in cas/")


def cmd_data(args):
    work = Path(args.work).resolve()
    s = settings(work)
    location = inside_data(s, args.path)
    probe_step = new_step(work, s, f"{data_step(args.role)}-probe", args.force)
    snapshot_step = new_step(work, s, data_step(args.role), args.force)
    probe = run_step(work, s, probe_step, {"operation": "probe", "stage": "planning", "options": {
        "uri": location, "call_id": f"cmd_{uuid.uuid4().hex}"}})
    issues = [issue.get("code") for issue in probe.get("issues") or []]
    if probe.get("reachable") is False or "no_images" in issues:
        sys.exit(f"{location} cannot be snapshotted: {', '.join(issues) or 'unreachable'}")
    data_format = args.format or read(work / "binding.json")["data_format"]
    run_step(work, s, snapshot_step, {"operation": "snapshot", "stage": "planning", "options": {
        "location": location, "role": args.role, "format": data_format, "listing": probe.get("listing")}})


def cmd_check_disjoint(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    roles = {role: dataset(work, role) for role in ROLES if has_data(work, role)}
    if len(roles) < 2:
        sys.exit("snapshot at least two roles first (`deft.py data`)")
    run_step(work, s, step, {"operation": "check_disjoint", "stage": "planning", "options": {
        "datasets": roles, "format": read(work / "binding.json")["data_format"]}})


def cmd_evaluate(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    request = {"schema_version": 1, "checkpoint": checkpoint(work, args.checkpoint),
               "dataset": dataset(work, args.role), "dataset_role": args.role}
    run_step(work, s, step, {"operation": "evaluate", "component": f"evaluate.{s['model']}",
                             "request": request}, args.detach)


def cmd_analyze(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    request = dict(evaluation(work, args.evaluation)["analysis_request"])
    history = {}  # the round options KHAI gives astra_attribute in a round (in-image: astra only)
    if args.round is not None:
        history["round"] = args.round
        history["pool_used"] = 0.0  # nothing trained yet; --trained gives the share trained so far
    if args.previous:
        ledger = (result(work, args.previous).get("provenance") or {}).get("ledger")
        if ledger is None:
            sys.exit(f"step {args.previous!r} wrote no root-cause ledger (only astra_attribute does)")
        history["previous_ledger"] = ledger
    if args.trained:
        rows = result(work, data_step("mining_pool"))["profile"]["sample_count"]
        history["pool_used"] = min(1.0, result(work, args.trained)["count"] / rows)
    analyzer = read(work / "binding.json")["analyzer"]
    run_step(work, s, step, {"operation": "analyze", "component": analyzer, "request": request,
                             "history": history, "methods": step_method(args, "gap_analysis")}, args.detach)


def cmd_route(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    result(work, args.analysis)
    answer = helper(work, s, "route", step, args.analysis, *(["--mine-only"] if args.mine_only else []))
    show(step, result(work, step))
    choice = answer.get("choice") or {}
    print(f"{step}: status {answer['status']}; actions {choice.get('actions')}: {choice.get('reason')}")
    if answer.get("stop"):
        print(f"{step}: STOP this round: {answer['stop']}")


def cmd_mine(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    analysis = result(work, args.analysis)
    request = {
        "schema_version": 1,
        "checkpoint": checkpoint(work, args.checkpoint),
        "proxy": dataset(work, "proxy"),
        "pool": dataset(work, "mining_pool"),
        "heldout": [dataset(work, "benchmark")] if has_data(work, "benchmark") else [],
        "configuration": None,  # in-image: the mining method's configuration, as KHAI sets it
        "exclude": [list(result(work, args.exclude)["sample_ids"])] if args.exclude else [],
        "report": analysis["provenance"]["report"],
        "routing": result(work, args.routing),
    }
    if args.embeddings:
        request["embeddings"] = evaluation(work, args.embeddings)["embeddings"]
    run_step(work, s, step, {"operation": "mine", "component": f"mine.{s['model']}", "request": request,
                             "methods": step_method(args, "mining")}, args.detach)


def cmd_generate(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    namespace = args.namespace or step
    if not NAMESPACE.fullmatch(namespace):
        sys.exit(f"namespace {namespace!r}: lowercase letters, digits and hyphens, at most 32")
    request = {"schema_version": 1, "routing": result(work, args.routing), "namespace": namespace}
    run_step(work, s, step, {"operation": "generate", "component": "generate.synthetic", "request": request,
                             "methods": step_method(args, "synthetic")}, args.detach)


def cmd_train(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    selection = new_step(work, s, f"{step}-selection", args.force)
    answer = helper(work, s, "accumulate", selection, *args.selection)
    print(f"{selection}: {answer['count']} pool samples to train on")
    request = {"schema_version": 1, "checkpoint": checkpoint(work, args.checkpoint),
               "validation": dataset(work, "proxy"), "pool": dataset(work, "mining_pool"),
               "selection": result(work, selection)}
    generated = [result(work, name) for name in args.generated or ()]
    if generated:
        request["generated"] = generated
    if args.epochs is not None:
        request["epochs"] = args.epochs
    if args.hyperparameters:
        request["hyperparameters"] = json_value(args.hyperparameters)
    run_step(work, s, step, {"operation": "train", "component": f"train.{s['model']}", "request": request},
             args.detach)


def cmd_keep_best(args):
    work = Path(args.work).resolve()
    s = settings(work)
    step = new_step(work, s, args.name, args.force)
    evaluation(work, args.previous), evaluation(work, args.candidate)
    answer = helper(work, s, "keep-best", step, args.previous, args.candidate)
    verdict = "kept the candidate" if answer["accepted"] else "kept the previous checkpoint"
    print(f"{step}: {verdict}; kept metrics {json.dumps(answer['metrics'])}; KPI met: {answer['kpi_met']}")


def cmd_run(args):
    work = Path(args.work).resolve()
    s = settings(work)
    answer = helper(work, s, "check", args.step)
    print(f"{args.step}: job.json reads {answer['inputs']} objects, all in cas/")
    start(work, s, args.step, args.detach)


def cmd_wait(args):
    work = Path(args.work).resolve()
    wait(work, settings(work), args.step, args.timeout)


def cmd_cancel(args):
    work = Path(args.work).resolve()
    (work / "jobs" / args.step / "cancel").touch()
    print(f"{args.step}: asked to stop at its next safe point (the Job then exits 10); `deft.py wait` for it")


def cmd_show(args):
    work = Path(args.work).resolve()
    path = work / "results" / f"{args.step}.json"
    if path.is_file():
        show(args.step, read(path))
    else:
        print(progress(work, args.step))


def cmd_usage(args):
    work = Path(args.work).resolve()
    totals = [0.0, 0.0]
    for path in sorted((work / "jobs").glob("*/outputs/result.json"), key=lambda path: path.stat().st_mtime):
        ended = read(path)
        used = ended.get("usage") or {}
        wall, gpu = used.get("wall_seconds", 0.0), used.get("gpu_seconds", 0.0)
        totals = [totals[0] + wall, totals[1] + gpu]
        print(f"{path.parent.parent.name:32} {ended.get('status', ''):10} {wall:9.1f} s wall {gpu / 3600:8.3f} GPU h")
    print(f"{'total':43} {totals[0]:9.1f} s wall {totals[1] / 3600:8.3f} GPU h")


def parser():
    """The command line."""
    top = argparse.ArgumentParser(prog="deft.py", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = top.add_subparsers(dest="command", required=True)

    def command(name, func, text, step=True, detach=False, method=None):
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--work", default=os.environ.get("DEFT_WORK"), required="DEFT_WORK" not in os.environ,
                         help="the work folder (default: $DEFT_WORK)")
        if step:
            sub.add_argument("--name", required=True, help="this step's name: its result is results/<name>.json")
            sub.add_argument("--force", action="store_true", help="replace an earlier step of this name")
        if detach:
            sub.add_argument("--detach", action="store_true", help="start the Job and return; then `wait` for it")
        if method:
            sub.add_argument("--method", help=f"the {method} method for this step (default: the work's)")
            sub.add_argument("--params", help="that method's params over its defaults: JSON or @file")
        sub.set_defaults(func=func)
        return sub

    sub = command("init", cmd_init, "Create the work folder: settings, the bound model, the checked KPI.", step=False)
    sub.add_argument("--data", required=True, help="host folder mounted read-only at /khai/data (the datasets)")
    sub.add_argument("--models", help="host folder mounted read-only at /khai/models (model weights)")
    sub.add_argument("--model", default="siglip2-pas", help="the built-in model id (khai-op list)")
    sub.add_argument("--config", help="binding config over the model's defaults: JSON or @file")
    sub.add_argument("--methods", help="{module: {name, params}} for gap_analysis, mining, synthetic: JSON or @file")
    sub.add_argument("--kpi", help='{"objectives": [{"metric", "target"}]}: JSON or @file (default: rank only)')
    sub.add_argument("--gpus", default="all",
                     help="all (every GPU nvidia-smi lists), none, or a device list like 0,1 (default all)")
    sub.add_argument("--user", help="uid:gid the containers run as (default: yours)")
    sub.add_argument("--shm-size", default="8g", help="shared memory of the Jobs (default 8g, as KHAI)")
    sub.add_argument("--images", help="an images.json to use instead of this folder's")

    sub = command("checkpoint", cmd_checkpoint, "Register a checkpoint file (e.g. the start checkpoint) as a step.")
    sub.add_argument("--path", required=True, help="the checkpoint file")

    sub = command("data", cmd_data, "Probe and snapshot one data role's folder "
                  "(steps data-<role>-probe and data-<role>; _ becomes -).", step=False)
    sub.add_argument("--role", required=True, choices=ROLES)
    sub.add_argument("--path", required=True, help="the role's folder, under the data root")
    sub.add_argument("--format", help="dataset format (default: the model's, e.g. retrieval.identities)")
    sub.add_argument("--force", action="store_true", help="snapshot the role again")

    command("check-disjoint", cmd_check_disjoint, "Check that the snapshotted roles share no sample and no image.")

    sub = command("evaluate", cmd_evaluate, "Evaluate a checkpoint on the proxy set (pytorch image, GPU).",
                  detach=True)
    sub.add_argument("--checkpoint", required=True, help="a checkpoint, train or keep-best step")
    sub.add_argument("--role", choices=("proxy", "benchmark"), default="proxy",
                     help="proxy (every round) or benchmark (once, after the loop: never compare it in keep-best)")

    sub = command("analyze", cmd_analyze, "Gap analysis of an evaluation (data_services image).", detach=True,
                  method="gap_analysis")
    sub.add_argument("--evaluation", required=True, help="an evaluate step, or a keep-best step (its kept one)")
    sub.add_argument("--round", type=int, help="astra_attribute: this round's number")
    sub.add_argument("--previous", help="astra_attribute: the previous round's analyze step (its ledger)")
    sub.add_argument("--trained", help="astra_attribute: the last train's <train>-selection step (pool_used)")

    sub = command("route", cmd_route, "Route an analysis' failures to mine and generate (KHAI's router).")
    sub.add_argument("--analysis", required=True, help="the analyze step")
    sub.add_argument("--mine-only", action="store_true", help="a round without a generate step")

    sub = command("mine", cmd_mine, "Mine pool rows near the routed failures (pytorch image, GPU).", detach=True,
                  method="mining")
    sub.add_argument("--analysis", required=True, help="the analyze step")
    sub.add_argument("--routing", required=True, help="the route step")
    sub.add_argument("--checkpoint", required=True, help="the kept checkpoint: a checkpoint or keep-best step")
    sub.add_argument("--exclude", help="the last train's <train>-selection step: rows already trained on")
    sub.add_argument("--embeddings", help="the evaluation the analysis read, to reuse its proxy embeddings")

    sub = command("generate", cmd_generate, "Generate synthetic rows for the routed failures (pytorch image).",
                  detach=True, method="synthetic")
    sub.add_argument("--routing", required=True, help="the route step")
    sub.add_argument("--namespace", help="unique folder of this round's synthetic images (default: the step name)")

    sub = command("train", cmd_train, "Train from a checkpoint on the accumulated selection (pytorch image, GPU).",
                  detach=True)
    sub.add_argument("--checkpoint", required=True, help="the checkpoint to train from (DEFT: the start one)")
    sub.add_argument("--selection", required=True, nargs="+",
                     help="mine steps and an earlier <train>-selection step, oldest first")
    sub.add_argument("--generated", nargs="*", help="every generate step so far")
    sub.add_argument("--epochs", type=int, help="epochs (default: the model's)")
    sub.add_argument("--hyperparameters", help="trainer hyperparameters: JSON or @file")

    sub = command("keep-best", cmd_keep_best, "Keep the better of two evaluations under the KPI (KHAI's rule).")
    sub.add_argument("--previous", required=True, help="the kept evaluation: an evaluate or keep-best step")
    sub.add_argument("--candidate", required=True, help="the new evaluate step")

    sub = command("run", cmd_run, "Run a hand-written jobs/<step>/job.json whose inputs are in cas/.",
                  step=False, detach=True)
    sub.add_argument("step")

    sub = command("wait", cmd_wait, "Wait for a step's Job and collect it.", step=False)
    sub.add_argument("step")
    sub.add_argument("--timeout", type=float, help="give up waiting after this many seconds")

    sub = command("cancel", cmd_cancel, "Ask a running Job to stop at its next safe point.", step=False)
    sub.add_argument("step")

    sub = command("show", cmd_show, "Print a step's result (or a running Job's progress).", step=False)
    sub.add_argument("step")

    command("usage", cmd_usage, "Wall time and GPU hours of every Job that ended, and their totals.", step=False)
    return top


# --- in the pytorch image: KHAI's own code


def _bound(s):
    """The model registry and the work's model binding, as KHAI binds it."""
    from khai.harness.cv.registries.models import BindingRequest
    from khai.harness.cv.runner.compose import default_models

    models = default_models()
    return models, models.bind(BindingRequest(model=s["model"], config=s["config"] or None))


def _defaults(s, step_methods=None):
    """The CV defaults with the work's methods and a step's own on top (``with_methods`` validates
    them). A step method without a name keeps the module's method and takes its params on top."""
    from khai.core.cv.defaults import load, with_methods

    methods = {module: dict(spec) for module, spec in s["methods"].items()}
    for module, spec in (step_methods or {}).items():
        current = with_methods(load(), methods)["methods"][module]["default"]
        name = spec.get("name") or current
        base = methods.get(module, {}).get("params", {}) if name == current else {}
        methods[module] = {"name": name, "params": {**base, **(spec.get("params") or {})}}
    return with_methods(load(), methods)


def _references(value):
    """The references directly in ``value`` (not inside the artifacts they name)."""
    if isinstance(value, dict):
        if set(value) == REFERENCE:
            return [value]
        return [ref for child in value.values() for ref in _references(child)]
    if isinstance(value, list):
        return [ref for child in value for ref in _references(child)]
    return []


def _service_reads(store, options):
    """What a dataset service reads, as KHAI stages it: each snapshot bundle with its manifest and
    label map, without the images."""
    bundles = _references(options)
    documents = []
    for bundle in bundles:
        if bundle["schema"] == "khai.dataset.v1":
            files = store.read_json(bundle)
            documents += [files["files"][name] for name in (files["manifest"], "label_map.json")
                          if name in files["files"]]
    return bundles + documents


def in_bind(work, args):
    from khai.harness.cv.runner.gears.common.decisions.checker import resolve_kpi

    s = settings(work)
    _, binding = _bound(s)
    defaults = _defaults(s)
    spec = binding.spec
    document = {
        "model": binding.model,
        "pack": binding.pack,
        "fingerprint": binding.fingerprint,
        "profile": spec.task_profile,
        "data_format": spec.data_format,
        "analyzer": spec.analyzer,
        "failure_kinds": list(spec.failure_kinds),
        "metrics": list(spec.metrics),
        "supports_epochs": spec.supports_epochs,
        "kpi": resolve_kpi(binding, s["kpi"]),
        "methods": {module: defaults["methods"][module]["default"]
                    for module in ("gap_analysis", "mining", "synthetic")},
        "config": binding.config,
    }
    write(work / "binding.json", document)
    return {key: document[key] for key in ("model", "profile", "data_format", "analyzer", "failure_kinds",
                                           "metrics", "kpi", "methods")}


def in_prepare(work, args):
    """``jobs/<step>/spec.json`` made the Job KHAI would build: ``job.json`` (or, for a routed step the
    routing sends nothing, KHAI's empty result)."""
    from khai.core.cv.container import JobRequest
    from khai.core.cv.payloads import OPERATION_TYPE
    from khai.core.cv.resolved import Uses, resolve, with_values
    from khai.core.cv.schema.packs import PackJob
    from khai.core.cv.validation import canonical_json, digest
    from khai.core.cv.vocab import ComponentId, Method, Operation
    from khai.harness.cv.runner.cache import ObjectStore
    from khai.harness.cv.runner.compose import ANALYZER_USES, JOB_COMPONENTS, OPERATION_USES
    from khai.harness.cv.runner.mining import mining_configuration
    from khai.harness.cv.runner.operations import Target, component_payload, unrouted

    s, folder = settings(work), work / "jobs" / args.step
    spec = read(folder / "spec.json")
    store = ObjectStore(work / "cas")
    defaults = _defaults(s, spec.get("methods"))
    operation, component = spec["operation"], spec.get("component")
    if component is None:  # a dataset service: options only, no model (DatasetOperations._run)
        uses = Uses(values=("datasets",)) if operation == Operation.PROBE.value else Uses()
        options = {**spec["options"], **resolve(defaults, uses).get("options", {})}
        payload = {"contract_version": 1, "operation": operation, "model": "", "pack": "", "checkpoint": "",
                   "config": {}, "output": ".", "options": options}
        reads = _service_reads(store, options)
    else:
        request = spec["request"]
        if operation == Operation.MINE.value and request.get("configuration") is None:
            request["configuration"] = dict(mining_configuration(defaults))
        astra = defaults["methods"]["gap_analysis"]["default"] == Method.ASTRA_ATTRIBUTE.value
        if operation == Operation.ANALYZE.value and spec.get("history") and astra:
            request["options"] = {**(request.get("options") or {}), **spec["history"]}
        routing = request.get("routing")
        if routing is not None and not any((decision.get("component") or {}).get("component_id") == component
                                           for decision in routing["decisions"]):
            document = unrouted(operation, request, store)
            write(work / "results" / f"{args.step}.json", document)
            return {"unrouted": True, "reason": document["provenance"]["reason"]}
        _, binding = _bound(s)
        if component == binding.spec.analyzer:
            target = Target(Operation.ANALYZE, None, (binding.spec.task_profile,), binding.model, ANALYZER_USES)
        elif component in {fixed.value for fixed in JOB_COMPONENTS}:
            _, fixed_operation, _, uses = JOB_COMPONENTS[ComponentId(component)]
            target = Target(fixed_operation, uses=uses)
        else:
            target = Target(operation, binding, (binding.profile,), uses=OPERATION_USES[Operation(operation)])
        payload = with_values(component_payload(target, request, component), resolve(defaults, target.uses, request))
        reads = list(store.references(request))
    missing = [ref for ref in reads if not store.has(ref["sha256"])]
    if missing:
        raise SystemExit(f"{len(missing)} inputs are not in cas/, e.g. {missing[:3]}")
    staged = {ref["sha256"]: ref["schema"] for ref in reads}
    key = digest({"payload": payload, "inputs": sorted(staged), "plan_id": s["plan_id"], "revision": 1,
                  "run_id": "manual", "step_id": args.step})
    payload = json.loads(canonical_json(PackJob.check({**payload, "op_key": key}, "operation payload")))
    job = {
        "operation": payload["operation"],
        "payload_type": OPERATION_TYPE,
        "payload": payload,
        "plan_id": s["plan_id"],
        "project_id": "r1",
        "run_id": "manual",
        "step_id": args.step,
        "stage": spec.get("stage", "run"),
        "idempotency_key": key,
        "inputs": [{"sha256": sha, "schema": schema} for sha, schema in sorted(staged.items())],
        "output_namespace": f"operations/{key}",
    }
    JobRequest.check(job, "job request")
    write(folder / "job.json", job)
    return {"inputs": len(staged)}


def in_check(work, args):
    """That a hand-written job.json is valid and every object it reads is in cas/."""
    from khai.core.cv.container import JobRequest
    from khai.harness.cv.runner.cache import ObjectStore

    job = read(work / "jobs" / args.step / "job.json")
    JobRequest.check(job, "job request")
    store = ObjectStore(work / "cas")
    options = job["payload"].get("options") or {}
    if "request" in options:
        reads = list(store.references(options["request"]))
    else:
        reads = _service_reads(store, options)
    missing = [ref for ref in reads if not store.has(ref["sha256"])]
    if missing:
        raise SystemExit(f"{len(missing)} inputs are not in cas/, e.g. {missing[:3]}")
    return {"inputs": len({ref["sha256"] for ref in reads})}


def in_route(work, args):
    """KHAI's failure router over an analysis, as a DEFT round compiles it (``segments._router``)."""
    from types import SimpleNamespace

    from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, Module, Operation, operation_component
    from khai.harness.cv.registries.models import BindingRequest
    from khai.harness.cv.runner.cache import ObjectStore
    from khai.harness.cv.runner.compose import default_registry, register_model
    from khai.harness.cv.runner.gears.data_gear.decisions.routing import FailureRouter
    from khai.harness.cv.runner.mining import mining_configuration

    s = settings(work)
    models, binding = _bound(s)
    registry = default_registry(models)
    register_model(registry, BindingRequest(model=s["model"], config=s["config"] or None), models)
    defaults = _defaults(s)
    mining = {"component_id": operation_component(Operation.MINE, binding.model), "version": COMPONENT_VERSION,
              "configuration": dict(mining_configuration(defaults))}
    request = {
        "report": read(work / "results" / f"{args.analysis}.json"),
        "rules": {kind: dict(mining) for kind in binding.spec.failure_kinds},
        "paths": {Operation.MINE.value: dict(mining)},
        "ask": False,
    }
    if not args.mine_only:
        synthetic = defaults["methods"][Module.SYNTHETIC.value]
        params = synthetic.get(synthetic["default"]) or {}
        if params.get("generator") and params.get("verifier"):
            request["paths"][Operation.GENERATE.value] = {
                "component_id": ComponentId.GENERATOR.value, "version": COMPONENT_VERSION, "configuration": {}}
        request["advice"] = {"groups": list(params.get("groups") or ())}
    context = SimpleNamespace(decision=None, artifacts=ObjectStore(work / "cas"))
    document = json.loads(json.dumps(FailureRouter(registry).invoke_with_context(request, context)))
    write(work / "results" / f"{args.step}.json", document)
    stop = {"no_action": "no_proxy_failures", "needs_review": "routing_requires_review"}.get(document["status"])
    return {"status": document["status"], "choice": document.get("choice"), "stop": stop}


def in_accumulate(work, args):
    """KHAI's accumulate chain over ``selections`` (oldest first): one selection to train on."""
    import tempfile
    from types import SimpleNamespace

    from khai.harness.cv.runner.cache import ObjectStore
    from khai.harness.cv.runner.gears.data_gear.selections import AccumulatedSelection

    previous = None
    with tempfile.TemporaryDirectory() as workspace:
        context = SimpleNamespace(artifacts=ObjectStore(work / "cas"), workspace=workspace)
        for name in args.selections:
            current = read(work / "results" / f"{name}.json")
            previous = AccumulatedSelection().invoke_with_context(
                {"schema_version": 1, "previous": previous, "selection": current}, context)
    write(work / "results" / f"{args.step}.json", previous)
    return {"count": previous["count"]}


def in_keep_best(work, args):
    """KHAI's keep-best: the candidate only if it is better under the work's KPI. ``kpi_met`` is KHAI's
    check of the kept evaluation: every objective reached and every in-task guard held; the ``system``
    guards (latency, memory) are left to the Model Gear."""
    from khai.harness.cv.runner.gears.common.decisions.checker import Check, Progress, kpi_met
    from khai.harness.cv.runner.gears.common.decisions.checkpoints import choose_checkpoint

    binding = read(work / "binding.json")

    def kept(step):
        value = read(work / "results" / f"{step}.json")
        return value["evaluation"] if "accepted" in value else value

    document = choose_checkpoint({"previous": kept(args.previous), "candidate": kept(args.candidate),
                                  "kpi": binding["kpi"]})
    write(work / "results" / f"{args.step}.json", document)
    metrics = document["evaluation"]["metrics"]
    met = kpi_met(Check(binding["kpi"], metrics, None, Progress(round=0, rounds=0)))  # kpi_met reads no progress
    return {"accepted": document["accepted"], "metrics": metrics, "kpi_met": met}


def in_image(argv):
    """The commands that run KHAI's code; they print one JSON answer."""
    top = argparse.ArgumentParser(prog="deft.py in-image")
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser("bind").set_defaults(func=in_bind)
    for name, func in (("prepare", in_prepare), ("check", in_check)):
        sub = commands.add_parser(name)
        sub.add_argument("step")
        sub.set_defaults(func=func)
    sub = commands.add_parser("route")
    sub.add_argument("step")
    sub.add_argument("analysis")
    sub.add_argument("--mine-only", action="store_true")
    sub.set_defaults(func=in_route)
    sub = commands.add_parser("accumulate")
    sub.add_argument("step")
    sub.add_argument("selections", nargs="+")
    sub.set_defaults(func=in_accumulate)
    sub = commands.add_parser("keep-best")
    sub.add_argument("step")
    sub.add_argument("previous")
    sub.add_argument("candidate")
    sub.set_defaults(func=in_keep_best)
    args = top.parse_args(argv)
    print(json.dumps(args.func(Path(INSIDE), args)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["in-image"]:
        return in_image(argv[1:])
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
