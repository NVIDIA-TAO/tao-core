# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""deft.py's work folder and containers: the files every step reads and writes, and the two kinds of
container a step starts. A helper container runs ``in_image.py`` (KHAI's code) in the pytorch image
to build a Job or make a host decision; a Job container runs one ``khai-op run`` Job in its op's
image. Python standard library only."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSIDE = "/khai/jobs"  # the work folder in every container
SCRIPTS = "/deft"  # this folder in the helper container
STEP = re.compile(r"^[a-z][a-z0-9-]{0,47}$")
NO_GPU = ("data_services",)  # images whose ops use no GPU
CPU_OPS = ("generate",)  # other images' ops that use no GPU (zimage_t2i_v2: its detector on the CPU)
CALLS = {"analyze": "gap_analysis", "generate": "synthetic"}  # the ops whose method may call endpoints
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
    """``in_image.py <argv>`` in the pytorch image (KHAI's code; no network, no GPU): the JSON answer
    it prints last."""
    process = docker(
        "run", "--rm", "--network", "none", "--user", s["user"], "-e", "HOME=/tmp", *mounts(work, s),
        "-v", f"{HERE}:{SCRIPTS}:ro", "--entrypoint", "python3", s["images"]["pytorch"],
        "-I", f"{SCRIPTS}/in_image.py", *argv, capture_output=True,
    )
    if process.returncode:
        sys.exit(f"in_image.py {argv[0]} failed:\n{process.stderr.strip()[-3000:]}")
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
    # mine also carries gap_analysis params, but given a report it calls nothing
    module = CALLS.get(operation)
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
            called = ", ".join(sorted(set(urls)))
            print(f"note: {name} is not set here: if the Job calls {called}, it sends no key")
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
        # a method's own output is only here
        (work / "jobs" / step / "container.log").write_text(logs.stdout or "")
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
