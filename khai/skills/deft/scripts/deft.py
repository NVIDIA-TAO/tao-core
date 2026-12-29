#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the DEFT loop one step at a time, outside the KHAI gateway.

Every op step is one ``khai-op run`` Job in its gear image. The front matter of the skill's
``SKILL.md`` has the images, and ``operations.json`` says which op runs in which. Building a Job and the
host steps (route, keep-best, and the accumulate before train) run KHAI's own code in the pytorch
image, which ships the whole ``khai`` package, so a Job built here is the Job KHAI builds. One work
folder holds everything; every container sees it at /khai/jobs:

    deft.json            settings (init)
    binding.json         the bound model and the checked KPI (init)
    cas/<sha256>         every object a Job reads or wrote: the Jobs' --inputs
    jobs/<step>/         spec.json, job.json, progress.jsonl and outputs/ of one Job
    results/<step>.json  each step's result document; later steps name the step

This file holds the commands. ``jobs.py``, next to it, holds the work folder and the containers, and
``in_image.py`` the code that runs in the pytorch image: keep the three files together. Needs
Python 3.10+ and Docker with the NVIDIA Container Toolkit. ``deft.py <command> -h`` for usage.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

from jobs import (
    HERE,
    INSIDE,
    checkpoint,
    data_step,
    dataset,
    evaluation,
    file_sha256,
    has_data,
    helper,
    host_gpus,
    link,
    new_step,
    progress,
    read,
    result,
    run_step,
    settings,
    show,
    start,
    wait,
    write,
)

NAMESPACE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")  # a generate namespace (KHAI: the segment name)
ROLES = ("proxy", "mining_pool", "benchmark", "training")


def json_value(text):
    """A JSON option: inline JSON, or ``@file``."""
    return read(text[1:]) if text.startswith("@") else json.loads(text)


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


def skill_images(file):
    """The images in the front matter of a ``SKILL.md``: the lines ``  <name>: <address>`` after ``images:``.
    It reads no other YAML, so that this script needs nothing but Python."""
    found, inside = {}, False
    for line in file.read_text(encoding="utf-8").split("\n---", 1)[0].splitlines():
        entry = re.fullmatch(r"\s+([a-z][a-z0-9_]*):\s+(\S+)\s*", line)
        if inside and entry:
            found[entry[1]] = entry[2].strip("\"'")
        elif line.strip() and not line.lstrip().startswith("#"):
            inside = line.rstrip() == "images:"
    if not found:
        sys.exit(f"{file} names no images in its front matter")
    return found


# --- commands


def cmd_init(args):
    work = Path(args.work).resolve()
    (work / "cas").mkdir(parents=True, exist_ok=True)
    operations = read(HERE / "operations.json")
    work_id = hashlib.sha256(str(work).encode()).hexdigest()[:8]
    gpus = args.gpus
    if gpus == "all":
        gpus = host_gpus() or "all"
        if gpus == "all":
            print("note: nvidia-smi not found: the Jobs see every GPU but report no GPU seconds; "
                  "pass --gpus 0,1,...")
    s = {
        "work_id": work_id,
        "plan_id": f"deft-{work_id}",
        "images": read(args.images) if args.images else skill_images(HERE.parent / "SKILL.md"),
        "operation_images": operations["operation_images"],
        "default_image": operations["default_image"],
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
        name, status = path.parent.parent.name, ended.get("status", "")
        print(f"{name:32} {status:10} {wall:9.1f} s wall {gpu / 3600:8.3f} GPU h")
    print(f"{'total':43} {totals[0]:9.1f} s wall {totals[1] / 3600:8.3f} GPU h")


def parser():
    """The command line."""
    top = argparse.ArgumentParser(prog="deft.py", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = top.add_subparsers(dest="command", required=True)

    def command(name, func, text, step=True, detach=False, method=None):
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--work", default=os.environ.get("DEFT_WORK"),
                         required="DEFT_WORK" not in os.environ,
                         help="the work folder (default: $DEFT_WORK)")
        if step:
            sub.add_argument("--name", required=True,
                             help="this step's name: its result is results/<name>.json")
            sub.add_argument("--force", action="store_true", help="replace an earlier step of this name")
        if detach:
            sub.add_argument("--detach", action="store_true",
                             help="start the Job and return; then `wait` for it")
        if method:
            sub.add_argument("--method", help=f"the {method} method for this step (default: the work's)")
            sub.add_argument("--params", help="that method's params over its defaults: JSON or @file")
        sub.set_defaults(func=func)
        return sub

    sub = command("init", cmd_init, "Create the work folder: settings, the bound model, the checked KPI.",
                  step=False)
    sub.add_argument("--data", required=True,
                     help="host folder mounted read-only at /khai/data (the datasets)")
    sub.add_argument("--models", help="host folder mounted read-only at /khai/models (model weights)")
    sub.add_argument("--model", default="siglip2-pas", help="the built-in model id (khai-op list)")
    sub.add_argument("--config", help="binding config over the model's defaults: JSON or @file")
    sub.add_argument("--methods",
                     help="{module: {name, params}} for gap_analysis, mining, synthetic: JSON or @file")
    sub.add_argument("--kpi",
                     help='{"objectives": [{"metric", "target"}]}: JSON or @file (default: rank only)')
    sub.add_argument("--gpus", default="all",
                     help="all (every GPU nvidia-smi lists), none, or a device list like 0,1 (default all)")
    sub.add_argument("--user", help="uid:gid the containers run as (default: yours)")
    sub.add_argument("--shm-size", default="8g", help="shared memory of the Jobs (default 8g, as KHAI)")
    sub.add_argument("--images", help="a JSON file {name: image} to use instead of the images in SKILL.md")

    sub = command("checkpoint", cmd_checkpoint,
                  "Register a checkpoint file (e.g. the start checkpoint) as a step.")
    sub.add_argument("--path", required=True, help="the checkpoint file")

    sub = command("data", cmd_data, "Probe and snapshot one data role's folder "
                  "(steps data-<role>-probe and data-<role>; _ becomes -).", step=False)
    sub.add_argument("--role", required=True, choices=ROLES)
    sub.add_argument("--path", required=True, help="the role's folder, under the data root")
    sub.add_argument("--format", help="dataset format (default: the model's, e.g. retrieval.identities)")
    sub.add_argument("--force", action="store_true", help="snapshot the role again")

    command("check-disjoint", cmd_check_disjoint,
            "Check that the snapshotted roles share no sample and no image.")

    sub = command("evaluate", cmd_evaluate, "Evaluate a checkpoint on the proxy set (pytorch image, GPU).",
                  detach=True)
    sub.add_argument("--checkpoint", required=True, help="a checkpoint, train or keep-best step")
    sub.add_argument("--role", choices=("proxy", "benchmark"), default="proxy",
                     help="proxy (every round) or benchmark (once, after the loop: "
                          "never compare it in keep-best)")

    sub = command("analyze", cmd_analyze, "Gap analysis of an evaluation (data_services image).", detach=True,
                  method="gap_analysis")
    sub.add_argument("--evaluation", required=True,
                     help="an evaluate step, or a keep-best step (its kept one)")
    sub.add_argument("--round", type=int, help="astra_attribute: this round's number")
    sub.add_argument("--previous", help="astra_attribute: the previous round's analyze step (its ledger)")
    sub.add_argument("--trained", help="astra_attribute: the last train's <train>-selection step (pool_used)")

    sub = command("route", cmd_route, "Route an analysis' failures to mine and generate (KHAI's router).")
    sub.add_argument("--analysis", required=True, help="the analyze step")
    sub.add_argument("--mine-only", action="store_true", help="a round without a generate step")

    sub = command("mine", cmd_mine, "Mine pool rows near the routed failures (pytorch image, GPU).",
                  detach=True, method="mining")
    sub.add_argument("--analysis", required=True, help="the analyze step")
    sub.add_argument("--routing", required=True, help="the route step")
    sub.add_argument("--checkpoint", required=True,
                     help="the kept checkpoint: a checkpoint or keep-best step")
    sub.add_argument("--exclude", help="the last train's <train>-selection step: rows already trained on")
    sub.add_argument("--embeddings", help="the evaluation the analysis read, to reuse its proxy embeddings")

    sub = command("generate", cmd_generate,
                  "Generate synthetic rows for the routed failures (pytorch image).",
                  detach=True, method="synthetic")
    sub.add_argument("--routing", required=True, help="the route step")
    sub.add_argument("--namespace",
                     help="unique folder of this round's synthetic images (default: the step name)")

    sub = command("train", cmd_train,
                  "Train from a checkpoint on the accumulated selection (pytorch image, GPU).", detach=True)
    sub.add_argument("--checkpoint", required=True, help="the checkpoint to train from (DEFT: the start one)")
    sub.add_argument("--selection", required=True, nargs="+",
                     help="mine steps and an earlier <train>-selection step, oldest first")
    sub.add_argument("--generated", nargs="*", help="every generate step so far")
    sub.add_argument("--epochs", type=int, help="epochs (default: the model's)")
    sub.add_argument("--hyperparameters", help="trainer hyperparameters: JSON or @file")

    sub = command("keep-best", cmd_keep_best,
                  "Keep the better of two evaluations under the KPI (KHAI's rule).")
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

    command("usage", cmd_usage, "Wall time and GPU hours of every Job that ended, and their totals.",
            step=False)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
