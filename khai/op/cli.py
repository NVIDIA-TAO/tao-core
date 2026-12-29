# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-op: the operation container's command (``khai.core.cv.container``) and the worker's tools.

Usage:
    khai-op idle [--heartbeat FILE]       The Project container's startup command: one JSON ready line, then wait
                                          for SIGTERM / SIGINT (exit 0); touches FILE every heartbeat_s seconds.
    khai-op run --job DIR/job.json --inputs DIR/inputs --outputs DIR/outputs
                                          Run one operation Job (one docker exec): job.json is the JobRequest;
                                          result.json, manifest.json, operation.log go to --outputs, progress.jsonl to
                                          DIR; a DIR/cancel file stops it at its next safe point (exit 10).
    khai-op check                         This image here: runtime, GPU, each built-in model (CheckResult array; exit 0 / 40).
    khai-op describe                      The image's Describe document (verbs, operations, exit codes).
    khai-op train|evaluate|infer|inference|analyze|embed|mine|pseudo_label (--pack DIR | --model ID)
            --checkpoint ... --data ... --images ... --output ...
    khai-op export (--pack DIR | --model ID) --checkpoint ... --output ... [--config config.json]
                                          The pack script commands the active stacks offer: run a pack's
                                          abilities directly, for any pack location.
    khai-op evaluate --outputs RUN --task ID --data ... --images ... --output ... [--reference PATH]
            [--gate METRIC=MAX_WORSE]     Score the outputs of an engine run (khai-op run_engine) with the task's
                                          shared scorer, and judge them against a reference (any image).
    khai-op selfcheck (--pack DIR | --model ID) [--config config.json] [--output result.json]
                                          Check modules, device and pack import; print (or write) JSON.
    khai-op probe --requirements '{"modules": [...], "device": "cuda"}'
                                          Check this interpreter for a binding's requirements (no pack needed).
    khai-op list                          Show built-in model packs.
"""
import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.container import Exit
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.loading import optional_module
from khai.core.cv.schema.packs import WORKER_ENTRYPOINT, WORKER_OPTIONS, WORKER_PACKAGE, WorkerVerb
from khai.core.cv.vocab import Device, ErrorCode, Operation
from khai.core.errors import ValidationError
from khai.op import container, evaluate_outputs, plugins
from khai.op.environment import module_versions, nvidia_gpus, probe
from khai.op.loader import discover, layout_issues, load_entry, load_manifest, pack_config

LISTED_FIELDS = ("id", "title", "tasks", "operations")
RUN, IDLE, CHECK, DESCRIBE = (WorkerVerb.RUN.value, WorkerVerb.IDLE.value, WorkerVerb.CHECK.value,
                              WorkerVerb.DESCRIBE.value)   # the container verbs


def _cuda_readiness() -> tuple[dict[str, Any], list[str]]:
    """``(facts, blockers)`` of CUDA on this host, proven by an actual operation (enumeration alone is not enough)."""
    facts = {"cuda_ready": False}
    try:
        torch = optional_module("torch")
        if torch is None:
            raise ImportError("torch is not installed")
        facts["cuda_runtime"] = torch.version.cuda
        facts["cuda_ready"] = torch.cuda.is_available()
        if facts["cuda_ready"]:
            elements = load_defaults()["packs"]["cuda_smoke_elements"]   # worker-local: this image's smoke tensor size
            if torch.ones(elements, device=Device.CUDA.value).sum().item() != elements:
                raise RuntimeError("CUDA arithmetic check failed")
            facts["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        # no torch in this interpreter: prove the device through the driver
        gpus, blocker = nvidia_gpus()
        if gpus:
            facts.update(cuda_ready=True, gpu=gpus[0])
            return facts, []
        return facts, [f"{blocker['name']}: {blocker['remediation']}"]
    except Exception as error:
        facts["cuda_ready"] = False
        return facts, ["CUDA check failed: " + str(error)]
    return facts, []


def _pack_readiness(pack_dir: str | Path, manifest: Mapping[str, Any], config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``(facts, blockers)`` of importing and instantiating the pack, plus the pack's own ``selfcheck``."""
    facts = {"model_import_ready": False}
    try:
        config = pack_config(manifest, config)
        pack = load_entry(pack_dir, manifest)(manifest, pack_dir, config)
        facts["model_import_ready"] = True
        extra = pack.selfcheck()
        return {**facts, **extra.get("facts", {})}, list(extra.get("blockers", []))
    except Exception as error:
        return facts, ["Model pack import failed: " + str(error)]


def selfcheck(pack_dir: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    """Readiness of this interpreter for one pack: its model, runtime, python, package versions, CUDA and pack-import
    facts, the ``blockers``, the informational ``layout_issues`` and ``ready`` (no blocker). Never loads checkpoints
    or data.
    """
    manifest = load_manifest(pack_dir)
    requirements = manifest["requirements"]
    packages, missing = module_versions(requirements["modules"])
    result = {"model": manifest["id"], "runtime": WORKER_PACKAGE, "python": sys.executable, "packages": packages,
              "cuda_ready": False, "model_import_ready": False, "blockers": ["Missing package: " + module for module in missing],
              "layout_issues": layout_issues(pack_dir)}  # Informational: the standard pack layout.
    device = config.get("device", requirements["device"])
    if Device.CUDA in {requirements["device"], device}:
        facts, blockers = _cuda_readiness()
        result.update(facts)
        result["blockers"] += blockers
        if not blockers and not facts["cuda_ready"] and device == Device.CUDA:
            result["blockers"].append("CUDA cannot initialize the GPU; check host driver/fabric readiness")
    facts, blockers = _pack_readiness(pack_dir, manifest, config)
    result.update(facts)
    result["blockers"] += blockers
    result["ready"] = not result["blockers"]
    return result


def _commands() -> dict[str, Callable[[Sequence[str]], None]]:
    """The pack script commands the active stacks offer (``Registries.commands`` providers), keyed by
    name; computed on use so importing this module loads no plug-in. A name two providers offer is a
    ``ValidationError`` (``invalid_arguments``)."""
    tables = plugins.registries()
    commands: dict[str, Callable[[Sequence[str]], None]] = {}
    for provider in tables.commands:
        for name, run in provider(tables).items():
            if name in commands:
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                      f"khai-op command {name!r} is offered by more than one stack")
            commands[name] = run
    return commands


_HELP = {RUN: "Run one operation Job (container contract)", IDLE: "Wait as the Project container until SIGTERM",
         CHECK: "Check this image here (one CheckResult per prerequisite)", DESCRIBE: "The image's Describe document", WorkerVerb.SELFCHECK: "Check this worker environment for a pack",
         WorkerVerb.PROBE: "Check this interpreter for a binding's requirements", WorkerVerb.LIST: "List built-in model packs"}
_ARGUMENTS = {
    "job": {"required": True, "type": Path, "help": "The JobRequest (job.json); its directory is the Job's"},
    "inputs": {"required": True, "type": Path, "help": "The Job's staged inputs, by sha256"},
    "outputs": {"required": True, "type": Path, "help": "Where the Job writes result.json, manifest.json and its outputs"},
    "heartbeat": {"type": Path, "help": "A file idle touches every packs.container.heartbeat_s seconds"},
    "pack": {"type": Path, "help": "Pack directory (default: the built-in pack named by --model)"},
    "model": {"help": "Built-in model id"},
    "config": {"type": Path, "help": "Binding configuration JSON"},
    "output": {"type": Path, "help": "Write the JSON result here instead of printing it"},
    "requirements": {"required": True, "help": f"JSON: {{modules: [...], device: {' | '.join(Device.values())}}}"},
}


def _parser() -> argparse.ArgumentParser:
    """The ``khai-op`` parser: one subcommand per worker verb, with that verb's ``WORKER_OPTIONS``."""
    parser = argparse.ArgumentParser(prog=WORKER_ENTRYPOINT, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    verbs = {verb.value: options for verb, options in WORKER_OPTIONS.items()}
    for verb, options in verbs.items():
        command = commands.add_parser(verb, help=_HELP[verb])
        for option in options:
            command.add_argument(f"--{option}", **_ARGUMENTS[option])
    return parser


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op run``: one operation Job (``container.run``)."""
    return container.run(container.JobPaths(args.job, args.inputs, args.outputs), container.settings())


def _idle(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op idle``: wait as the Project container (``container.idle``)."""
    return container.idle(args.heartbeat, container.settings())


def _check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op check``: print the CheckResult array; ``Exit.NOT_READY`` unless every required check passed."""
    checks = container.check()
    print(json.dumps([check.to_json() for check in checks], indent=2))
    return Exit.SUCCEEDED if all(check.ok for check in checks if check.required) else Exit.NOT_READY


def _describe(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op describe``: print the image's Describe document."""
    print(json.dumps(container.describe(), indent=2))
    return Exit.SUCCEEDED


def _selfcheck(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """Print the self-check result, or write it to ``--output``."""
    pack = args.pack or discover().get(args.model)
    if pack is None:
        parser.error("selfcheck needs --pack or a known --model")
    result = selfcheck(pack, json.loads(args.config.read_text()) if args.config else {})
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))
    return Exit.SUCCEEDED


def _probe(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op probe``: print this interpreter's readiness for ``--requirements`` (``environment.probe``)."""
    print(json.dumps(probe(json.loads(args.requirements)), indent=2))
    return Exit.SUCCEEDED


def _list(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Exit:
    """``khai-op list``: print each built-in pack's ``LISTED_FIELDS`` and its folder."""
    print(json.dumps([{key: load_manifest(pack)[key] for key in LISTED_FIELDS} | {"pack": str(pack)}
                      for pack in discover().values()], indent=2))
    return Exit.SUCCEEDED


COMMANDS: dict[str, Callable[[argparse.ArgumentParser, argparse.Namespace], Exit]] = {
    RUN: _run, IDLE: _idle, CHECK: _check, DESCRIBE: _describe, WorkerVerb.SELFCHECK.value: _selfcheck,
    WorkerVerb.PROBE.value: _probe, WorkerVerb.LIST.value: _list}


def main(argv: Sequence[str] | None = None) -> int:
    """The ``khai-op`` entry point; returns the command's exit code (``khai.core.cv.container.Exit``)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        plugins.active()        # an unknown KHAI_STACK is a usage error, resolved once up front
    except ValidationError as error:
        print(f"khai-op: {error}", file=sys.stderr)
        return Exit.USAGE
    if argv:
        commands = _commands()
        if argv[0] == Operation.EVALUATE and (evaluate_outputs.requested(argv[1:]) or argv[0] not in commands):
            evaluate_outputs.evaluate_outputs(argv[1:])     # no pack: without a model stack, the only evaluate
            return Exit.SUCCEEDED
        if argv[0] in commands:
            commands[argv[0]](argv[1:])
            return Exit.SUCCEEDED
    parser = _parser()
    args = parser.parse_args(argv)
    return int(COMMANDS[args.command](parser, args))


if __name__ == "__main__":
    sys.exit(main())
