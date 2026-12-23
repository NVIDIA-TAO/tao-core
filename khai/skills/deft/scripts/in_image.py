# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""deft.py's steps that run KHAI's own code, inside the pytorch image, which ships the whole ``khai``
package: so a Job built here is the Job KHAI builds, and a host decision (route, accumulate,
keep-best) is KHAI's. deft.py runs it in a helper container with no network and no GPU, the work
folder at /khai/jobs and this folder at /deft:

    python3 -I /deft/in_image.py <command> ...

Each command prints one JSON answer. ``-I`` keeps this folder off the import path, so this file
imports nothing from deft.py or jobs.py: it has its own ``read`` and ``write``."""

import argparse
import json
from pathlib import Path

INSIDE = "/khai/jobs"  # the work folder in the helper container
REFERENCE = {"uri", "sha256", "schema"}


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

    s = read(work / "deft.json")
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

    s, folder = read(work / "deft.json"), work / "jobs" / args.step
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
            target = Target(Operation.ANALYZE, None, (binding.spec.task_profile,), binding.model,
                            ANALYZER_USES)
        elif component in {fixed.value for fixed in JOB_COMPONENTS}:
            _, fixed_operation, _, uses = JOB_COMPONENTS[ComponentId(component)]
            target = Target(fixed_operation, uses=uses)
        else:
            target = Target(operation, binding, (binding.profile,), uses=OPERATION_USES[Operation(operation)])
        payload = with_values(component_payload(target, request, component),
                              resolve(defaults, target.uses, request))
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

    s = read(work / "deft.json")
    models, binding = _bound(s)
    registry = default_registry(models)
    register_model(registry, BindingRequest(model=s["model"], config=s["config"] or None), models)
    defaults = _defaults(s)
    mining = {"component_id": operation_component(Operation.MINE, binding.model),
              "version": COMPONENT_VERSION, "configuration": dict(mining_configuration(defaults))}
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
                "component_id": ComponentId.GENERATOR.value, "version": COMPONENT_VERSION,
                "configuration": {}}
        request["advice"] = {"groups": list(params.get("groups") or ())}
    context = SimpleNamespace(decision=None, artifacts=ObjectStore(work / "cas"))
    document = json.loads(json.dumps(FailureRouter(registry).invoke_with_context(request, context)))
    write(work / "results" / f"{args.step}.json", document)
    stops = {"no_action": "no_proxy_failures", "needs_review": "routing_requires_review"}
    return {"status": document["status"], "choice": document.get("choice"),
            "stop": stops.get(document["status"])}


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
    # kpi_met reads no progress
    met = kpi_met(Check(binding["kpi"], metrics, None, Progress(round=0, rounds=0)))
    return {"accepted": document["accepted"], "metrics": metrics, "kpi_met": met}


def main(argv=None):
    """The commands; each prints one JSON answer."""
    top = argparse.ArgumentParser(prog="in_image.py")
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


if __name__ == "__main__":
    main()
