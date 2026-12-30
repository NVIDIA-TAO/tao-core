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
# the gap analysis methods that keep a root-cause ledger. By name: an older image does not know them all
WITH_LEDGER = ("astra_attribute", "astra_discover")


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
    """The work's model binding, as KHAI binds it."""
    from khai.core.cv.defaults import load
    from khai.harness.cv.registries.models import BindingRequest, ModelRegistry, catalog_specs

    models = ModelRegistry(catalog_specs(), defaults=load())
    return models.bind(BindingRequest(model=s["model"], config=s["config"] or None))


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
    from khai.harness.cv.targets import resolve_kpi

    s = read(work / "deft.json")
    binding = _bound(s)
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


def _unrouted(operation, request, store):
    """The empty result of a mine or generate step that the routing sends no failure, and why."""
    from io import BytesIO

    from khai.core.cv.vocab import ArtifactSchema, Operation

    choice = request["routing"].get("choice") or {}
    result = {"schema_version": request["schema_version"], "count": 0, "sample_ids": [],
              "provenance": {"reason": choice.get("reason")
                             or f"the routing sent no failure to {operation}"}}
    if operation == Operation.GENERATE.value:
        return {**result, "dataset": None}
    manifest = store.put_stream(BytesIO(b""), ArtifactSchema.TRAINING_SAMPLES)
    return {**result, "pool": request["pool"], "training_manifest": manifest}


def in_prepare(work, args):
    """``jobs/<step>/spec.json`` made the Job KHAI would build: ``job.json`` (or, for a routed step the
    routing sends nothing, KHAI's empty result)."""
    from khai.core.cv.container import JobRequest
    from khai.core.cv.payloads import OPERATION_TYPE
    from khai.core.cv.resolved import Uses, resolve, with_values
    from khai.core.cv.schema.packs import PackJob
    from khai.core.cv.validation import canonical_json, digest
    from khai.core.cv.vocab import Operation, operation_component
    from khai.harness.cv.contracts import contract
    from khai.harness.cv.mining import mining_configuration
    from khai.harness.cv.objects import ObjectStore

    s, folder = read(work / "deft.json"), work / "jobs" / args.step
    spec = read(folder / "spec.json")
    store = ObjectStore(work / "cas")
    defaults = _defaults(s, spec.get("methods"))
    operation, component = spec["operation"], spec.get("component")
    payload = {"contract_version": 1, "operation": operation, "model": "", "pack": "", "checkpoint": "",
               "config": {}, "output": "."}
    if component is None:  # a dataset service: options only, no model
        uses = Uses(values=("datasets",)) if operation == Operation.PROBE.value else Uses()
        payload["options"] = {**spec["options"], **resolve(defaults, uses).get("options", {})}
        reads = _service_reads(store, payload["options"])
    else:
        request = spec["request"]
        if operation == Operation.MINE.value and request.get("configuration") is None:
            request["configuration"] = dict(mining_configuration(defaults))
        astra = defaults["methods"]["gap_analysis"]["default"] in WITH_LEDGER
        if operation == Operation.ANALYZE.value and spec.get("history") and astra:
            request["options"] = {**(request.get("options") or {}), **spec["history"]}
        routing = request.get("routing")
        if routing is not None and not any((decision.get("component") or {}).get("component_id") == component
                                           for decision in routing["decisions"]):
            document = _unrouted(operation, request, store)
            write(work / "results" / f"{args.step}.json", document)
            return {"unrouted": True, "reason": document["provenance"]["reason"]}
        binding = _bound(s)
        form = contract(operation, component, binding.spec)
        if form is None:
            raise SystemExit(f"KHAI has no Job {operation} with {component} for {binding.model}")
        checkpoint, options = request.get("checkpoint"), {"component": component, "request": request}
        options["task_profiles"] = []
        if component == operation_component(operation, binding.model):  # the model's own program
            payload.update(model=binding.model, pack=binding.pack, config=dict(binding.config))
            options.update(task_profiles=[binding.profile], binding_digest=binding.fingerprint)
        elif operation == Operation.ANALYZE.value:
            payload["model"] = binding.model
            options["task_profiles"] = [binding.spec.task_profile]
        payload["checkpoint"] = checkpoint["sha256"] if isinstance(checkpoint, dict) else ""
        payload["options"] = options
        payload = with_values(payload, resolve(defaults, form.uses, request))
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
    from khai.harness.cv.objects import ObjectStore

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


def _rules(skill, file):
    """The module with the fixed rules of a DEFT step, from the skills inside the installed khai."""
    from khai.harness.skills import SKILLS_ROOT
    from khai.harness.workflow.skill_code import SkillCode
    from khai.harness.workflow.skills import SkillFolders

    return SkillCode(SkillFolders(SKILLS_ROOT)).module(skill, file)


def in_route(work, args):
    """KHAI's failure routing over an analysis, as a DEFT round does it (``deft.route``)."""
    from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, Module, Operation, operation_component
    from khai.harness.cv.mining import mining_configuration
    from khai.harness.cv.objects import ObjectStore

    routing = _rules("data-gear/route", "scripts/routing.py")
    s = read(work / "deft.json")
    binding, defaults = _bound(s), _defaults(s)
    miner = {"component_id": operation_component(Operation.MINE, binding.model),
             "version": COMPONENT_VERSION, "configuration": dict(mining_configuration(defaults))}
    report = read(work / "results" / f"{args.analysis}.json")
    rules = {kind: dict(miner) for kind in binding.spec.failure_kinds}
    routing.check_routing(report, rules)
    document = routing.route_by_kind(report, rules)
    if not args.mine_only:
        synthetic = defaults["methods"][Module.SYNTHETIC.value]
        params = synthetic.get(synthetic["default"]) or {}
        generator = None
        if params.get("generator") and params.get("verifier"):
            generator = {"component_id": ComponentId.GENERATOR.value, "version": COMPONENT_VERSION,
                         "configuration": {}}
        reference = (report.get("provenance") or {}).get("ledger")
        ledger = None if reference is None else ObjectStore(work / "cas").read_json(reference)
        document = routing.with_advice(document, report, ledger, list(params.get("groups") or ()), generator)
    document = json.loads(json.dumps(document))
    write(work / "results" / f"{args.step}.json", document)
    stops = {"no_action": "no_proxy_failures", "needs_review": "routing_requires_review"}
    return {"status": document["status"], "choice": document.get("choice"),
            "stop": stops.get(document["status"])}


def in_accumulate(work, args):
    """KHAI's accumulated rows over ``selections`` (oldest first): one selection to train on."""
    import tempfile

    from khai.harness.cv.objects import ObjectStore

    rows = _rules("data-gear/train", "scripts/rows.py")
    previous, store = None, ObjectStore(work / "cas")
    with tempfile.TemporaryDirectory() as folder:
        for name in args.selections:
            current = read(work / "results" / f"{name}.json")
            previous = rows.joined_selection(previous, current, store, Path(folder))
    write(work / "results" / f"{args.step}.json", previous)
    return {"count": previous["count"]}


def in_keep_best(work, args):
    """KHAI's keep-best: the candidate only if it is better under the work's KPI. ``kpi_met``: the kept
    evaluation reaches every objective and holds every in-task guard; the ``system`` guards (latency,
    memory) are left to the Model Gear."""
    from khai.core.cv.comparison import is_better, meets_target
    from khai.core.cv.kpi import SYSTEM_TASK

    kpi = read(work / "binding.json")["kpi"]

    def kept(step):
        value = read(work / "results" / f"{step}.json")
        return value["evaluation"] if "accepted" in value else value

    previous, candidate = kept(args.previous), kept(args.candidate)
    accepted = is_better(previous, candidate, kpi)
    evaluation = candidate if accepted else previous
    write(work / "results" / f"{args.step}.json",
          {"schema_version": 1, "accepted": accepted, "checkpoint": evaluation["provenance"]["checkpoint"],
           "evaluation": evaluation})
    task = kpi["objectives"][0]["task"]
    guards = [{**guard, "task": guard.get("task", task)} for guard in kpi.get("guards", ())
              if guard.get("task") != SYSTEM_TASK]
    return {"accepted": accepted, "metrics": evaluation["metrics"],
            "kpi_met": meets_target(evaluation, {**kpi, "guards": guards})}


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
    try:
        answer = args.func(Path(INSIDE), args)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "khai":
            raise
        raise SystemExit(f"The khai in this image has no {error.name}: the image is older than this "
                         "skill. Build the image again from the same tao-core, and name it "
                         "under images in SKILL.md") from error
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
