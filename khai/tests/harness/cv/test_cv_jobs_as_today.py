# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step cards give the workers the same Jobs as the runner that they replace.

The DEFT file runs with the new engine first (``cv_bench_support``). Then the old runner goes through the same
data checks, rounds and test-set scores. It sends nothing: each Job that it makes is kept, and gets the answer
that the new engine got. Every two Jobs must be equal, and so must the decisions between them.

This file goes away together with the old runner.
"""

import json
import shutil
from types import SimpleNamespace

from container_support import benches
from cv_bench_support import KEYS, CvBench, machine
from cv_plan_support import MODEL, workflow_file

from khai.core.cv.container import Stage
from khai.core.cv.vocab import Operation, RunState, operation_component
from khai.harness.cv.formats import DATASET
from khai.harness.cv.handed_on import BEST
from khai.harness.cv.mining import mining_configuration
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine.runner import Runner, RunnerOptions
from khai.harness.cv.runner.operations import (
    DatasetOperations,
    OperationClient,
    OperationScope,
    RevisionOperations,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.segments import Done, Envelope, compile_segment
from khai.harness.workflow.objects import bare

ROLES = {"proxy": "proxy", "mining_pool": "pool", "benchmark": "benchmark"}  # and the step that freezes it
STEPS = {"gap": "gap", "mine": "mine", "generate": "generate", "train": "train", "eval": "evaluate"}
BASELINE = {
    "segment": "baseline",
    "steps": [{"id": "eval", "op": "evaluate", "in": {"checkpoint": "@start", "dataset": "role:proxy"}}],
}
NOT_READ = ("uri", "op_key", "report_digest", "rules_digest")
JOBS = [
    *ROLES.values(),
    "disjoint",
    "baseline",
    *(f"rounds.{step}#1" for step in STEPS.values() if step != "generate"),
    *(f"rounds.{step}#2" for step in STEPS.values()),
    "best-on-benchmark",
    "start-on-benchmark",
]


def round_segment(number):
    """A DEFT round as the plan supervisor writes it for the old runner."""
    before = number > 1
    trained = {
        "checkpoint": "@start",
        "selection": [*(["@trained"] if before else []), "@mine"],
        "generated": [*(["@generated"] if before else []), "@generate"],
    }
    return {
        "segment": f"round-{number}",
        "round": number,
        "steps": [
            {"id": "gap", "op": "analyze", "in": {"evaluation": "@best.eval"}},
            {"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}},
            {"id": "generate", "op": "generate", "in": {"report": "@gap"}},
            {"id": "train", "op": "train", "in": trained, "params": {"epochs": 1}},
            {"id": "eval", "op": "evaluate", "in": {"checkpoint": "@train", "dataset": "role:proxy"}},
            {"id": "best", "builtin": "keep_best", "in": {"candidate": "@eval"}},
        ],
    }


class OldClient(OperationClient):
    """The old way to a worker, up to the point where the Job is ready to be sent."""

    def __init__(self, site, providers, defaults):
        super().__init__(None, providers, defaults)
        self.site, self.jobs_made, self.name = site, {}, lambda step: step

    def run(self, submission, job):
        """Keep the Job, and give the answer that the new engine got for it."""
        name = self.name(submission.step_id)
        self.jobs_made[name] = self.request(submission, job)[0]
        return SimpleNamespace(document=lambda cache: self.site.answer(name))


def old_way(site, plan, folder):
    """The data checks, both rounds and the scores of the test set with the old runner."""
    providers = WorkspaceProviders(folder, defaults=plan.complete_defaults)
    client = OldClient(site, providers, plan.complete_defaults)
    registry = default_registry(plan.models)
    register_model(registry, BindingRequest(MODEL, config=dict(plan.binding.config)), plan.models)
    operations = RevisionOperations(client, plan.approved.plan_id, 1)
    options = RunnerOptions(defaults=plan.complete_defaults, operations=operations)
    runner = Runner(registry, providers, options)
    shutil.copytree(site.objects.root, runner.artifacts.root, dirs_exist_ok=True)

    values, data = plan.approved.values, {role: site.outputs(step)["dataset"] for role, step in ROLES.items()}
    services = DatasetOperations(client, OperationScope(plan.approved.plan_id, 1, "planning", Stage.RUN))
    for role, step in ROLES.items():
        client.name = lambda _, step=step: step
        services.snapshot(values["data"][role], {"role": role, "format": values["data_format"]})
    client.name = lambda _: "disjoint"
    services.check_disjoint(bare(data), values["data_format"])

    synthetic = plan.complete_defaults["methods"]["synthetic"]
    envelope = Envelope(
        model=MODEL,
        analyzer=plan.binding.spec.analyzer,
        roles=bare(data),
        start=values["start_checkpoint"],
        kpi=values["target"],
        mining=mining_configuration(plan.complete_defaults),
        failure_kinds=tuple(plan.binding.spec.failure_kinds),
        rounds=2,
        disjoint=True,
        methods=values["methods"],
        pool_rows=12,
        generator=True,
        sdg_groups=tuple(synthetic[synthetic["default"]]["groups"]),
    )
    history = []
    for number, segment in enumerate((BASELINE, round_segment(1), round_segment(2))):
        client.name = lambda step, n=number: f"rounds.{STEPS[step]}#{n}" if n else "baseline"
        run_id = runner.create(compile_segment(segment, envelope, history).graph)
        state = runner.resume(run_id)
        assert state["status"] == RunState.SUCCEEDED, state
        history.append(Done(segment, runner.result(run_id)))

    final = RevisionOperations(client, plan.approved.plan_id, 1, Stage.FINAL_BENCHMARK)
    best = history[-1].results["best"]["checkpoint"]
    for name, checkpoint in (("best-on-benchmark", best), ("start-on-benchmark", envelope.start)):
        client.name = lambda _, name=name: name
        request = {"schema_version": 1, "checkpoint": checkpoint, "dataset": envelope.roles["benchmark"]}
        context = SimpleNamespace(operations=final.step("run", name, 1, None), artifacts=runner.artifacts)
        request["dataset_role"] = "benchmark"
        registry.invoke(operation_component(Operation.EVALUATE, MODEL), request, context)
    runner.close()
    return client, history


def cleaned(value):
    """``value`` without what no worker reads: ``NOT_READ``, the settings that a router notes for the mining
    step, and generations that made nothing."""
    if isinstance(value, list):
        return [cleaned(child) for child in value]
    if not isinstance(value, dict):
        return value
    value = {name: cleaned(child) for name, child in value.items() if name not in NOT_READ}
    if "component_id" in value:
        del value["configuration"]
    if "generated" in value:
        value["generated"] = [one for one in value["generated"] if one["count"]]
    return {name: child for name, child in value.items() if name != "generated" or child}


def as_stored(site, value):
    """``value`` with each data set as KHAI stores it now: with the places of its files in KHAI's own store.
    The old runner hands on the one of the Job, whose checksum is another one for the same files."""
    if isinstance(value, dict) and value.get("schema") == DATASET:
        return site.objects.located({"uri": "", **value})  # the list of a Job's inputs has no places
    if isinstance(value, dict):
        return {name: as_stored(site, child) for name, child in value.items()}
    return [as_stored(site, child) for child in value] if isinstance(value, list) else value


def comparable(site, job):
    """What a Job does, with the site's folders as the container sees them."""
    job = as_stored(site, {name: job[name] for name in ("payload_type", "payload", "stage", "inputs")})
    job["inputs"].sort(key=lambda one: one["sha256"])
    text = json.dumps(cleaned(job))
    for folder, inside in ((site.data, "/khai/data"), (site.models, "/khai/models")):
        text = text.replace(str(folder), inside)
    return json.loads(text)


def differences(new, old, place="job"):
    """Where two values differ, one line for each place."""
    if isinstance(new, dict) and isinstance(old, dict):
        for name in sorted({*new, *old}):
            yield from differences(new.get(name, "(missing)"), old.get(name, "(missing)"), f"{place}.{name}")
    elif new != old:
        yield f"{place}: new {json.dumps(new)[:300]} | old {json.dumps(old)[:300]}"


def test_the_new_engine_gives_the_workers_the_same_jobs(tmp_path, monkeypatch):
    for name in KEYS:
        monkeypatch.setenv(name, f"the value of {name}")
    with benches(tmp_path, CvBench, machine) as make:
        site = make()
        plan = site.plan(chosen=site.methods("astra_attribute", generates=True))
        site.drive(plan, workflow_file("deft", "review"))  # the old way has none
        site.engine.score("run-1")
        client, history = old_way(site, plan, tmp_path / "old")

        assert set(client.jobs_made) == set(JOBS)
        rules = {"target", *(f"rounds.{step}#{n}" for step in ("route", "collect", "keep") for n in (1, 2))}
        ran = {name for name, state in site.states().items() if state == "succeeded"}
        assert ran == {*JOBS, *rules}
        found = [
            f"{name}: {line}"
            for name in JOBS
            for line in differences(
                comparable(site, site.job(name)), comparable(site, client.jobs_made[name])
            )
        ]
        assert not found, "\n".join(found)
        for number in (1, 2):
            check_decisions(site, history[number].results, number)


def check_decisions(site, old, number):
    """The routing, the rows and the best model of a round."""
    route = site.outputs(f"rounds.route#{number}")
    assert route["status"] == old["mine-route"]["status"]
    assert cleaned(route["to_mine"]) == cleaned(old["mine-route"])
    rows, before = site.outputs(f"rounds.collect#{number}")["rows"]["selection"], old["train-selection"]
    assert rows["sample_ids"] == before["sample_ids"]
    assert rows["training_manifest"]["sha256"] == before["training_manifest"]["sha256"]
    kept = site.outputs(f"rounds.keep#{number}")
    assert kept["accepted"] == old["best"]["accepted"]
    assert kept[BEST]["checkpoint"]["sha256"] == old["best"]["checkpoint"]["sha256"]
