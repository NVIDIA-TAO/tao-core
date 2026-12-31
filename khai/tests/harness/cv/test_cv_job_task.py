# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``JobTask``: the Job of the CV worker images that a step card asks for, and how its answer is read."""

import json
from dataclasses import replace
from pathlib import PurePosixPath

import pytest
from cv_plan_support import (
    IMAGES,
    MODEL,
    PLAN_ID,
    SERVERS,
    cv_plan,
    default_models,
    endpoint,
    methods,
    workflow_file,
)
from workflow_support import RTX, worker

from khai.core.cv.container import CONTRACT_VERSION as CONTAINER
from khai.core.cv.container import Exit
from khai.core.cv.schema.packs import CONTRACT_VERSION
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ArtifactSchema
from khai.core.workflow.names import Cause
from khai.harness.cv.jobs import JobTask, JobTracing
from khai.harness.cv.objects import ObjectStore
from khai.harness.workflow.files import SiteFolder, StepFiles
from khai.harness.workflow.objects import bare
from khai.harness.workflow.services import Service, Services
from khai.harness.workflow.steps import StepCall, StepFailed
from khai.harness.workflow.store import StepKey
from khai.harness.workflow.workers import Placement

JOBS, DATA = PurePosixPath("/khai/jobs"), PurePosixPath("/khai/data")
WORKER = worker("w1", RTX, RTX)
VISION = "vision_model"


def loop():
    """The whole loop for a plan that cannot generate, and whose rounds have no review."""
    return workflow_file("data-gear", "generate", "review")


class Site:
    """The files of a site, and the Jobs of one compiled workflow file (the loop, unless told otherwise)."""

    def __init__(self, folder, document=None, *, services=SERVERS, machine=None, tracing=None, **plan):
        self.folder, self.objects = folder, ObjectStore(folder / "objects")
        servers = Services(services, machine)
        self.task = JobTask(self.objects, lambda plan_id: servers, default_models(), tracing)
        locked = cv_plan(**plan).compile(document or loop()).workflow
        steps = [*locked.before_loop, *(locked.loop.steps if locked.loop else ()), *locked.final]
        self.steps = {step.id: step for step in steps}
        (folder / "data" / "proxy").mkdir(parents=True)

    def model(self, name="a model"):
        """The checkpoint of a model."""
        return self.objects.put_json({"weights": name}, ArtifactSchema.CHECKPOINT)

    def data(self, role, *rows):
        """A frozen data set with an image for each row, as a snapshot step gives it."""
        images = {f"{row}.jpg": self.objects.put_json(row, ArtifactSchema.DATASET_FILE) for row in rows}
        manifest = self.objects.put_json(list(rows), ArtifactSchema.DATASET_FILE)
        files = {"annotations.jsonl": manifest, **images}
        value = {"role": role, "manifest": "annotations.jsonl", "files": files}
        return {**self.objects.put_json(value, ArtifactSchema.DATASET), "role": role}

    def evaluation(self, **changes):
        """The score of a model on the proxy set, with the request for its gap analysis."""
        context = {
            "dataset_role": "proxy",
            "checkpoint": self.model(),
            "dataset": self.objects.put_json(["q1"], ArtifactSchema.DATASET_FILE),
            "predictions": self.objects.put_json("predictions", ArtifactSchema.PREDICTIONS),
            "protocol": "khai-retrieval-cosine-map.v2",
        }
        ready = {
            "schema_version": 1,
            "task_profile": "embedding.retrieval.v1",
            "options": {"vocab_dir": str(DATA / "proxy")},
            "context": context,
        }
        vectors = self.objects.put_json("vectors", ArtifactSchema.EMBEDDINGS)
        return {"checkpoint": self.model(), "embeddings": vectors, "analysis_request": ready, **changes}

    def call(self, id, inputs, *, round=0, attempt=1, gpus=(), **changes):
        """One try of a step."""
        step = self.steps[id]
        call = StepCall(
            key=StepKey("run-1", step.name, round, attempt),
            plan_id=PLAN_ID,
            step=step,
            inputs={**dict.fromkeys(step.inputs), **inputs},
            settings=step.settings,
            runtime=step.runtime,
            scope={"loop": {"round": round}},
            folder=self.folder / "steps" / f"{id}-{attempt}",
            limit_seconds=60,
            placement=Placement("w1", gpus),
        )
        return replace(call, **changes)

    def program(self, call, on=WORKER):
        """The program of a try, the files of its container and its ``job.json``."""
        folders = (SiteFolder(self.folder / "data", DATA),)
        files = StepFiles("the-try", JOBS, folders)
        program = self.task.program(call, files, on)
        return program, files, files.documents["job.json"]

    def job(self, call, on=WORKER):
        """``job.json`` of a try."""
        return self.program(call, on)[2]

    def refused(self, call, on=WORKER):
        """Why a try cannot start."""
        with pytest.raises(StepFailed) as failed:
            self.program(call, on)
        return failed.value

    def scoring(self, id="baseline", role="proxy", **changes):
        """A try that scores a model."""
        inputs = {"checkpoint": self.model(), "dataset": self.data(role, "a", "b")}
        return self.call(id, inputs, gpus=(1,), **changes)

    def mining(self, **changes):
        """A try that picks rows for a routed failure."""
        decision = {"component": {"component_id": f"mine.{MODEL}"}, "query_sample_ids": ["q1"]}
        inputs = {
            "best": self.evaluation(),
            "proxy": self.data("proxy", "q1"),
            "pool": self.data("mining_pool", "p1"),
            "held_out": self.data("benchmark", "b1"),
            "gaps": {"provenance": {"report": self.objects.put_json("report")}},
            "routing": {"decisions": [decision]},
        }
        return self.call("mine", inputs, gpus=(0,), round=1, **changes)

    def training(self, **changes):
        """A try that trains on one row of the pool."""
        pool = self.data("mining_pool", "p1")
        rows = {"schema_version": 1, "count": 1, "sample_ids": ["p1"], "pool": pool, "provenance": {}}
        rows["training_manifest"] = self.objects.put_json(["p1"], ArtifactSchema.TRAINING_SAMPLES)
        inputs = {
            "checkpoint": self.model(),
            "validation": self.data("proxy", "q1"),
            "pool": pool,
            "rows": {"selection": rows, "generated": None},
        }
        return self.call("train", inputs, round=1, **{"gpus": (0,), **changes})


@pytest.fixture
def site(tmp_path):
    """A site with the Jobs of the whole loop."""
    return Site(tmp_path)


# ---- the program and its files -----------------------------------------------------------------------------
def test_a_step_starts_khai_op_on_its_job(site):
    program, files, _ = site.program(site.scoring())
    own = JOBS / "the-try"
    assert program.argv == (
        "khai-op", "run", "--job", f"{own}/job.json",
        "--inputs", f"{own}/inputs", "--outputs", f"{own}/outputs",
    )  # fmt: skip
    assert program.environment == {"KHAI_IMAGE_DIGEST": IMAGES["pytorch"].partition("@")[2]}
    assert (program.progress, program.cancel) == (f"{own}/progress.jsonl", f"{own}/cancel")
    assert not program.secrets and files.named == {}


def test_a_job_gets_each_stored_file_that_it_reads(site):
    """Those of the request, and those that a data set in it names. A file has its checksum as its name."""
    call = site.scoring()
    _, files, job = site.program(call)
    data = site.objects.read_json(bare(call.inputs["dataset"]))
    wanted = {call.inputs["checkpoint"]["sha256"], call.inputs["dataset"]["sha256"]}
    wanted |= {file["sha256"] for file in data["files"].values()}
    assert set(files.inputs) == wanted == set(files.digests.values())
    assert [one["sha256"] for one in job["inputs"]] == sorted(wanted)


def test_the_check_of_the_data_sets_reads_their_lists_and_no_image(site):
    sets = {"proxy": site.data("proxy", "q1", "q2"), "mining_pool": site.data("mining_pool", "p1")}
    _, files, job = site.program(site.call("disjoint", sets))
    assert len(files.inputs) == 4  # two data sets and their two lists
    assert set(job["payload"]["options"]["datasets"]) == set(sets)  # the plan has no other folder to compare


def test_a_folder_of_the_site_is_named_as_the_container_sees_it(site):
    folder = site.folder / "data" / "proxy"
    program, files, job = site.program(site.call("proxy", {"folder": str(folder)}))
    asked = {"location": str(DATA / "proxy"), "role": "proxy", "format": "retrieval.identities"}
    assert job["payload"]["options"] == asked and list(files.named) == [folder]


def test_the_job_is_saved_with_the_plan(site):
    call = site.scoring()
    job = site.job(call)
    assert json.loads((call.folder / "job" / "job.json").read_text()) == job


# ---- job.json ----------------------------------------------------------------------------------------------
def test_a_job_says_whose_it_is(site):
    job = site.job(site.mining(attempt=2))
    whose = {name: job[name] for name in ("plan_id", "run_id", "step_id", "attempt", "project_id", "stage")}
    assert whose == {
        "plan_id": PLAN_ID,
        "run_id": "run-1",
        "step_id": "rounds.mine.r1",
        "attempt": 2,
        "project_id": "the-try",
        "stage": "run",
    }
    assert job["operation"] == job["payload"]["operation"] == "mine"


def test_the_same_try_is_the_same_job(site):
    """After a restart of the gateway the worker finds the Job by its key."""
    first, again = site.job(site.scoring()), site.job(site.scoring())
    assert first == again and first["idempotency_key"] == first["payload"]["op_key"]
    others = [site.scoring(attempt=2), site.scoring("best-on-benchmark", "benchmark")]
    keys = {site.job(one)["idempotency_key"] for one in others}
    assert len(keys | {first["idempotency_key"]}) == 3


def test_only_a_final_score_may_open_the_test_set(site):
    assert "sealed_grant" not in site.job(site.scoring())["payload"]
    job = site.job(site.scoring("best-on-benchmark", "benchmark"))
    assert job["stage"] == "final_benchmark" and job["payload"]["sealed_grant"] is True


def test_the_model_runs_on_the_gpus_of_the_step_with_its_runtime_settings(tmp_path):
    document = loop()
    train = next(step for step in document["steps"][-1]["loop"]["steps"] if step["id"] == "train")
    train["with"] = {"runtime": {"dataset.train.num_workers": 3}}
    site = Site(tmp_path, document, gpus=2)
    config = site.job(site.training(gpus=(4, 6)))["payload"]["config"]
    assert (config["train"]["num_gpus"], config["train"]["gpu_ids"]) == (2, [0, 1])
    assert config["evaluate"]["gpu_ids"] == [0, 1]
    assert config["dataset"]["train"]["num_workers"] == 3


def test_a_training_setting_that_the_user_has_agreed_to_is_in_the_configuration_of_the_job(tmp_path):
    """In its request the training program takes only what a search may change, and refuses a batch size."""
    changes = {"train.optim.vision_lr": 0.0001, "dataset.train.batch_size": 16}
    site = Site(tmp_path, settings={"data-gear/train/train": {"hyperparameters": changes}})
    payload = site.job(site.training())["payload"]
    assert "hyperparameters" not in payload["options"]["request"]
    config, others = payload["config"], site.job(site.scoring())["payload"]["config"]
    assert (config["train"]["optim"]["vision_lr"], config["dataset"]["train"]["batch_size"]) == (0.0001, 16)
    assert config["train"]["optim"]["text_lr"] == others["train"]["optim"]["text_lr"]
    assert others["dataset"]["train"]["batch_size"] == 64  # the other steps have the model as it is


def test_a_job_without_a_model_says_so(site):
    folder = str(site.folder / "data" / "proxy")
    payload = site.job(site.call("proxy", {"folder": folder}))["payload"]
    assert (payload["contract_version"], payload["model"], payload["config"]) == (CONTRACT_VERSION, "", {})


def test_a_job_has_its_method_and_everything_else_that_it_decides_with(site):
    payload = site.job(site.mining())["payload"]
    options = payload["options"]
    policy = {"top_k": 25, "max_samples": None, "similarity_threshold": -1.0}
    assert options["methods"]["mining"] == {
        "name": "knn_embedding", "params": {**policy, "chunk_size": 512}
    }  # fmt: skip
    assert options["request"]["configuration"] == policy
    assert set(options["methods"]) == {"mining", "gap_analysis"}
    assert "embedding_space" in options and "tolerance" in json.dumps(payload["scoring"])


# ---- the request -------------------------------------------------------------------------------------------
def test_the_request_has_only_what_the_worker_knows(site):
    """No field that KHAI added, such as the role of a data set, and no empty line."""
    request = site.job(site.mining())["payload"]["options"]["request"]
    assert set(request["pool"]) == {"uri", "sha256", "schema"}
    assert request["exclude"] == []  # the first round has no rows yet
    assert [set(one) for one in request["heldout"]] == [{"uri", "sha256", "schema"}]


def test_an_analysis_starts_from_the_request_that_its_evaluation_has(tmp_path):
    site = Site(tmp_path, chosen=methods("astra_attribute"))
    ledger = site.objects.put_json("what was found before")
    inputs = {"evaluation": site.evaluation(), "rows": {"pool_used": 0.5}, "ledger": ledger}
    request = site.job(site.call("gap", inputs, round=2))["payload"]["options"]["request"]
    assert request["options"] == {
        "vocab_dir": str(DATA / "proxy"),
        "round": 2,
        "pool_used": 0.5,
        "previous_ledger": ledger,
    }
    first = site.job(site.call("gap", {"evaluation": site.evaluation()}, round=1))
    assert first["payload"]["options"]["request"]["options"] == {
        "vocab_dir": str(DATA / "proxy"), "round": 1, "pool_used": 0.0
    }  # fmt: skip


def test_a_score_that_cannot_be_analyzed_is_refused(site):
    failed = site.refused(site.call("gap", {"evaluation": site.evaluation(analysis_request=None)}, round=1))
    assert failed.cause is Cause.BAD_REQUEST and "there is no request to start from" in failed.message


def test_a_data_set_of_another_skill_says_its_role_in_its_file(site):
    data = bare(site.data("proxy", "a"))
    job = site.job(site.call("baseline", {"checkpoint": site.model(), "dataset": data}, gpus=(0,)))
    assert job["payload"]["options"]["request"]["dataset_role"] == "proxy"


def test_a_request_that_the_worker_would_refuse_is_never_sent(site):
    data = site.objects.put_json({"files": {}, "manifest": "rows"}, ArtifactSchema.DATASET)
    failed = site.refused(site.call("baseline", {"checkpoint": site.model(), "dataset": data}, gpus=(0,)))
    assert failed.cause is Cause.BAD_REQUEST
    assert failed.message == f'Invalid request of evaluate.{MODEL}: "dataset_role" is missing'


def test_a_stored_file_that_is_gone_is_told(site):
    call = site.scoring()
    (site.objects.root / call.inputs["checkpoint"]["sha256"]).unlink()
    assert site.refused(call).cause is Cause.BAD_REQUEST


# ---- the servers of a method -------------------------------------------------------------------------------
def analysis(site):
    """A try that calls the vision model."""
    return site.call("gap", {"evaluation": site.evaluation()}, round=1)


def test_a_method_calls_the_server_of_the_site_with_the_name_of_its_key(tmp_path):
    site = Site(tmp_path, chosen=methods("astra_attribute"))
    program, _, job = site.program(analysis(site))
    params = job["payload"]["options"]["methods"]["gap_analysis"]["params"]
    assert {name: params[name] for name in endpoint(VISION)} == endpoint(VISION)
    assert program.secrets == (SERVERS[VISION].key,)


def test_a_server_on_the_gateways_machine_is_reached_from_the_container(tmp_path):
    services = {**SERVERS, VISION: Service("http://127.0.0.1:8000/v1/", "a-vision-model", "VISION_KEY")}
    chosen = methods("astra_attribute")
    chosen["gap_analysis"]["params"]["base_url"] = "http://127.0.0.1:8000/v1"
    site = Site(tmp_path, chosen=chosen, services=services, machine="a" * 64)
    here = replace(WORKER, machine_id="a" * 64)
    job = site.job(analysis(site), here)
    url = job["payload"]["options"]["methods"]["gap_analysis"]["params"]["base_url"]
    assert url == "http://host.docker.internal:8000/v1/"
    assert site.refused(analysis(site), WORKER).cause is Cause.WORKER_NOT_READY  # it is another machine


@pytest.mark.parametrize(
    "approved, words",
    [
        (None, "was approved with none"),
        (
            Service("http://other.example/v1", "a-vision-model", "VISION_KEY"),
            "a-vision-model at http://other",
        ),
        (Service("http://vision.example/v1", "a-new-model", "VISION_KEY"), "a-new-model at http://vision"),
        (Service("http://vision.example/v1", "a-vision-model", "OTHER_KEY"), "Create a new plan"),
    ],
    ids=["no server", "another address", "another model", "another key"],
)
def test_a_plan_never_calls_another_server_than_the_approved_one(tmp_path, approved, words):
    """And a key goes to no other address than the one that the site's admin wrote."""
    services = {name: one for name, one in {**SERVERS, VISION: approved}.items() if one is not None}
    site = Site(tmp_path, chosen=methods("astra_attribute"), services=services)
    failed = site.refused(analysis(site))
    assert failed.cause is Cause.BAD_REQUEST and words in failed.message
    text = "The step calls the vision_model a-vision-model at http://vision.example/v1, but the plan was"
    assert failed.message.startswith(text)


def test_a_server_whose_key_the_gateway_does_not_have_is_called_without_one(tmp_path):
    """Not every server needs a key. The worker would refuse a program that asks for one that is not there."""
    services = {**SERVERS, VISION: replace(SERVERS[VISION], key=None)}
    site = Site(tmp_path, chosen=methods("astra_attribute"), services=services)
    program, _, job = site.program(analysis(site))
    assert program.secrets == ()
    assert job["payload"]["options"]["methods"]["gap_analysis"]["params"]["base_url"] == SERVERS[VISION].url


# ---- the trace of the vision model calls -------------------------------------------------------------------
TRACING = JobTracing("https://traces.example/v1/traces", "khai-test", "TRACE_KEY")


def told(program):
    """What a program is told about tracing."""
    return {name: value for name, value in program.environment.items() if name.startswith("KHAI_NEMO_RELAY")}


def test_a_gap_analysis_exports_the_trace_of_its_vision_model_calls(tmp_path):
    """As the gateway exports its own. The Job names the key; its value is not in it."""
    site = Site(tmp_path, chosen=methods("astra_attribute"), tracing=TRACING)
    program, _, job = site.program(analysis(site))
    assert told(program) == {
        "KHAI_NEMO_RELAY": "true",
        "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://traces.example/v1/traces",
        "KHAI_NEMO_RELAY_SERVICE_NAME": "khai-test",
        "KHAI_NEMO_RELAY_SESSION_ID": PLAN_ID,
    }
    assert "KHAI_IMAGE_DIGEST" in program.environment
    assert program.secrets == (SERVERS[VISION].key, "TRACE_KEY")
    untraced = Site(tmp_path / "untraced", chosen=methods("astra_attribute"))
    assert untraced.job(analysis(untraced)).keys() == job.keys()  # the Job itself says nothing about it


def test_no_other_job_is_told_about_tracing(tmp_path):
    """Not one that scores, and not a gap analysis that calls no model."""
    site = Site(tmp_path, tracing=TRACING)
    for call in (site.scoring(), site.training(), site.mining(), analysis(site)):
        program, _, _ = site.program(call)
        assert told(program) == {} and program.secrets == ()


def test_a_job_that_does_not_reach_the_trace_endpoint_runs_without_a_trace(tmp_path, caplog):
    tracing = replace(TRACING, endpoint="http://127.0.0.1:4318/v1/traces")
    site = Site(tmp_path, chosen=methods("astra_attribute"), machine="a" * 64, tracing=tracing)
    elsewhere, _, _ = site.program(analysis(site))
    assert told(elsewhere) == {} and elsewhere.secrets == (SERVERS[VISION].key,)
    assert "does not reach the trace endpoint" in caplog.text
    here, _, _ = site.program(analysis(site), replace(WORKER, machine_id="a" * 64))
    assert told(here)["KHAI_NEMO_RELAY_OTLP_ENDPOINT"] == "http://host.docker.internal:4318/v1/traces"


# ---- the answer --------------------------------------------------------------------------------------------
class Finished:
    """The outputs folder of a Job that has ended, as ``khai-op`` writes it. Its files are in ``objects/``."""

    def __init__(self, folder):
        self.folder = folder
        self.store = ObjectStore(folder / "objects")
        (folder / "operation.log").write_text("what the program printed")

    def file(self, value, schema="json.v1"):
        """A file that the Job made, named by the place where the container saw it."""
        made = self.store.put_json(value, schema)
        return {**made, "uri": f"file://{JOBS}/the-try/outputs/objects/{made['sha256']}"}

    def answer(self, value, **changes):
        """The Job's answer, its ``result.json`` and the list of its files."""
        report = self.store.put_json(value, ArtifactSchema.RESULT)
        result = {
            "contract_version": CONTRACT_VERSION,
            "operation": "evaluate",
            "model": MODEL,
            "task_profile": "",
            "status": "succeeded",
            "report": f"objects/{report['sha256']}",
            **changes,
        }
        (self.folder / "result.json").write_text(json.dumps(result))
        return self.listed()

    def listed(self, *left_out):
        """Write ``manifest.json``."""
        files = []
        for path in sorted(one for one in self.folder.rglob("*") if one.is_file()):
            name = path.relative_to(self.folder).as_posix()
            if name != "manifest.json" and name not in left_out:
                checksum = path.name if name.startswith("objects/") else file_sha256(path)
                files.append({"path": name, "kind": "file", "sha256": checksum, "schema": "x"})
        (self.folder / "manifest.json").write_text(json.dumps({"files": files}))
        return self.folder


@pytest.fixture
def finished(tmp_path):
    """The outputs folder of a Job."""
    folder = tmp_path / "outputs"
    folder.mkdir()
    return Finished(folder)


def scored(site, finished, call, **changes):
    """What an evaluation Job answers."""
    return {
        "schema_version": 1,
        "metrics": {"retrieval_map": 0.5, "recall_at_1": 0.5, "recall_at_5": 0.5},
        "protocol": "khai-retrieval-cosine-map.v2",
        "predictions": finished.file("predictions", ArtifactSchema.PREDICTIONS),
        "assets": [],
        "embeddings": None,
        "provenance": {
            "dataset": bare(call.inputs["dataset"]),
            "dataset_role": "proxy",
            "binding_digest": "0" * 64,
            "checkpoint": call.inputs["checkpoint"],
        },
        **changes,
    }


def test_the_outputs_of_a_step_are_in_the_answer(site, finished):
    call = site.scoring()
    answer = scored(site, finished, call)
    given = site.task.outputs(call, finished.answer(answer))
    assert set(given) == {"evaluation", "metrics"} and given["metrics"]["retrieval_map"] == 0.5
    # the model comes with its score, and every file is in KHAI's own store
    assert given["evaluation"]["checkpoint"] == call.inputs["checkpoint"]
    predictions = given["evaluation"]["predictions"]
    assert site.objects.read_json(predictions) == "predictions"
    # what the program said is kept with the plan, because its own folder is deleted
    assert (call.folder / "job" / "operation.log").read_text() == "what the program printed"
    assert json.loads((call.folder / "job" / "result.json").read_text())["status"] == "succeeded"


def test_a_frozen_data_set_knows_its_role(site, finished):
    call = site.call("pool", {"folder": str(site.folder / "data" / "proxy")})
    made = finished.file("a data set", ArtifactSchema.DATASET)
    given = site.task.outputs(call, finished.answer({"dataset": made, "profile": {}}, operation="snapshot"))
    assert given["dataset"]["role"] == "mining_pool" and given["dataset"]["sha256"] == made["sha256"]


def broken(site, finished, call, how):
    """The outputs folder of a Job whose answer cannot be used."""
    answer = scored(site, finished, call)
    folder = finished.answer(answer)
    predictions = folder / "objects" / answer["predictions"]["sha256"]
    if how == "no list":
        (folder / "manifest.json").unlink()
    elif how == "a list that is no JSON":
        (folder / "manifest.json").write_text("{")
    elif how == "a list of another form":
        (folder / "manifest.json").write_text('{"files": [{"path": "result.json"}]}')
    elif how == "no result":
        (folder / "result.json").unlink()
        finished.listed()
    elif how == "a result of another form":
        finished.answer(answer, status="done")
    elif how == "no answer":
        finished.answer(answer, report=None)
    elif how == "an answer of another form":
        finished.answer({**answer, "metrics": {"retrieval_map": 7}})
    elif how == "a file that is not there":
        predictions.unlink()
    elif how == "a file with other bytes":
        predictions.write_text("changed")
    elif how == "a file that is not listed":
        finished.listed(f"objects/{answer['predictions']['sha256']}")
    elif how == "a file of the gateway's machine":
        predictions.unlink()
        predictions.symlink_to(site.objects.path(site.model("a secret")))
    return folder


@pytest.mark.parametrize(
    "how, words",
    [
        ("no list", "The Job wrote no manifest.json"),
        ("a list that is no JSON", "A file of the Job is no JSON"),
        ("a list of another form", "Invalid manifest.json: "),
        ("no result", "The Job wrote no result.json"),
        ("a result of another form", "result.json"),
        ("no answer", "The Job wrote no answer"),
        ("an answer of another form", 'Invalid answer of evaluate: metrics: "recall_at_1" is missing'),
        ("a file that is not there", "which it did not write"),
        ("a file with other bytes", "is not the file that the Job lists"),
        ("a file that is not listed", "which KHAI does not have"),
        ("a file of the gateway's machine", "leads out of the outputs folder"),
    ],
)
def test_an_answer_that_cannot_be_used_says_why(site, finished, how, words):
    call = site.scoring()
    folder = broken(site, finished, call, how)
    with pytest.raises(StepFailed) as failed:
        site.task.outputs(call, folder)
    assert failed.value.cause is Cause.BAD_OUTPUT and words in failed.value.message


# ---- a failure ---------------------------------------------------------------------------------------------
def report(finished, **error):
    """``result.json`` of a Job that failed."""
    path = finished.folder / "result.json"
    path.write_text(json.dumps({"status": "failed", "error": error, "container_contract": CONTAINER}))
    return path


@pytest.mark.parametrize(
    "code, exit_code, cause",
    [
        ("op_failed", Exit.FAILED, Cause.PROGRAM_ERROR),
        ("vlm_rate_limited", Exit.FAILED, Cause.RATE_LIMITED),
        ("invalid_arguments", Exit.USAGE, Cause.BAD_REQUEST),
        ("not_implemented", Exit.NOT_IMPLEMENTED, Cause.BAD_REQUEST),
    ],
)
def test_a_failed_job_says_what_went_wrong(site, finished, code, exit_code, cause):
    call = site.scoring()
    failed = site.task.failure(
        call, report(finished, code=code, message="It broke", details={"layer": 3}), int(exit_code)
    )
    assert (failed.cause, failed.message) == (cause, f"It broke ({code})")
    assert failed.details == {"code": code, "error": {"layer": 3}}
    assert (call.folder / "job" / "operation.log").is_file()


def test_no_key_of_a_server_is_in_the_words_of_a_failure(site, finished):
    secret = "Bearer abcdefghijklmnopqrstuvwxyz0123456789"
    error = {"code": "op_failed", "message": f"401 for {secret}", "details": {"header": secret}}
    failed = site.task.failure(site.scoring(), report(finished, **error), int(Exit.FAILED))
    assert "abcdefghijklmnop" not in json.dumps([failed.message, failed.details])


@pytest.mark.parametrize("text", [None, "{", "[]", '{"status": "failed"}', '{"error": {"code": "x"}}'])
def test_a_program_that_says_nothing_leaves_it_to_the_exit_code(site, finished, text):
    path = finished.folder / "result.json"
    if text is not None:
        path.write_text(text)
    assert site.task.failure(site.scoring(), None if text is None else path, 137) is None
