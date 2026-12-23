# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The golden step graphs: the predefined workflows' compiled graphs equal the fixtures produced on
the base (``fixtures/graphs/<id>.json``, ``fixtures/graphs.not_compiled.json``; made by
``/tmp/khai-plugin/fixtures/make_graphs.py``, whose compile path this test repeats: the production
``run_graph(BoundRunner(...))`` over the tests' ``deft_runner`` with the build-time dataset Jobs
answered in process). The fixtures were compiled by the in-process rules before they left
tao-khai; now a step type laid out by its gear's ``layout`` decision gets the gear's recorded
answer to its ``decide`` Job (``recorded_decides``): no rule of a gear runs here.

The accepted differences from the fixtures, each applied to the fixture by name and nothing
else. ``ACCEPTED`` names the ones of a graph that compiles (``deft_mining``, whose ``route`` and
``mine`` steps the data gear lays out; a transform fails when the fixture lacks what it changes):

* the accumulate Job is ``<mine id>_accumulate``, right after mining, instead of
  ``<train id>_accumulate`` before training (``_accumulate_after_mining``);
* the inputs of the decision Jobs the ``route`` layout adds (``<round>_route_settings``,
  ``<round>_route``) carry no ``ask: false``: whether a decision may ask is the Job's own flag,
  not a field of its input (``_ask_is_the_jobs_flag``);
* a null ``previous`` is left out of the first round's ``i1_route_settings`` and
  ``i1_select_accumulate`` inputs (``_null_previous_left_out``);
* the routing input carries ``enhancers``, naming the one enhancer the layout configures
  (``_routing_names_its_enhancers``);
* the routing rules name ``attribute.confusion``, routed to the mining enhancer like
  ``attribute.violation`` (``_confusion_routed_to_mining``);
* a later round's ``train`` reads its ``selection`` with an ``else`` fallback to the previous
  round's accumulate Job, for a round whose mining is skipped (``_selection_falls_back``);
* mining choices are frozen on the graph, with the image-declared chunk size explicit in
  iteration settings (``_run_scoped_mining_methods``). The original selection bounds stay equal.

Every compiled graph also carries ``context``, the run-context reference its decide Jobs' inputs
stage: the fixture names the document's digest under the fixture URI, and the decide inputs that
read its members carry the ``{$context:}`` markers in place of the moved fields.

And of a workflow that does not compile (``graphs.not_compiled.json``):

* a step type the installed documents declare with neither a ``build`` list nor a ``layout``
  (``fit``, ``augment``) fails with the engine's one reason (``runner.steps.NOT_BUILT``) instead
  of the reason the deleted rules package gave (``_engine_reason``): the code, the step and the
  remediation are the recorded ones.

Accepted too, and not visible in a graph that compiles here: ``trained`` is recorded by the
mining entry (the same ``exclude`` links); a hybrid site's ``mine`` is seeds -> the model's
``score`` -> select -> accumulate (the fixture site mines with the neighbour selector); the
neighbour selector's ``mine`` has a build-time ``check_embeddings`` prepare Job from its layout (a
dataset-service Job of the build, no graph node); ``quantize`` with ``fp16`` sends no calibration
and ``compress`` takes its default search space from the workflow (both stop at the ``fit`` step,
which is not built); step-result based stage results come from the ``result`` decisions (no
graph node). Any other difference fails this test.
"""

import hashlib
import json
import re
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

from describe_fixtures import model_registry
from harness_cv_support import POLICY, deft_runner
from recorded_decides import RecordedDecisions

from khai.core.errors import KhaiError
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry, load_workflow
from khai.harness.cv.runner import default_workflows, steps
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.operations import RevisionOperations
from khai.harness.cv.runner.run_spec import run_graph
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.workflows import WorkflowSources, _stage_inputs

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODEL = "siglip2-pas"
CHECKPOINT_BYTES = b"khai golden-fixture checkpoint for siglip2-pas\n"
CHECKPOINT_URI = "file:///khai-fixtures/checkpoints/initial.pth"
DATASET_URI = "file:///khai-fixtures/data/{role}"
CONTEXT_URI = "file:///khai-fixtures/context/run-context.json"
KPI = {"objectives": [{"metric": "retrieval_map", "target": 0.9}]}
# One fixed settings block per workflow; a workflow missing here compiles with ``{}``.
SETTINGS = {
    "evaluate": {},
    "train": {"epochs": 2},
    "deft": {"iterations": 2, "embedding_space": POLICY["embedding_space"]},
    "deft_mining": {"iterations": 2, "embedding_space": POLICY["embedding_space"]},
    "hpo": {"trials": 2},
    "compress": {
        "deployment": {"device": "orin", "runtime": "trt"},
        "search_space": {"method": "catalog"},
    },
    "quantize": {},
}


ACCUMULATE = re.compile(r"\b(i\d+)_train_accumulate\b")  # the fixtures' accumulate Job ids
MINE_STEP = "select"  # the id of the DEFT workflows' mine step
NOT_BUILT = re.compile(r"(is not built yet: ).*$")
ROUTE_DECISIONS = re.compile(r"i\d+_route(_settings)?")  # the decision Jobs of a route step
ROUTING = re.compile(r"i\d+_route")  # a route step's routing Job
FIRST_ROUND = ("i1_route_settings", f"i1_{MINE_STEP}_accumulate")  # the Jobs with no earlier round
TRAIN = re.compile(r"i(\d+)_train")  # a round's train Job, in round order
ENHANCERS = [{"id": "select.annotated.embedding-neighbors", "version": "1.0.0"}]


def _inputs(graph: dict, ids: re.Pattern) -> list[tuple[re.Match, dict]]:
    """``(match, input)`` of every step whose id ``ids`` matches whole; at least one."""
    found = [(ids.fullmatch(step["id"]), step["input"]) for step in graph["steps"]]
    matched = [(match, step_input) for match, step_input in found if match]
    assert matched, f"The fixture has no step {ids.pattern}"
    return matched


def _accumulate_after_mining(graph: dict) -> dict:
    """``graph`` with every ``<round>_train_accumulate`` (id or link) named after the round's
    mine step; the Job already sits between the mine step and the train step."""
    renamed = ACCUMULATE.sub(rf"\1_{MINE_STEP}_accumulate", json.dumps(graph))
    assert renamed != json.dumps(graph), "The fixture has no <round>_train_accumulate"
    return json.loads(renamed)


def _ask_is_the_jobs_flag(graph: dict) -> dict:
    """``graph`` without the ``ask: false`` of a route step's decision inputs."""
    for _, step_input in _inputs(graph, ROUTE_DECISIONS):
        assert step_input.pop("ask") is False
    return graph


def _null_previous_left_out(graph: dict) -> dict:
    """``graph`` without the null ``previous`` of the first round's settings and accumulate."""
    for step_id in FIRST_ROUND:
        ((_, step_input),) = _inputs(graph, re.compile(step_id))
        assert step_input.pop("previous") is None
    return graph


def _routing_names_its_enhancers(graph: dict) -> dict:
    """``graph`` with ``enhancers`` in every routing input: the one enhancer its rules name."""
    for _, step_input in _inputs(graph, ROUTING):
        assert "enhancers" not in step_input
        step_input["enhancers"] = [dict(enhancer) for enhancer in ENHANCERS]
    return graph


def _confusion_routed_to_mining(graph: dict) -> dict:
    """``graph`` with ``attribute.confusion`` routed to the mining enhancer like
    ``attribute.violation`` in every routing input."""
    for _, step_input in _inputs(graph, ROUTING):
        rules = step_input["rules"]
        assert "attribute.confusion" not in rules
        rules["attribute.confusion"] = dict(rules["attribute.violation"])
    return graph


def _selection_falls_back(graph: dict) -> dict:
    """``graph`` with each later round's train ``selection`` falling back to the round
    before's accumulate Job."""
    rounds = [(int(match[1]), step_input) for match, step_input in _inputs(graph, TRAIN)]
    assert len(rounds) > 1, "The fixture has no later round's train"
    for number, step_input in rounds[1:]:
        assert "else" not in step_input["selection"]
        step_input["selection"]["else"] = {"$from": f"i{number - 1}_{MINE_STEP}_accumulate", "path": []}
    return graph


def _engine_reason(error: dict) -> dict:
    """A recorded ``not_implemented`` failure with the engine's reason for a step type that
    has neither a ``build`` list nor a ``layout``."""
    return {**error, "message": NOT_BUILT.sub(rf"\g<1>{steps.NOT_BUILT}", error["message"])}


def _run_scoped_mining_methods(graph):
    """The v2 method API makes the original policy's parameters and chunk default explicit."""
    assert "methods" not in graph
    params = {key: value for key, value in POLICY.items() if key != "embedding_space"}
    graph["methods"] = {"mining": {"name": "knn_embedding", "params": {**params, "chunk_size": 512}}}
    for step in graph["steps"]:
        if step["component"] == "decide.iteration.settings":
            configuration = step["input"]["configuration"]
            assert "chunk_size" not in configuration
            configuration["chunk_size"] = 512
    return graph


PREDICT_STEP = re.compile(r"i\d+_predict")  # a round's predict step, dropped for the evaluation's analysis
GAP_STEP = re.compile(r"i(\d+)_gap")  # a round's gap-analysis step


def _a_round_analyzes_the_kept_evaluation(graph: dict) -> dict:
    """``graph`` without its per-round ``predict`` steps: a round analyzes the kept checkpoint's
    evaluation — the first round's the baseline's, a later round's the ``keep_best`` ``evaluation``
    falling back to the baseline's — instead of scoring the proxy again."""
    predict = {step["id"] for step in graph["steps"] if PREDICT_STEP.fullmatch(step["id"])}
    assert predict, "The fixture has no predict steps"
    graph["steps"] = [step for step in graph["steps"] if step["id"] not in predict]
    for match, step_input in _inputs(graph, GAP_STEP):
        number = int(match[1])
        previous = {"$from": f"i{number - 1}_predict", "path": ["analysis_request"]}
        assert step_input == {
            "$from": f"i{number}_predict",
            **({"else": previous} if number > 1 else {}),
            "path": ["analysis_request"],
        }
        fallback = {"$from": "baseline", "path": ["analysis_request"]}
        step_input.clear()
        step_input.update(
            fallback
            if number == 1
            else {
                "$from": f"i{number - 1}_best",
                "else": fallback,
                "path": ["evaluation", "analysis_request"],
            }
        )
    return graph


# workflow -> the accepted differences of its fixture graph, applied in order; a graph that is
# not named equals its fixture as it is
ACCEPTED = {
    "deft_mining": (
        _a_round_analyzes_the_kept_evaluation,
        _accumulate_after_mining,
        _ask_is_the_jobs_flag,
        _confusion_routed_to_mining,
        _null_previous_left_out,
        _routing_names_its_enhancers,
        _selection_falls_back,
        _run_scoped_mining_methods,
    ),
}


class NoJobDatasets:
    """The dataset services graph building calls, answered without a Job; ``services`` records
    each ``prepare`` Job it was asked (operation, task profiles)."""

    def __init__(self):
        self.services = []

    def check_disjoint(self, datasets, data_format=None, task_profiles=()):
        return {role: {"format": data_format, "embedding_spaces": [POLICY["embedding_space"]]}
                for role in datasets}

    def check_embeddings(self, datasets, space, task_profiles=()):
        return {}

    def service(self, operation, options, task_profiles=()):
        self.services.append((operation, tuple(task_profiles)))
        return {}


class NoJobOperations(RevisionOperations):
    """The revision's operations with the build-time Jobs answered in process: the dataset
    checks, and the layout decisions from the gears' recorded answers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.no_job_datasets = NoJobDatasets()

    def datasets(self):
        return self.no_job_datasets

    def decisions(self):
        return RecordedDecisions(self.client.cache)


def dataset_reference(role: str) -> dict[str, str]:
    """A fixed fake snapshot reference for ``role`` (never read: its digest is the role's name's)."""
    digest = hashlib.sha256(f"khai-fixture-dataset:{role}".encode()).hexdigest()
    return {"uri": DATASET_URI.format(role=role), "sha256": digest, "schema": "dataset"}


def run_spec(workflow, checkpoint) -> dict:
    """The run spec of ``workflow`` over the fixed inputs."""
    return {
        "plan_id": "plan_fixture",
        "revision": 1,
        "decisions": {"answerer": "policy"},
        "workflow": workflow.id,
        "workflow_version": workflow.version,
        "settings": SETTINGS.get(workflow.id, {}),
        **({"methods": {"mining": {"name": "knn_embedding", "params": {
            key: value for key, value in POLICY.items() if key != "embedding_space"
        }}}} if workflow.id in {"deft", "deft_mining"} else {}),
        "binding": MODEL,
        "checkpoint": checkpoint,
        "kpi": KPI,
        "datasets": {role: dataset_reference(role) for role in workflow.dataset_roles},
    }


def plain(value):
    """A frozen JSON tree (mapping proxies, tuples) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def error_record(error: KhaiError) -> dict:
    """What a failed compilation raised: the exception class and its ``ErrorInfo`` fields."""
    info = error.info
    return {
        "exception": type(error).__name__,
        "code": info.code,
        "message": info.message,
        "category": str(getattr(info.category, "value", info.category)),
        "retryable": info.retryable,
        "details": plain(info.details),
    }


class GoldenGraphsTests(unittest.TestCase):
    """Every predefined workflow compiles to its fixture graph (or its recorded failure)."""

    @classmethod
    def setUpClass(cls):
        # the model's catalog entry and configuration come from the describe fixtures'
        # ``capabilities`` (the offers path the host reads), so no gear package is installed
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        models = model_registry()
        registry = default_registry(models)
        binding = register_model(registry, BindingRequest(model=MODEL), models)
        runner = deft_runner(registry, root / "state")
        operations = runner.operations
        runner.operations = NoJobOperations(
            operations.client, operations.plan_id, operations.revision, operations.stage
        )
        (root / "initial.pth").write_bytes(CHECKPOINT_BYTES)
        stored = runner.artifacts.put_file(root / "initial.pth", "model-checkpoint")
        cls.checkpoint = {**stored, "uri": CHECKPOINT_URI}
        cls.runner = runner
        cls.bound = BoundRunner(runner, binding)
        cls.workflows = default_workflows()

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()
        cls.temporary.cleanup()

    def _compile(self, workflow_id):
        workflow = self.workflows.get(workflow_id)
        spec = run_spec(workflow, self.checkpoint)
        graph = run_graph(self.bound, spec)
        if run_graph(self.bound, spec) != graph:
            self.fail(f"{workflow_id}: two compilations of the same spec differ")
        graph = plain(graph)
        if graph.get("context") is not None:
            # the run context's digest is its canonical document; its store URI is a machine
            # path, so the graph names the fixture one like the datasets and checkpoint do
            graph["context"] = {**graph["context"], "uri": CONTEXT_URI}
        return graph

    def test_a_layouts_prepare_job_names_the_bound_task_profile(self):
        """A layout's ``prepare`` Jobs (the hybrid mine's ``check_embeddings``) name the bound
        task profile so its contract is staged for an image that does not publish it — without
        it the Job cannot resolve the snapshot's format."""
        operations = self.runner.operations
        operations.no_job_datasets.services.clear()
        self._compile("deft_mining")
        self.assertIn(
            ("check_embeddings", ("embedding.retrieval.v1",)),
            operations.no_job_datasets.services,
        )

    def test_a_saved_spec_cannot_replay_another_version_of_the_same_workflow(self):
        workflow = self.workflows.get("deft_mining")
        spec = {**run_spec(workflow, self.checkpoint), "workflow_version": 1}
        with self.assertRaises(KhaiError) as refused:
            run_graph(self.bound, spec)
        self.assertEqual(refused.exception.code, "workflow_mismatch")
        self.assertIn("Reapprove", str(refused.exception))

    def test_a_run_specs_config_overrides_ride_the_graph(self):
        """A spec's ``config`` — a next-stage decision's ``settings.config`` lifted into the session
        job's ``config`` — reaches the run's pack Jobs through the graph, as ``methods`` does."""
        workflow = self.workflows.get("evaluate")
        override = {"export": {"input_height": 256, "input_width": 256}}
        spec = {**run_spec(workflow, self.checkpoint), "config": override}
        graph = run_graph(self.bound, spec)
        self.assertEqual(graph["config"], override)

    def test_an_unset_deployment_option_takes_the_runs_deployment(self):
        """A ``type: deployment`` option a step leaves unset fills from the run's deployment: the
        request's ``deployment`` block fills the workflow's deployment-typed settings (the same
        fill the session makes), so a composed export -> compile needs no option value."""
        deployment = {"device": "orin", "runtime": "trt"}
        workflow = load_workflow(
            "id: composed\nversion: 1\ntitle: Composed\ndescription: x\n"
            "settings: {deployment: {$type: deployment}}\n"
            "baseline: []\n"
            "final: [{step: export, of: checkpoint}, {step: compile}]\n"
            "round: []\nrounds: 0\n"
        )
        spec = {**run_spec(workflow, self.checkpoint), "settings": {"deployment": deployment}}
        sources = WorkflowSources(workflows=WorkflowRegistry([workflow]))
        graph = run_graph(self.bound, spec, sources)
        built = {step["id"]: step for step in graph["steps"]}
        self.assertEqual(built["compile"]["input"]["deployment"], deployment)

    def test_a_model_free_run_stages_an_input_into_its_slot(self):
        """A workflow needing no model (``compile -> check_deployment``: ``compile``/``measure``
        are not model-pack operations): an ``inputs.exported`` artifact the run stages into the
        ``exported`` slot before the first step — no ``model``, no ``data``, no checkpoint.
        ``{$binding: model}`` resolves null; the slot value is the artifact's
        ``{uri, sha256, schema}`` (its kind as the schema), digest computed at staging.
        """
        root = Path(self.temporary.name)
        graph_file = root / "vision.onnx"
        graph_file.write_bytes(b"onnx bytes")
        digest = hashlib.sha256(b"onnx bytes").hexdigest()
        export_json = {
            "schema": "khai.export.v1", "model": "m", "format": "onnx", "opset_version": 17,
            "batch_size": -1, "source": "0" * 64, "producer": {"package": "khai", "version": "1"},
            "graphs": [{
                "name": "vision",
                "file": {"path": "vision.onnx", "sha256": digest, "size_bytes": 10},
                "inputs": [{"name": "i", "dtype": "float32", "shape": [1]}],
                "outputs": [{"name": "o", "dtype": "float32", "shape": [1]}],
            }],
            "validation": {"onnx_checker": True},
        }
        exported = root / "export.json"
        exported.write_text(json.dumps(export_json))
        artifact = {"kind": "khai/model-export@1", "uri": exported.as_uri()}
        deployment = {"device": "orin", "runtime": "trt"}
        workflow = load_workflow(
            "id: deploy_exported\nversion: 1\ntitle: Deploy an exported artifact\n"
            "description: x\nsettings: {deployment: {$type: deployment}}\n"
            "baseline: []\nfinal: [{step: compile}, {step: check_deployment}]\n"
            "round: []\nrounds: 0\n",
            given=("exported",),
        )
        spec = {
            **run_spec(workflow, None),
            "binding": None,
            "settings": {"deployment": deployment},
            "inputs": {"exported": artifact},
        }
        sources = WorkflowSources(workflows=WorkflowRegistry([workflow]))
        graph = run_graph(BoundRunner(self.runner, None), spec, sources)
        built = {step["id"]: step for step in graph["steps"]}
        staged = built["compile"]["input"]["exported"]
        self.assertEqual(staged["metadata"]["sha256"], hashlib.sha256(exported.read_bytes()).hexdigest())
        self.assertEqual(staged["metadata"]["schema"], "model-export-metadata")
        self.assertEqual(
            staged["files"],
            [{"uri": graph_file.resolve().as_uri(), "sha256": digest, "schema": "dataset-file"}],
        )
        self.assertIsNone(built["compile"]["input"].get("model"))
        self.assertEqual(built["check_deployment"]["input"]["compiled"]["$from"], "compile")

    def test_an_exported_input_resolves_from_the_store_when_its_uri_is_a_job_path(self):
        """The ``{from_stage, slot}`` artifact an ``exported`` input stages names the file's
        container path — unreachable on the host; the store's copy by digest stands for it, as
        does each file ``export.json`` lists (a GPU check's follow-up compile died
        ``FileNotFoundError`` before this)."""
        root = Path(self.temporary.name)
        graph_file = root / "vision.onnx"
        graph_file.write_bytes(b"onnx bytes")
        digest = hashlib.sha256(b"onnx bytes").hexdigest()
        export_json = {
            "schema": "khai.export.v1", "model": "m", "format": "onnx", "opset_version": 17,
            "batch_size": -1, "source": "0" * 64, "producer": {"package": "khai", "version": "1"},
            "graphs": [{
                "name": "vision",
                "file": {"path": "vision.onnx", "sha256": digest, "size_bytes": 10},
                "inputs": [{"name": "i", "dtype": "float32", "shape": [1]}],
                "outputs": [{"name": "o", "dtype": "float32", "shape": [1]}],
            }],
            "validation": {"onnx_checker": True},
        }
        exported = root / "export.json"
        exported.write_text(json.dumps(export_json))
        metadata = self.runner.artifacts.put_file(exported, "model-export-metadata")
        self.runner.artifacts.put_file(graph_file, "dataset-file")
        artifact = {
            "kind": "khai/model-export@1",
            "uri": "file:///khai/jobs/job-1/outputs/objects/not-on-host",
            "sha256": metadata["sha256"],
        }
        staged = _stage_inputs(self.runner, {"exported": artifact})["exported"]
        self.assertEqual(staged["metadata"]["sha256"], metadata["sha256"])
        self.assertEqual(
            staged["files"],
            [
                self.runner.artifacts.held(digest, "dataset-file")
            ],
        )
        self.assertEqual(
            staged["provenance"],
            {
                "input": "exported",
                "checkpoint": {"schema": "model-checkpoint", "sha256": "0" * 64},
            },
        )

    def test_an_analysis_request_input_stages_as_the_document_predict_gives(self):
        """An ``analysis_request`` input: the JSON is parsed as the ``AnalysisRequest`` a
        ``predict`` step gives, and every artifact its ``context`` lists is verified by digest."""
        root = Path(self.temporary.name)
        predictions = root / "predictions.jsonl"
        predictions.write_bytes(b"preds")

        def ref(name, content):
            (root / name).write_bytes(content)
            return {
                "uri": (root / name).resolve().as_uri(),
                "sha256": hashlib.sha256(content).hexdigest(),
            }

        artifact = {
            "kind": "khai/analysis-request@1",
            "uri": (root / "analysis_request.json").as_uri(),
        }
        request = {
            "schema_version": 1,
            "task_profile": "embedding.retrieval.v1",
            "context": {
                "dataset_role": "proxy",
                "checkpoint": {**ref("ckpt.bin", b"ckpt"), "schema": "model-checkpoint"},
                "dataset": {**ref("data.bin", b"data"), "schema": "dataset"},
                "predictions": {
                    "uri": predictions.as_uri(),
                    "sha256": hashlib.sha256(b"preds").hexdigest(),
                    "schema": "model-predictions",
                },
                "protocol": "p",
            },
        }
        (root / "analysis_request.json").write_text(json.dumps(request))
        staged = _stage_inputs(self.runner, {"analysis_request": artifact})
        self.assertEqual(staged["analysis_request"]["task_profile"], "embedding.retrieval.v1")
        (root / "predictions.jsonl").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _stage_inputs(self.runner, {"analysis_request": artifact})

    def test_an_input_with_a_wrong_digest_is_refused_at_staging(self):
        """A stated ``sha256`` the bytes do not match fails ``_stage_inputs``' verification
        (``artifacts.path``), before any step is laid out."""
        root = Path(self.temporary.name)
        exported = root / "export.json"
        exported.write_text("{}")
        artifact = {
            "kind": "khai/model-export@1",
            "uri": exported.as_uri(),
            "sha256": "0" * 64,
        }
        workflow = load_workflow(
            "id: deploy_exported\nversion: 1\ntitle: Deploy\n"
            "description: x\nsettings: {deployment: {$type: deployment}}\n"
            "baseline: []\nfinal: [{step: compile}]\nround: []\nrounds: 0\n",
            given=("exported",),
        )
        spec = {
            **run_spec(workflow, None),
            "binding": None,
            "settings": {"deployment": {"device": "orin", "runtime": "trt"}},
            "inputs": {"exported": artifact},
        }
        sources = WorkflowSources(workflows=WorkflowRegistry([workflow]))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            run_graph(BoundRunner(self.runner, None), spec, sources)

    def test_the_compiled_workflows_equal_their_golden_graphs(self):
        golden = json.loads((FIXTURES / "graphs.not_compiled.json").read_text())
        compiled = {}
        for workflow_id in self.workflows.ids():
            try:
                compiled[workflow_id] = self._compile(workflow_id)
            except KhaiError as error:
                compiled[workflow_id] = {"error": error_record(error)}
        for workflow_id, expected in golden.items():
            self.assertEqual(
                compiled.get(workflow_id, {}).get("error"),
                _engine_reason(expected),
                f"{workflow_id} must fail as recorded",
            )
        for path in sorted((FIXTURES / "graphs").glob("*.json")):
            workflow_id = path.stem
            self.assertNotIn(
                "error",
                compiled.get(workflow_id, {}),
                f"{workflow_id} must compile",
            )
            expected = json.loads(path.read_text())
            for accepted in ACCEPTED.get(workflow_id, ()):
                expected = accepted(expected)
            self.assertEqual(
                compiled[workflow_id],
                expected,
                f"{workflow_id} graph differs from the golden fixture",
            )


if __name__ == "__main__":
    unittest.main()
