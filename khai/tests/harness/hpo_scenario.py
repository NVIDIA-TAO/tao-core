# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One ``hpo`` run on the scripted backend: the workflow the automl image declares (the describe
fixtures), compiled and run with two trials on ``siglip2-pas``. Every Job is scripted — the model's
``evaluate`` and ``train`` here, the gear's ``decide`` Jobs (the ``propose_trial`` layout and the
trial proposer) by the scripts the caller gives, else by the gear's recorded answers
(``recorded_decides``). Nothing of the gear runs in this process.
"""

import contextlib
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from describe_fixtures import model_registry
from harness_cv_support import described_offers, local_defaults, revision_operations
from scripted_jobs import Answer, Output, ScriptedJobs, dataset_reference

from khai.core.cv.vocab import Answerer, ArtifactSchema
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import default_workflows
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.operations import REQUEST_OPTION
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.steps.plan import RunInputs
from khai.harness.cv.runner.workflows import build
from khai.harness.cv.runner.workspace import WorkspaceProviders

FIXTURES = Path(__file__).resolve().parent / "cv" / "fixtures"
WORKFLOW, MODEL, TRIALS = "hpo", "siglip2-pas", 2
SETTINGS = {"trials": TRIALS}
KPI = {"objectives": [{"metric": "retrieval_map", "target": 0.9}]}
# What each evaluate Job scores, in order: the baseline, then one per trial (the first trial
# beats the baseline and the second does not, so keep-best keeps one and drops one).
SCORES = (0.5, 0.6, 0.55)
BINDING_DIGEST = "scripted-binding"


@dataclass
class ModelJobs:
    """The bound model's scripted Jobs: ``evaluate`` scores the next of ``SCORES`` on every
    metric, ``train`` writes a new checkpoint and echoes the trial's hyperparameters.
    """

    binding: Any
    evaluated: int = 0
    trained: int = 0
    hyperparameters: list = field(default_factory=list)

    def evaluate(self, job: Mapping[str, Any]) -> Answer:
        """The evaluator's result document for the Job's request, with its predictions file."""
        request = job["payload"]["options"][REQUEST_OPTION]
        score = SCORES[self.evaluated]
        self.evaluated += 1
        predictions = Output(b"[]\n", ArtifactSchema.PREDICTIONS.value)
        provenance = {
            "checkpoint": request["checkpoint"],
            "dataset": request["dataset"],
            "dataset_role": request["dataset_role"],
            "binding_digest": BINDING_DIGEST,
        }
        document = {
            "schema_version": 1,
            "metrics": dict.fromkeys(self.binding.spec.metrics, score),
            "protocol": self.binding.spec.metric["protocol"],
            "predictions": predictions.reference("predictions.json"),
            "embeddings": None,
            "assets": [],
            "provenance": provenance,
        }
        return Answer(document, {"predictions.json": predictions})

    def train(self, job: Mapping[str, Any]) -> Answer:
        """The trainer's result document: a checkpoint of its own for each training."""
        request = job["payload"]["options"][REQUEST_OPTION]
        self.trained += 1
        self.hyperparameters.append(request.get("hyperparameters"))
        checkpoint = Output(f"trial {self.trained} weights\n".encode(), ArtifactSchema.CHECKPOINT.value)
        document = {
            "schema_version": 1,
            "checkpoint": checkpoint.reference("model.pth"),
            "trained_sample_ids": [],
            "provenance": {"hyperparameters": request.get("hyperparameters") or {}},
        }
        return Answer(document, {"model.pth": checkpoint})


class HpoRun(contextlib.ExitStack):
    """The scenario: a runner over the scripted backend whose ``decide`` Jobs ``decisions``
    answers (component -> script; a component without one gets the gear's recorded answer). The
    describe fixtures' declarations must be installed.
    """

    def __init__(self, decisions: Mapping[str, Any]) -> None:
        super().__init__()
        self.root = Path(self.enter_context(tempfile.TemporaryDirectory()))
        models = model_registry()
        registry = default_registry(models)
        self.binding = register_model(registry, BindingRequest(model=MODEL), models)
        self.model = ModelJobs(self.binding)
        reports = {"evaluate": self.model.evaluate, "train": self.model.train}
        providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        self.jobs = ScriptedJobs(self.root / "compute", decisions, reports, store=providers.artifacts)
        operations = revision_operations(providers, self.jobs, ("plan_hpo", 1))
        options = RunnerOptions(
            operations=operations,
            defaults=local_defaults(),
            methods=described_offers().methods(),
        )
        self.runner = Runner(registry, providers, options)
        self.callback(self.runner.close)

    def inputs(self) -> RunInputs:
        """The run's inputs: a start checkpoint and a snapshot per dataset role of the workflow."""
        (self.root / "initial.pth").write_bytes(b"hpo scenario start checkpoint\n")
        schema = ArtifactSchema.CHECKPOINT.value
        checkpoint = self.runner.artifacts.put_file(self.root / "initial.pth", schema)
        roles = default_workflows().get(WORKFLOW).dataset_roles
        datasets = {role: dataset_reference(self.root, role) for role in sorted(roles)}
        return RunInputs(WORKFLOW, checkpoint, datasets, Answerer.POLICY, KPI, settings=dict(SETTINGS))

    def graph(self) -> dict[str, Any]:
        """The compiled graph of the run."""
        return build(BoundRunner(self.runner, self.binding), self.inputs())
