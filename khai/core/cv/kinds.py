# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Slot kinds: what a value a step ``gives`` a later step is (``§slot kinds`` of the design).

A kind id is ``<owner>/<name>@<major>`` — e.g. ``khai/checkpoint@1``. ``SLOT_KINDS`` names the
kind of every slot tao-khai knows: the ones the engine itself fills or reads (``vocab.Slot``)
and every exchange slot — a slot one gear's step gives and another gear's step needs. Every
other slot is gear-private and named in that gear's ``steps.yaml`` top-level ``slots:`` table.
"""

import re
from dataclasses import dataclass

KIND_ID = re.compile(r"^[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*@[0-9]+$")


@dataclass(frozen=True)
class Kind:
    """A slot kind id ``owner/name@major``, parsed (``Kind.of``) or built from its parts."""

    owner: str
    name: str
    major: int

    @classmethod
    def of(cls, text: str) -> "Kind":
        """Parse ``owner/name@major``; ``ValueError`` naming the text when it is not a kind id."""
        if not KIND_ID.match(text):
            raise ValueError(f"Not a kind id (<owner>/<name>@<major>): {text!r}")
        owner, _, rest = text.partition("/")
        name, _, major = rest.partition("@")
        return cls(owner, name, int(major))

    def __str__(self) -> str:
        return f"{self.owner}/{self.name}@{self.major}"


# The kind of each slot tao-khai knows: the engine's own slots (``vocab.Slot``), then every
# exchange slot — one a step of one gear gives and a step of another gear needs (the gears'
# ``steps.yaml`` ``slots:`` tables hold each gear's private slots).
SLOT_KINDS = {
    # the engine's own slots (vocab.Slot)
    "checkpoint": "khai/checkpoint@1",
    "start": "khai/checkpoint@1",
    "evaluation": "khai/evaluation@1",
    "accepted": "khai/evaluation@1",
    "analysis_request": "khai/analysis-request@1",
    "code": "khai/code-bundle@1",
    "code_result": "khai/code-result@1",
    "code_workspace": "khai/code-files@1",  # a run_code step's output files manifest (``khai.code-files.v1``)
    # exchange slots
    "predictions": "khai/predictions@1",  # a gear's predict/infer -> the engine's evaluate_predictions
    "exported": "khai/model-export@1",  # model export -> deploy compile
    "selection": "khai/selection@1",  # data mine/augment/generate -> model train
    "scores": "khai/scores@1",  # deploy student_eval -> model keep_pareto
    "students": "khai/students@1",  # model search_student -> deploy measure_students/student_eval
    "student": "khai/student@1",  # model keep_pareto/quantize -> deploy student_eval
    "hyperparameters": "khai/hyperparameters@1",  # hpo propose_trial -> model train (tuning)
}

# The kinds a ``capabilities.provides`` entry's ``request`` and ``gives`` declare: the documents a
# ``{capability: name, of: bound_model}`` build entry's Job exchanges — the request one gear's
# layout sends and the result the bound model's image gives.
EMBED_REQUEST = "khai/embed-request@1"
EMBEDDINGS = "khai/embeddings@1"
MINING_SCORE_REQUEST = "khai/mining-score-request@1"
MINING_SCORES = "khai/mining-scores@1"

# The kind of the run-context document a decide Job's ``context`` names (staged like any other
# input file; ``schema.decisions.RunContext``).
RUN_CONTEXT = "khai/run-context@1"

# The kind of the task-contract document a Job's ``task_contract`` names (``schema.tasks.TaskProfile``,
# staged like any other input file): the model stack produces it in its ``tasks`` package; the host
# stages it and the data gear's analyzers read it (``khai.op.tasks.install``).
TASK_CONTRACT = "khai/task-contract@1"

# The kind of the scorer-bundle document a ``evaluate_predictions`` Job stages (``schema.scorers.
# ScorerBundle``): the model stack's plug-in builds it from its scoring package; the host stages it
# read-only and the Job's image imports it in memory (``khai.op.scorer_bundle``).
SCORER_BUNDLE = "khai/scorer-bundle@1"

# The kind of a predictions file an ``evaluate_predictions`` step reads (``ArtifactSchema.PREDICTIONS``:
# one serialized prediction per dataset row, ``khai.op``'s codec ``serialize``).
PREDICTIONS = SLOT_KINDS["predictions"]

# The kind of agent-written code a ``run_code`` step or a pack-slot override names (``schema.code``).
CODE_BUNDLE = SLOT_KINDS["code"]

# The kinds a request may stage as an ``inputs`` artifact: each has a stager in the runner
# (``khai.harness.cv.runner.workflows._INPUT_STAGERS``) producing the slot value shape a step
# giving that slot would. Anything else is refused ``input_kind_not_stageable``.
STAGEABLE_INPUTS = frozenset(
    {
        SLOT_KINDS["exported"],
        SLOT_KINDS["analysis_request"],
        SLOT_KINDS["code"],
        SLOT_KINDS["code_workspace"],
    }
)

# stageable kind id -> the ``ArtifactSchema`` a ``{from_stage, slot}`` input's ``uri`` resolves
# to: the slot's artifact refs hold every file its value named (a graph, the metadata document,
# sidecars); the document the kind's stager parses is this one's. A stageable kind absent here
# gives no document a stage's refs resolve to.
STAGED_INPUT_DOCS = {
    SLOT_KINDS["exported"]: "model-export-metadata",  # ArtifactSchema.EXPORT_METADATA
    SLOT_KINDS["analysis_request"]: "json.v1",  # ArtifactSchema.JSON: the request document
    SLOT_KINDS["code"]: "khai.code-bundle.v1",  # ArtifactSchema.CODE_BUNDLE: the bundle itself
    SLOT_KINDS["code_workspace"]: "khai.code-files.v1",  # ArtifactSchema.CODE_FILES: the files manifest
}


def kind_accepted(input_kind: object, slot_kind: str) -> bool:
    """Whether an ``inputs`` artifact of ``input_kind`` fills a slot of ``slot_kind``: the same
    kind (a batch-size-form ``export.json`` upgrades through ``read_export`` inside the same
    ``khai/model-export@1`` kind).
    """
    return input_kind == slot_kind
