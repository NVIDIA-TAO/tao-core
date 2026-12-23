# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run spec and plan revisions (``khai.cv.run-spec.v1`` / ``khai.cv.plan.v1``).

A plan is revision 1 (the full base: its ``goal`` and ``agreement``) plus later revisions that store only
their ``decision`` and the agreement fields they change (``changes``), linked to the revision before them;
``agreement_at`` merges one plan's revisions into the agreement in force at a revision. A ``RunSpec`` is one
revision's pinned run: everything one runner needs to run its own loop (one gear on one model), with every
input pinned. The CV agent's fine-tune loop owns the plan and its revisions and runs one revision at a time,
as a gear session on the harness host (``khai.harness.cv.runner``).
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional, Union

from pydantic import Field, create_model, model_validator

from khai.core.cv.kpi import Direction, Kpi
from khai.core.cv.schema.common import (
    Budget,
    Document,
    Object,
    OpenDocument,
    Ref,
    Sha256,
    Text,
    Versioned,
)
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.schema.request import Decisions, InputArtifact, Request
from khai.core.cv.schema.workflow import Deployment, WorkflowRef
from khai.core.cv.validation import digest
from khai.core.cv.vocab import DecisionSource, Role

# Task scoring options (class vocabulary, ignore index, ...) per task profile, validated by that profile's
# options_schema. The planner sets them once per plan, so every candidate is scored the same way.
Scoring = dict[str, Object]


class Pins(Document):
    """What a run spec or plan is pinned to: the khai.op version, the GPU image, the pack source, the registry
    release and the policy version.
    """

    khai_cv_version: Text
    image: Optional[str] = None  # pinned GPU image digest
    pack_source_digest: Optional[str] = None  # rejected if the pack changed after planning
    registry_release: Optional[str] = None  # the registry release the catalog / selection used
    policy_version: Optional[str] = None


class RunModelConfig(OpenDocument):
    """The model a run spec runs: its id, family, variant, tasks and configuration."""

    id: Optional[Text] = None
    family: Optional[Text] = None
    variant: Optional[Text] = None
    tasks: Optional[list] = None
    config: Optional[Object] = None


class RunSpec(Document):
    """One plan revision's pinned run (``khai.cv.run-spec.v1``): everything one runner needs to run its own
    loop of one gear, with every input pinned. ``binding``: the model binding it runs; ``checkpoint`` and
    ``datasets``: the pinned starting weights and the datasets by role; ``run_digest``: the digest of its
    identifying fields (``RUN_DIGEST_FIELDS``), which the host's preflight re-checks.
    """

    plan_id: Optional[Text] = None  # the plan whose revision this spec runs
    revision: Optional[int] = Field(None, ge=1)
    workflow: Text  # the workflow id: predefined or custom
    workflow_version: int = Field(ge=1)
    workflow_ref: Optional[WorkflowRef] = None  # predefined, or custom (config in the plan's request)
    settings: Object  # validated against the workflow's settings schema
    binding: Optional[Text] = None  # model binding / candidate id; None for a model-free run
    model: Optional[RunModelConfig] = None
    config: Object = {}  # overrides of the binding's configuration, applied to this run's pack Jobs
    checkpoint: Optional[Ref] = None
    datasets: dict[Role, Ref] = {}
    # the ``if_present`` roles staging left out because their location was not there ({role: location});
    # not identifying: the run is the same whether the optional role is there or not
    skipped_datasets: Optional[dict[Role, Text]] = None
    inputs: dict[str, Object] = {}  # slot -> the InputArtifact staged into it
    # the plan's earlier analysis-bundle results, marked ``evidence_only``: the run's decide
    # requests carry them as evidence (the run-context document's ``evidence`` member)
    evidence: Optional[list[Object]] = None
    scoring: Optional[Scoring] = None  # {task_id: options}: the same for every run spec
    methods: Optional[dict[Text, MethodSpec]] = None  # resolved choices scoped to this run
    # the DEFT endpoint ({model, base_url}) a data gear run's decide requests use, pinned at spec
    # time (``sessions.GearSessions._pin_decision_endpoint``); the credential reference is in
    # ``methods.gap_analysis.params.api_key_env``, never here
    decision_endpoint: Optional[Object] = None
    kpi: Optional[Kpi] = None  # {objectives, guards}; met = every objective reached, every guard held
    gear: Optional[Text] = None  # the gear whose stage this run is, by name
    decisions: Optional[Decisions] = None
    budget: Optional[Budget] = None
    pins: Optional[Pins] = None
    run_digest: Optional[Sha256] = None


class RunModel(Document):
    """The model a revision runs: a site binding and its starting checkpoint (None: the binding's own).
    ``config``: nested model-config overrides passed to the binding (the same shape as
    ``RunSpec.model.config``); an HPO run's flat ``hyperparameters`` become it through
    ``config.tuning.as_config``.
    """

    binding: Text
    checkpoint: Optional[Ref] = None
    config: Optional[Object] = None


class Goal(Document):
    """What the plan is for, fixed for its life; changing any of it is a new plan."""

    request: Request  # the completed, normalized CV request
    defaults_applied: list[str] = []
    task_digest: Sha256


class Agreement(Document):
    """What the user agreed to run; a later revision may change any field (a gear change is a workflow
    change).
    """

    workflow: Text  # a predefined workflow id, or the request's custom workflow id
    # ``loop``: the plan's policy (``Request.loop``); new revision-1 agreements carry it, a revision
    # written before it reads as ``optimize``.
    loop: Literal["optimize", "task"] = "optimize"
    gear: Text  # the gear it runs, by the name its describe document declares (a gear change is a revision)
    settings: Object = {}
    model: Optional[RunModel] = None  # None: a model-free workflow (no candidates)
    candidates: list[Text] = []
    inputs: dict[str, InputArtifact] = {}  # slot -> artifact staged before the first step
    kpi: Optional[Kpi] = None
    budget: Budget  # the plan's total
    run_budget: Optional[Budget] = None  # this revision's share
    deployment: Optional[Deployment] = None


def _changes_valid(self):
    """A revision changes at least one agreement field, and a change gives the whole new value (it cannot
    clear a field); ``ValueError`` otherwise.
    """
    changed = self.model_fields_set
    if not changed:
        raise ValueError("a revision changes at least one agreement field")
    if any(getattr(self, name) is None for name in changed):
        raise ValueError("a change replaces the whole field; it cannot clear a field")
    return self


AgreementChanges = create_model(
    "AgreementChanges",
    __base__=Document,
    __doc__="The agreement fields one revision changes; each replaces the whole field.",
    __validators__={"_changes_valid": model_validator(mode="after")(_changes_valid)},
    **{name: (Optional[field.annotation], None) for name, field in Agreement.model_fields.items()},
)


class Decision(Document):
    """Why a revision exists: who decided, the command, the reason and, for a supervisor decision, the judged
    result of the previous revision's run.
    """

    by: DecisionSource
    command: Text
    reason: Text
    judgment: Optional[Object] = None


class PlanRevision(Versioned):
    """One revision of a plan (``khai.cv.plan.v1``). Revision 1 is the base (``goal`` + full ``agreement``,
    and the replan link when the plan replaced another); every later revision holds only its ``decision``
    and ``changes``, and its parent is the revision before it.
    """

    plan_id: Text
    revision: int = Field(ge=1)
    created_at: Text
    goal: Optional[Goal] = None
    agreement: Optional[Agreement] = None
    parent_plan_id: Optional[Text] = None
    replan_reason: Optional[Text] = None
    decision: Optional[Decision] = None
    changes: Optional[AgreementChanges] = None

    @model_validator(mode="after")
    def _revision_shape(self):
        """Revision 1 carries the base (``goal`` and ``agreement``, no ``decision``/``changes``); a later
        revision carries only its ``decision`` and ``changes``. ``parent_plan_id`` and ``replan_reason``
        come together. ``ValueError`` naming the rule.
        """
        if self.revision == 1:
            if self.goal is None or self.agreement is None:
                raise ValueError("revision 1 carries goal and agreement")
            if self.decision is not None or self.changes is not None:
                raise ValueError("revision 1 carries no decision or changes")
        else:
            if self.decision is None or self.changes is None:
                raise ValueError("a revision after the first carries decision and changes")
            base = (self.goal, self.agreement, self.parent_plan_id, self.replan_reason)
            if any(field is not None for field in base):
                raise ValueError("a revision after the first carries no goal, agreement or replan link")
        if (self.parent_plan_id is None) != (self.replan_reason is None):
            raise ValueError("parent_plan_id and replan_reason come together")
        return self


def agreement_at(revisions: Sequence[Mapping[str, Any]], revision: int) -> dict[str, Any]:
    """The agreement in force at ``revision``: revision 1's agreement with the changes of revisions
    2..``revision`` applied in order, each changed field replacing the whole field; checked as an
    ``Agreement``. ``ValueError`` unless ``revisions`` are one plan's revisions 1..n in order (each checked
    as a ``PlanRevision``) and ``1 <= revision <= n``.
    """
    if not revisions:
        raise ValueError("a plan has at least its revision 1")
    checked = [PlanRevision.check(item, "plan revision") for item in revisions]
    if [item["revision"] for item in checked] != list(range(1, len(checked) + 1)):
        raise ValueError("revisions must be one plan's revisions 1..n in order")
    if len({item["plan_id"] for item in checked}) != 1:
        raise ValueError("revisions must belong to one plan")
    if not 1 <= revision <= len(checked):
        raise ValueError(f"revision must be between 1 and {len(checked)}")
    agreement = dict(checked[0]["agreement"])
    for item in checked[1:revision]:
        agreement.update(item["changes"])
    Agreement.check(agreement, "merged agreement")
    return agreement


# The v1 experiment definition (payload ``khai.cv.experiment-definition.v1``), replaced by the CV request.
class MetricIdentity(Document):
    """An experiment definition's metric: its id, direction, unit and protocol."""

    id: Text
    direction: Direction
    unit: Text
    protocol: Text


class Objective(Document):
    """An experiment definition's objective: a task profile's metric, with its target or KPI."""

    task_profile: Text
    metric: MetricIdentity
    simulation: bool
    target: Optional[float] = None
    kpi: Optional[Kpi] = None
    description: Optional[Text] = None


class Experiment(Document):
    """One experiment of a definition: a binding, its checkpoint, the workflow it runs and that workflow's
    settings.
    """

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    binding: Text
    checkpoint: Ref
    workflow: Union[Text, Object]  # a predefined id or alias, or a workflow config
    settings: Optional[Object] = None


class DefinitionBudget(Document):
    """An experiment definition's budget: experiments, model operations and wall-clock seconds."""

    max_experiments: int = Field(ge=1)
    max_model_operations: int = Field(ge=1)
    wall_clock_s: Optional[float] = Field(None, gt=0)


class ExperimentDefinition(Document):
    """The v1 experiment definition (``khai.cv.experiment-definition.v1``): an objective, the datasets by role
    (proxy and benchmark required), the experiments and their budget.
    """

    schema_version: Literal[1]
    objective: Objective
    datasets: dict[Role, Ref]
    experiments: list[Experiment] = Field(min_length=1)
    budget: DefinitionBudget
    scoring: Optional[Scoring] = None  # {task: options}, the same for every run spec

    @model_validator(mode="after")
    def _scored_roles(self):
        """The datasets include the ``proxy`` and ``benchmark`` roles; ``ValueError`` naming the missing
        ones.
        """
        missing = {Role.PROXY, Role.BENCHMARK} - set(self.datasets)
        if missing:
            raise ValueError(f"datasets need roles {sorted(missing)}")
        return self


# The fields that identify a run spec (its ``run_digest``): the planner pins them, the runner re-checks
# them.
RUN_DIGEST_FIELDS = (
    "workflow",
    "workflow_version",
    "workflow_ref",
    "gear",
    "decisions",
    "settings",
    "binding",
    "checkpoint",
    "datasets",
    "kpi",
    "scoring",
)


def run_digest(spec: Mapping[str, Any]) -> str:
    """The digest of a run spec's identifying fields (missing fields count as ``None``)."""
    optional = {"methods": spec["methods"]} if spec.get("methods") is not None else {}
    return digest({**{key: spec.get(key) for key in RUN_DIGEST_FIELDS}, **optional})
