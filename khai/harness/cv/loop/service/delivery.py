# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The end of a plan in the KHAI CV service: its finish and its delivery.

``Delivery`` ends a plan as the plan supervisor decided (``finish``: the candidate to deploy
checked, the last revision written) and writes the plan's delivery folder whatever the finish:
the deployable model (the candidate's, else the best stage's checkpoint, when it is a local
file), its model card and the report of what every stage did.
"""

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from khai.core.cv.schema import workflow_id
from khai.core.errors import ValidationError
from khai.harness.cv.loop import run_record
from khai.harness.cv.loop.policies import policy_of, require
from khai.harness.cv.loop.records import LoopStatus, Plan, Stage, StageStatus
from khai.harness.cv.loop.service.next_stage import NextStage
from khai.harness.cv.loop.service.plans import PlanWrites, decision_fields
from khai.harness.cv.loop.service.run_records import RunRecords, _delivered_json
from khai.harness.cv.loop.service.schemas import (
    ARGUMENTS_MESSAGE,
    DECISION_SCHEMA,
    DELIVERY_DIR,
    GAP_REPORT_FILE,
    MODEL_CARD,
    MODEL_SUFFIX,
)
from khai.harness.cv.loop.service.stages import StageLifecycle
from khai.harness.cv.loop.service.state import ServiceState, checkpoint
from khai.harness.cv.loop.service.views import Views
from khai.harness.cv.registries.workflows import (
    CHECKPOINT,
    MINED_SELECTION,
    PlanProfile,
    resolve_workflow,
)
from khai.harness.cv.schema import require_schema
from khai.harness.cv.targets import ACCURACY, bound, meets

GAP_REPORT = "gap_report"  # the gap report's artifact name; ``GAP_REPORT_FILE`` is its delivered file
# the delivery folder's name of a delivered stage's artifact (``GearResult.artifacts``), when not its own
DELIVERY_FILES = {
    GAP_REPORT: GAP_REPORT_FILE,
    MINED_SELECTION: "mined_selection.json",
    "mined_samples": "mined_samples.jsonl",
}


class Delivery:
    """The finish and the delivery of one owner's plans; ``lifecycle`` records the judgment,
    ``plans`` writes the last revision, ``next_stage`` says what stays unmet and ``views`` gives
    the plan's targets."""

    def __init__(
        self,
        state: ServiceState,
        lifecycle: StageLifecycle,
        plans: PlanWrites,
        next_stage: NextStage,
        views: Views,
        records: RunRecords,
    ) -> None:
        self._state = state
        self._lifecycle = lifecycle
        self._plans = plans
        self._next_stage = next_stage
        self._views = views
        self._records = records

    def finish(self, plan_id: str, decision: Any) -> dict[str, Any]:
        """Judge the latest stage, end the plan as the decision says in a new revision, and write
        its delivery."""
        require_schema(DECISION_SCHEMA, decision, "invalid_decision", ARGUMENTS_MESSAGE)
        plan = self._state.owned_plan(plan_id)
        require(policy_of(plan).after_stage(self._next_stage.policy_view(plan)), "finish")
        decision = {
            **decision,
            "judgment": self._lifecycle.record_judgment(plan, decision.get("judgment")),
        }
        status = LoopStatus(decision["kind"])
        outcome = {"action": "finish", "kind": status.value, **decision_fields(decision)}
        if status is LoopStatus.CANDIDATE_FOUND:
            outcome["candidate"] = self._candidate(plan_id, decision["candidate"])
        ended = {**decision, "reason": self._end_reason(plan_id, decision)}
        plan = self._plans.revise(plan, outcome)
        self._state.store.update_plan(replace(plan, status=status, reason=ended["reason"]))
        response = {"plan_id": plan_id, "status": status.value, "revision": plan.revision}
        if "candidate" in outcome:
            response["candidate"] = outcome["candidate"]
        delivered = outcome.get("candidate") or self._best_stage(plan_id)
        response["delivery"] = self._deliver(plan, delivered, ended)
        return response

    def completed(self, plan_id: str) -> dict[str, Any]:
        """The delivery of a plan ended ``completed`` (a task plan closed): the best stage's model
        card — the stage's own measured values as its targets' judgment — and the plan's final run
        record, as ``finish`` gives an ended optimize plan's."""
        plan = self._state.store.plan(plan_id)
        candidate = self._best_stage(plan_id)
        return self._deliver(plan, candidate, {"judgment": self._measured(plan_id, candidate)})

    def _measured(self, plan_id: str, candidate: Mapping[str, Any] | None) -> Mapping[str, Any]:
        """A task plan's judgment of its delivered stage: its extracted values (nothing else
        judged it), ``met`` only where a target was given."""
        if not candidate:
            return {}
        stage = self._state.stage(plan_id, candidate["attempt"], candidate["stage"])
        return {
            "attempt": candidate["attempt"],
            "stage": candidate["stage"],
            "targets": {
                name: {
                    "value": target.get("value"),
                    "met": meets(target.get("value"), target)
                    if target["target"] is not None
                    else None,
                }
                for name, target in (stage.outcome or {}).get("targets", {}).items()
            },
        }

    def _end_reason(self, plan_id: str, decision: Mapping[str, Any]) -> str:
        """Why the plan ends: the decision's reason and, for an exhausted plan whose latest stage
        left something unmet that no offered gear addresses, which (``UNADDRESSED``).
        """
        if decision["kind"] != LoopStatus.EXHAUSTED.value:
            return decision["reason"]
        note = self._next_stage.unaddressed(self._state.store.stages(plan_id)[-1])
        return f"{decision['reason']} ({note})" if note else decision["reason"]

    def _best_stage(self, plan_id: str) -> dict[str, Any] | None:
        """Without a candidate, the best the plan has: the succeeded stage that meets the most
        targets, then the one best on the first target, then the latest (its checkpoint may be
        the starting one), named after the model it deploys.
        """
        succeeded = [
            stage
            for stage in reversed(self._state.store.stages(plan_id))
            if stage.status is StageStatus.SUCCEEDED
        ]
        if not succeeded:
            return None
        stage = max(succeeded, key=_score)
        return {
            "attempt": stage.attempt,
            "stage": stage.gear,
            "deploy_model": self._deployed(stage),
            "checkpoint": checkpoint(stage),
        }

    def _deployed(self, stage: Stage) -> str:
        """The model a stage's result deploys: the one it names (a stage that built another
        model), else the attempt's own.
        """
        model_id = self._state.attempt(stage.plan_id, stage.attempt).model_id
        return stage.outcome["artifacts"].get("student", model_id)

    def _deliver(
        self, plan: Plan, candidate: Mapping[str, Any] | None, decision: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The plan's delivery folder (``<workspace>/<plan>/delivery``), written whatever the plan's
        finish: the deployable model (the candidate's, else the best stage's checkpoint; when it is
        a local file and the workflow delivers a checkpoint: a gap analysis alone delivers no model),
        its model card (``model_card.json``: the task, the deployed model, where it came from, every
        target with its judged value and ``met``, the KPI's change from the baseline
        (``kpi_change``, ``run_record.kpi_change``), the file's sha256, what else
        the delivered stage's run gave (``artifacts``: references by slot name) and the local files of
        them copied into the folder, ``files``) and the plan's run
        record (``report.json``, final) and ``report.md`` printed from it (``run_record``).
        Returns where they are, with the card's ``kpi_change`` and the record's ``outcome`` (None for the
        DEFT loop), for the plan supervisor to report.
        """
        directory = self._state.workspace / plan.plan_id / DELIVERY_DIR
        directory.mkdir(parents=True, exist_ok=True)
        candidate = candidate or {}
        delivers_model = CHECKPOINT in self._profile(plan).delivers
        judged = self._judged(plan.plan_id, candidate, decision["judgment"])
        file = _copied(candidate, directory) if delivers_model else None
        delivered = _Delivered(candidate, judged, file)
        files = _deliver_files(directory, self._made(plan.plan_id, candidate)) if candidate else {}
        card = self._model_card(plan, delivered)
        if files:
            card["files"] = files
        if mined := _mined_summary(directory, files):
            card["mined"] = mined
        record = self._records.write(self._state.store.plan(plan.plan_id), card)
        card["kpi_change"] = run_record.kpi_change(record)
        (directory / MODEL_CARD).write_text(json.dumps(card, indent=2))
        return {
            "directory": str(directory),
            "model": str(delivered.file) if delivered.file else None,
            "model_card": str(directory / MODEL_CARD),
            "report": str(directory / run_record.REPORT_FILE),
            "record": str(directory / run_record.RECORD_FILE),
            "kpi_change": card["kpi_change"],
            "outcome": record["outcome"],
        }

    def _profile(self, plan: Plan) -> PlanProfile:
        """The plan profile of the plan's workflow: what it needs, may do, delivers and ends as."""
        task = plan.spec["source_task"]
        return resolve_workflow(
            task["workflow"], self._state.context.workflows, given=task.get("inputs") or {}
        ).profile()

    def _made(self, plan_id: str, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """What the delivered stage made besides its model: its outcome's own artifacts (a scripted
        stage's gap report) and its ``GearResult.artifacts`` carried in its outcome's ``slots``
        (its training's files, what a mining-only plan mined), name -> location."""
        if not candidate:
            return {}
        stage = self._state.stage(plan_id, candidate["attempt"], candidate["stage"])
        artifacts = (stage.outcome or {}).get("artifacts") or {}
        made = {
            name: location
            for name, location in artifacts.items()
            if name not in ("checkpoint", "slots")
        }
        for name, refs in self._slots(plan_id, candidate).items():
            first = refs[0] if refs else None
            if isinstance(first, Mapping) and first.get("uri"):
                made[name] = first["uri"]
        return made

    def _model_card(self, plan: Plan, delivered: "_Delivered") -> dict[str, Any]:
        """The delivery's ``model_card.json`` (see ``_deliver``)."""
        task, candidate, file = plan.spec["source_task"], delivered.candidate, delivered.file
        origin = {"attempt": candidate["attempt"], "stage": candidate["stage"]} if candidate else None
        model = self._state.attempt(plan.plan_id, candidate["attempt"]).model_id if candidate else None
        return {
            "plan_id": plan.plan_id,
            "revision": plan.revision,
            "task": task["task"],
            "workflow": workflow_id(task),
            "deployment": task.get("deployment"),
            "model": candidate.get("deploy_model"),
            "from": origin,
            "attempt_model": model,
            "targets": {
                name: _card_target(target, delivered.judged.get(name, {}))
                for name, target in self._views.view(plan)["targets"].items()
            },
            "file": file.name if file else None,
            "sha256": _sha256(file) if file else None,
            "source": candidate.get("checkpoint"),
            "datasets": {
                role: _dataset_card(role, entry)
                for role, entry in (task.get("data") or {}).items()
            },
            "artifacts": self._slots(plan.plan_id, candidate),
        }

    def _slots(self, plan_id: str, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        """What the delivered stage's run gave beside its checkpoint, as artifact references by slot
        name (an exported model, a kept trial's hyperparameters); empty when it gave nothing else.
        """
        if not candidate:
            return {}
        stage = self._state.stage(plan_id, candidate["attempt"], candidate["stage"])
        return stage.outcome["artifacts"].get("slots", {})

    def _judged(
        self, plan_id: str, candidate: Mapping[str, Any], judgment: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """The judged targets of the delivered stage: the finish judgment when it judged that stage,
        else the stage's own recorded judgment (none: every target stays unmet).
        """
        if not candidate:
            return {}
        if (judgment["attempt"], judgment["stage"]) == (candidate["attempt"], candidate["stage"]):
            return judgment["targets"]
        stage = self._state.stage(plan_id, candidate["attempt"], candidate["stage"])
        return (stage.judgment or {}).get("targets", {})

    def _candidate(self, plan_id: str, reference: Mapping[str, Any]) -> dict[str, Any]:
        stage = self._state.stage(plan_id, reference["attempt"], reference["stage"])
        judged = (stage.judgment or {}).get("targets", {})
        if (
            stage.status is not StageStatus.SUCCEEDED
            or stage.judgment is None  # judged: with no target to judge, every target is met
            or not all(target["met"] for target in judged.values())
        ):
            raise ValidationError(
                "invalid_candidate",
                "A candidate must be a succeeded stage judged to meet every target",
                {**reference, "status": stage.status.value},
            )
        return {
            **reference,
            "deploy_model": self._deployed(stage),
            "checkpoint": checkpoint(stage),
        }


@dataclass(frozen=True)
class _Delivered:
    """What a finished plan delivers: the ``candidate`` (the finish's, else the best stage's
    checkpoint; empty: nothing), the ``judged`` targets of its stage and the model ``file`` copied
    into the delivery folder (None: its checkpoint is not a local file).
    """

    candidate: Mapping[str, Any]
    judged: Mapping[str, Any]
    file: Path | None


def _dataset_card(role: str, entry: Any) -> dict[str, Any]:
    """One dataset role of the model card: its path (the request's ``uri`` — the delivery folder is
    the user's own), its ``source`` (``user_provided``: the request named the path; ``split`` would
    be KHAI-derived, none today) and ``sealed`` (the benchmark always; an entry the request marks).
    A pool's path joins its sources.
    """
    if isinstance(entry, Mapping) and "uri" not in entry:  # a pool: one entry per source
        path = {source: _dataset_card(role, part)["path"] for source, part in entry.items()}
        sealed = any(_dataset_card(role, part)["sealed"] for part in entry.values())
    else:
        path = entry if isinstance(entry, str) else entry.get("uri")
        sealed = bool((entry or {}).get("sealed")) if isinstance(entry, Mapping) else False
    return {"path": path, "source": "user_provided", "sealed": role == "benchmark" or sealed}


def _copied(candidate: Mapping[str, Any], directory: Path) -> Path | None:
    """The candidate's checkpoint copied into ``directory`` as ``<deploy_model><suffix>``; None when
    it is not a local file.
    """
    source = _local_file(candidate.get("checkpoint"))
    if source is None:
        return None
    target = directory / f"{candidate['deploy_model']}{source.suffix or MODEL_SUFFIX}"
    shutil.copyfile(source, target)
    return target


def _deliver_files(directory: Path, artifacts: Mapping[str, Any]) -> dict[str, str]:
    """Copy what the delivered stage made besides its checkpoint into the delivery folder: its training's
    files under ``training/``, its gap report as ``gap_report.json`` and, for a mining-only plan, what it
    mined as ``mined_selection.json`` and the mined pool rows as ``mined_samples.jsonl``
    (``DELIVERY_FILES``); name -> path in the folder of each one that is a local file."""
    files = {}
    for name, location in sorted(artifacts.items()):
        source = _local_file(location)
        if source is None:
            continue
        target = directory / DELIVERY_FILES.get(name, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[name] = str(target.relative_to(directory))
    return files


def _mined_summary(directory: Path, files: Mapping[str, str]) -> dict[str, Any] | None:
    """What a mining-only plan mined, from its delivered ``mined_selection.json``: the ``count`` of pool
    samples, ``by_kind`` (per failure kind routed to mining: its failures and their proxy samples) and
    the files holding the samples; None when the plan delivered no selection."""
    selection = _delivered_json(directory, files.get(MINED_SELECTION))
    if selection is None:
        return None
    return {
        "count": selection.get("count"),
        "by_kind": list(selection.get("by_kind") or []),
        "selection": files[MINED_SELECTION],
        **({"samples": files["mined_samples"]} if "mined_samples" in files else {}),
    }


def _card_target(target: Mapping[str, Any], judged: Mapping[str, Any]) -> dict[str, Any]:
    """A target as the model card shows it: the judged value and whether it met the target, null
    for a target not given (the plan reports what it measured)."""
    shown = {**target, "met": False, **judged}
    return {**shown, "met": None} if target["target"] is None else shown


def _score(stage: Stage) -> tuple[int, float]:
    """How good a succeeded stage is: the targets its values meet, then its value on the first
    target in that target's direction (no value: the worst).
    """
    measured = list((stage.outcome or {}).get("targets", {}).values())
    met = sum(meets(target["value"], target) for target in measured)
    first = (stage.outcome or {}).get("targets", {}).get(ACCURACY)
    if first is None or first["value"] is None:
        return met, -math.inf
    return met, first["value"] if bound(first["direction"]) == ">=" else -first["value"]


def _local_file(location: Any) -> Path | None:
    """The local file a checkpoint location names (a ``file:`` URI or a path), if it exists."""
    if not isinstance(location, str):
        return None
    path = Path(urlparse(location).path) if location.startswith("file:") else Path(location)
    return path if path.is_file() else None


def _sha256(path: Path) -> str:
    digest_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest_.update(block)
    return digest_.hexdigest()
