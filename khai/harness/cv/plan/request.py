# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A request for CV work, from what the user asks for to the approved plan.

KHAI completes the request with the site's defaults and checks it (``khai.harness.cv.task``). Then it makes
sure that the workflow engine can run the work, so that nobody approves a plan that cannot run. The user sees
the complete request with its limits, and approves exactly that:

- how many GPUs the steps get is fixed in the proposal, because the GPU budget counts each of them
- so are the servers that the work calls; when the site changes one before the approval, the plan has to be
  proposed again
- what the plan may do after its Data Gear is part of the limits, with every setting (``extra``)
- the plan keeps the limits as the proposal showed them
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration, has_gpu_count
from khai.core.cv.defaults import with_methods
from khai.core.cv.schema import workflow_id
from khai.core.cv.vocab import Module, Role
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.methods import called_servers
from khai.harness.cv.plan.changes import changed_task, costs_more, server_text
from khai.harness.cv.plan.choices import problems
from khai.harness.cv.plan.data import folder, held_out, used_data
from khai.harness.cv.plan.extra import ExtraGears, grid_warnings
from khai.harness.cv.plan.models import GearModel, PlanModels
from khai.harness.cv.plan.prepare import CHECKPOINT_CHANGED
from khai.harness.cv.plan.spec import EXTRA_GEARS, PATIENCE, SERVERS, TEST_SET_HOURS, PlannedWork
from khai.harness.cv.plan.texts import limits_text
from khai.harness.cv.plan.values import bind_model
from khai.harness.cv.targets import own_kpi, wanted
from khai.harness.cv.task import PlanCompiler, PlanHeader, Replan
from khai.harness.workflow.plans.domain import Header, NewPlan
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, PlanLimits, Proposal

# Why a proposal cannot be approved any more
DEFT_PROFILE_CHANGED, SERVERS_CHANGED = "deft_profile_changed", "servers_changed"
GPUS_GONE = "gpu_count_unavailable"
_DEFAULT_RUNTIME = "budget.wall_clock_s = "  # how the line begins that says that KHAI has added the run time
_AGAIN = "Propose the plan again, and show the new proposal before the approval."


class Requests:
    """The requests on a site as it is configured now. ``workers``: the workers that are connected.
    ``vlm_check``: raises a ``KhaiError`` for a vision model that the user may not or cannot use."""

    def __init__(
        self,
        context: CvContext,
        defaults: SiteDefaults,
        workers: Callable[[], Sequence[WorkerRegistration]] | None = None,
        vlm_check: Callable[[str, str], None] | None = None,
    ) -> None:
        self.context, self.workers, self.models = context, workers, PlanModels(context, defaults)
        self.extra = ExtraGears(context)
        self.compiler = PlanCompiler(
            context, defaults, vlm_check, workers, fixed_gpus=True, extra_gears=self.extra.complete
        )

    # ---- the proposal ------------------------------------------------------------------------------------
    def draft(self, task: Any) -> dict[str, Any]:
        """The request, complete and checked (``PlanDomain.draft``)."""
        draft = self.compiler.draft(task)
        work = PlannedWork.of_draft(draft, self.context.workflows)
        found = problems(work) or list(self._refusals(work))
        if found:
            details = {"issues": found, "defaults_applied": draft["defaults_applied"]}
            raise ValidationError("invalid_task", "The task cannot be planned", details)
        summary, model = draft["summary"], self.models.model(work, self.models.first(work))
        constraints = {**summary["execution_constraints"], SERVERS: self._servers(work, model)}
        if work.scores_test_set:
            hours = self.context.defaults["planner"]["plan"]["final_benchmark_gpu_hours"]
            constraints["budget"] = {**constraints["budget"], TEST_SET_HOURS: hours}
        gears = self.extra.shown(work, model.host)
        if gears:
            constraints[EXTRA_GEARS] = gears
        warnings = [*(summary.get("warnings") or ()), *_unmeasured(work, model), *grid_warnings(gears)]
        shown = {
            **summary,
            "execution_constraints": constraints,
            "execution_disclosure": limits_text(constraints),
            **({"warnings": warnings} if warnings else {}),
        }
        return {**draft, "summary": shown}

    def _refusals(self, work: PlannedWork) -> Iterator[str]:
        """What the workflow engine cannot do of a request that is fine otherwise."""
        for role, entry in work.task["data"].items():
            if held_out(role, entry) and role != Role.BENCHMARK.value:
                yield f"data/{role}: only the benchmark can be sealed"
        for role, entry in used_data(work.workflow, work.task["data"]).items():
            path = folder(entry)
            if "://" in path or not PurePosixPath(path).is_absolute():
                yield f"data/{role}: KHAI needs a folder on the gateway's machine (its full path), not {path}"
        if type(work.patience) is not int or work.patience < 1:
            yield f"decisions/{PATIENCE}: must be a whole number of rounds, 1 or more; it is {work.patience}"
        model = self.models.model(work, self.models.first(work))
        spec = model.host.binding.spec
        if work.epochs is not None and not spec.manifest.get("supports_epochs"):
            yield f"{workflow_id(work.task)}/epochs: {model.host.id} does not take a number of epochs"
        try:
            binding = bind_model(self.context, model.host, model.config, work.gpus)
        except ValueError as error:
            yield f"model/config: {error}"
            return
        try:
            own_kpi(binding, work.gears["kpi"])
        except ValueError as error:
            yield f"kpi: {error}"

    def _servers(self, work: PlannedWork, model: GearModel) -> dict[str, dict[str, Any]]:
        """The servers that the steps of the plan call, each with its model and its address."""
        used = {Module.GAP_ANALYSIS.value: work.does("analyze"), Module.SYNTHETIC.value: model.generates}
        methods = with_methods(self.context.defaults, model.methods)["methods"]
        found = {}
        for module, method in model.methods.items():
            if used.get(module):
                for server, (_, endpoint) in called_servers(module, methods[module][method["name"]]).items():
                    found[server] = {"model": endpoint.get("model"), "base_url": _url(endpoint["base_url"])}
        return dict(sorted(found.items()))

    # ---- the approval ------------------------------------------------------------------------------------
    def stale(self, draft: Mapping[str, Any]) -> dict[str, Any] | None:
        """Why a draft cannot be approved any more (``PlanDomain.stale``): a server that the plan calls is
        another one now, or no worker has its GPUs."""
        change = deft_change(self.context, draft["summary"])
        if change is not None:
            return {"code": DEFT_PROFILE_CHANGED, "message": deft_change_text(change), "details": change}
        work = PlannedWork.of_draft(draft, self.context.workflows)
        return self._changed_servers(work) or self._gpus_gone(work)

    def _changed_servers(self, work: PlannedWork) -> dict[str, Any] | None:
        shown = work.constraints.get(SERVERS) or {}
        now = self._servers(work, self.models.model(work, self.models.first(work)))
        changed = [name for name in sorted({*shown, *now}) if shown.get(name) != now.get(name)]
        if not changed:
            return None
        said = "; ".join(
            f"{name} was {server_text(shown.get(name))}, now {server_text(now.get(name))}" for name in changed
        )
        message = f"The servers of the site have changed since this plan was proposed: {said}. {_AGAIN}"
        return {"code": SERVERS_CHANGED, "message": message, "details": {"proposed": shown, "current": now}}

    def _gpus_gone(self, work: PlannedWork) -> dict[str, Any] | None:
        """Another worker may be connected now, with fewer GPUs than each step of the plan gets. (Without any
        worker the plan is refused when it is created.)"""
        kind, workers = work.task.get("gpu_type"), self.workers() if self.workers else ()
        if not workers or any(has_gpu_count(worker, work.gpus, kind) for worker in workers):
            return None
        count = f"{work.gpus} {kind or ''} GPU{'' if work.gpus == 1 else 's'}".replace("  ", " ")
        return {
            "code": GPUS_GONE,
            "message": f"Each step of this plan gets {count}, but no connected worker has that now. {_AGAIN}",
            "details": {"gpu_count": work.gpus, "gpu_type": kind},
        }

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal, exactly as it was shown (``PlanDomain.create``)."""
        replaces = header.replaces and Replan(header.replaces["plan_id"], header.replaces["reason"])
        spec = self.compiler.compile(
            with_proposed_gpu(proposal.task, proposal.draft),
            proposal.digest,
            PlanHeader(header.plan_id, header.created_at, replaces or None, header.trace),
        )
        refuse_changed_checkpoint(proposal.draft, spec)
        spec["execution_constraints"] = proposal.draft["summary"]["execution_constraints"]
        budget, context = spec["budget"], self.context
        work = PlannedWork.of_plan(spec, context.workflows)
        limits = PlanLimits(
            gpu_seconds=budget["gpu_hours"] * SECONDS_PER_HOUR,
            wall_seconds=budget.get("wall_clock_s"),
            final_gpu_seconds=work.test_set_hours * SECONDS_PER_HOUR,
            gpus=work.gpu_limit,
        )
        servers = {
            "llm_endpoint": context.llm_endpoint,
            "vlm_endpoint": context.vlm_endpoint,
            "sdg_endpoint": context.sdg_endpoint,
        }
        resolved = {**self.compiler.resolved(spec["gears"]), **servers, "cv_defaults": context.defaults}
        return NewPlan(spec, limits, resolved, servers)

    # ---- a changed plan ----------------------------------------------------------------------------------
    def changed(self, draft: Mapping[str, Any], change: Any) -> dict[str, Any]:
        """The request of ``draft`` with the user's change in it (``PlanDomain.changed``)."""
        added = any(line.startswith(_DEFAULT_RUNTIME) for line in draft["defaults_applied"])
        return changed_task(draft["task"], change, added)

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve a changed plan (``PlanDomain.costs_more``)."""
        workflows = self.context.workflows
        return costs_more(PlannedWork.of_plan(spec, workflows), PlannedWork.of_draft(draft, workflows))


# ---- helpers, which the old CV service uses too ------------------------------------------------------------
def deft_change(context: CvContext, summary: Mapping[str, Any]) -> dict[str, Any] | None:
    """The vision model that a proposal was made with (``summary.deft_model``, ``summary.deft_base_url``) and
    the one of the site now, ``{"proposed", "current"}`` each ``{model, base_url}``, when they differ; else
    None."""
    current = context.vlm_endpoint or {}
    proposed = {"model": summary.get("deft_model"), "base_url": summary.get("deft_base_url")}
    now = {"model": current.get("model"), "base_url": current.get("base_url")}
    same = proposed["model"] == now["model"] and _url(proposed["base_url"]) == _url(now["base_url"])
    return None if same else {"proposed": proposed, "current": now}


def deft_change_text(change: Mapping[str, Mapping[str, Any]]) -> str:
    """Why a proposal cannot be approved as it is (``deft_change``)."""
    return (
        f"The DEFT VLM changed since this plan was proposed (proposed with {server_text(change['proposed'])};"
        f" /model deft is now {server_text(change['current'])}). Propose the plan again, so it uses the"
        " current DEFT VLM, and show the new proposal before approval."
    )


def with_proposed_gpu(task: Any, draft: Mapping[str, Any]) -> Any:
    """The request as it was written, with the GPU type that its ``draft`` gave it (the default: the one of
    the first connected worker). So the plan runs on the GPU that the user has approved, even when another
    worker is the first one now."""
    proposed = (draft.get("task") or {}).get("gpu_type")
    if isinstance(task, Mapping) and proposed is not None and task.get("gpu_type") is None:
        return {**task, "gpu_type": proposed}
    return task


def refuse_changed_checkpoint(draft: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    """Refuse a plan whose own checkpoint file (``summary.start_checkpoint``) is not the one any more that its
    proposal showed."""
    shown = (draft.get("summary") or {}).get("start_checkpoint")
    pinned = spec["gears"]["model"]["checkpoint"]
    if shown is not None and shown["sha256"] != pinned["sha256"]:
        now = {"uri": pinned["uri"], "sha256": pinned["sha256"]}
        raise ConflictError(
            CHECKPOINT_CHANGED,
            f"The checkpoint {pinned['uri']} changed since the plan was proposed (its sha256 was"
            f" {shown['sha256']}, it is {pinned['sha256']}); propose the plan again",
            {"proposed": dict(shown), "now": now},
        )


def _unmeasured(work: PlannedWork, model: GearModel) -> Iterator[dict[str, Any]]:
    """The limits of the user that no step of this plan can measure: how fast the model is, or how much memory
    it takes, shows only where it is deployed."""
    own = model.host.binding.spec.metrics
    for target in work.targets.values():
        if target["target"] is not None and target["metric"] not in own:
            yield {
                "code": "guard_not_measured",
                "message": f"No step of this plan measures {target['metric']}, so the plan cannot say whether"
                f" it is {wanted(target)}. This target counts as not met until somebody has measured it.",
                "details": {"metric": target["metric"]},
            }


def _url(address: Any) -> str:
    return str(address or "").rstrip("/")


__all__ = [
    "DEFT_PROFILE_CHANGED",
    "GPUS_GONE",
    "Requests",
    "SERVERS_CHANGED",
    "deft_change",
    "deft_change_text",
    "refuse_changed_checkpoint",
    "with_proposed_gpu",
]
