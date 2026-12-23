# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's decision as a runner component: ``RemoteDecision`` answers a declared decision by
sending one ``decide`` Job to the image that registers its component (``Offers.image_for`` routes
a ``decide`` Job by its component, ``Offers.decision``), so no rule of a gear runs in this process.

    RemoteDecision.invoke_with_context(request, context)
      1. the decide request: the component and the ``gear.yaml`` decision point that names it, the
         step's request as the decision's ``input``, the submitted ``answer`` (none on the first
         attempt) and ``ask`` (the graph step's flag: false under the policy answerer, so the gear
         answers from its own default)
      2. one Job (``operations.decide_payload``): no model; the run's ``RunContext`` document
         (``context`` of the InvocationContext) travels in its inputs when the run has one, and
         the request names its sha256 in ``context``. It is a step's Job like any other: keyed by
         its payload and the step's
         attempt, re-attached after a crash, cancelled with the run, receipted when it answers
      3. ``{"decision", "reason"}``: the decision is the step's result
         ``{"pending": {...}}``: the step parks (``DecisionRequired``) on the question, answer
         schema and recommendation the gear returned (``steps.parking``);
         once it is answered the engine runs the step again and the same request goes out with
         ``answer`` filled

``register_remote_decisions`` registers one ``RemoteDecision`` per decision component the installed
documents describe (``Declarations.decision_components``), with the component's described input
and output schemas as its contract. A component the registry already holds (the engine's own
checker and keep-best, or a declared component of the same name) is left as it is.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.payloads import SERVICE_TYPE
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentKind
from khai.core.cv.workflows.declarations import DeclaredDecision
from khai.harness.cv.errors import DecisionAsk, DecisionRequired
from khai.harness.cv.runner.operations import Job, decide_payload, decide_result


@dataclass(frozen=True)
class DecisionTarget:
    """Which decision a ``RemoteDecision`` asks: the registered ``component`` and the ``gear.yaml``
    decision ``point`` that names it (``None`` when several points name the component).
    """

    component: str
    point: str | None


def decision_required(pending: Mapping[str, Any]) -> DecisionRequired:
    """The parking request of a ``pending`` decide result (``schema.decisions.PendingDecision``):
    its question, answer schema, recommendation and evidence.
    """
    ask = DecisionAsk(
        pending["point"],
        pending["answer_schema"],
        pending["recommendation"],
        pending.get("context") or {},
    )
    return DecisionRequired(pending["question"], ask)


class RemoteDecision:
    """A runner component answered by a ``decide`` Job in the image of the gear that registers
    ``target.component``. ``descriptor`` and the registered schemas are the component's described
    contract.
    """

    def __init__(self, descriptor: Any, target: DecisionTarget) -> None:
        self.descriptor, self.target = descriptor, target

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> Any:
        """Send the decision as one Job and return its ``decision``; ``DecisionRequired`` when
        the gear asks first (``pending``). ``ValueError`` when the runner has no Jobs, or when
        the gear asks although the step may not (``context.ask`` false).
        """
        if context.operations is None:
            raise ValueError(
                f"{self.descriptor.id} is answered by a decide Job: compose the runner with its Jobs"
            )
        decide = {
            "component": self.target.component,
            "point": self.target.point,
            "input": dict(request),
            "answer": context.decision,
            "ask": context.ask,
        }
        inputs = ()
        run_context = getattr(context, "run_context", None)
        if run_context is not None:
            decide["context"] = {"sha256": run_context["sha256"]}
            inputs = (run_context,)
        outcome = context.operations.run(
            Job(decide_payload(decide), inputs, payload_type=SERVICE_TYPE)
        )
        result = decide_result(outcome, context.artifacts)
        if "pending" not in result:
            return result["decision"]
        if not context.ask:
            raise ValueError(
                f"Decision {self.target.component} returned a pending question although the "
                "request does not ask (ask: false)"
            )
        raise decision_required(result["pending"])


def register_remote_decisions(registry: Any, declared: Mapping[str, DeclaredDecision]) -> None:
    """Register a ``RemoteDecision`` for every described decision component of ``declared``
    (component name -> ``DeclaredDecision``), under the component's described schemas; a
    component ``registry`` already holds is left as it is.
    """
    held = {entry["id"] for entry in registry.list() if entry["version"] == COMPONENT_VERSION}
    for component, decision in declared.items():
        if component in held:
            continue
        descriptor = ComponentDescriptor(
            id=component,
            version=COMPONENT_VERSION,
            kind=ComponentKind.DECISION,
            description="A gear's decision, answered by a decide Job in the gear's image.",
        )
        schemas = ComponentSchemas(decision.described.input_schema, decision.described.output_schema)
        registry.register(RemoteDecision(descriptor, DecisionTarget(component, decision.point)), schemas)


__all__ = ["DecisionTarget", "RemoteDecision", "decision_required", "register_remote_decisions"]
