# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Why a proposal cannot be approved any more, although nobody has changed it: the site is not the same now.

A day can lie between a proposal and its approval. In that time somebody may give the site another server, or
a worker may leave. Then the user would approve something else than what they have seen.
"""

from collections.abc import Collection, Mapping
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration, has_gpu_count
from khai.harness.cv.context import CvContext
from khai.harness.cv.plan.changes import server_text

SERVERS_CHANGED, GPUS_GONE = "servers_changed", "gpu_count_unavailable"
IMAGES_CHANGED = "images_changed"
DEFT_PROFILE_CHANGED = "deft_profile_changed"
AGAIN = "Propose the plan again, and show the new proposal before the approval."

Servers = Mapping[str, Mapping[str, Any]]


def changed_servers(shown: Servers, now: Servers) -> dict[str, Any] | None:
    """The refusal when the servers that the plan calls are ``now`` other ones than the proposal has
    ``shown``, each by its name: ``{model, base_url}``."""
    changed = [name for name in sorted({*shown, *now}) if shown.get(name) != now.get(name)]
    if not changed:
        return None
    said = "; ".join(
        f"{name} was {server_text(shown.get(name))}, now {server_text(now.get(name))}" for name in changed
    )
    message = f"The servers of the site have changed since this plan was proposed: {said}. {AGAIN}"
    return {
        "code": SERVERS_CHANGED,
        "message": message,
        "details": {"proposed": dict(shown), "current": dict(now)},
    }


def changed_images(shown: Mapping[str, str], now: Mapping[str, str]) -> dict[str, Any] | None:
    """The refusal when the plan would run in ``now`` other images than the proposal has ``shown``, each
    address by its name."""
    changed = [name for name in sorted({*shown, *now}) if shown.get(name) != now.get(name)]
    if not changed:
        return None
    said = "; ".join(f"{name} was {shown.get(name, 'none')}, now {now.get(name, 'none')}" for name in changed)
    return {
        "code": IMAGES_CHANGED,
        "message": f"The images of this plan have changed since it was proposed: {said}. {AGAIN}",
        "details": {"proposed": dict(shown), "current": dict(now)},
    }


def lost_gpus(workers: Collection[WorkerRegistration], count: int, kind: str | None) -> dict[str, Any] | None:
    """The refusal when none of the ``workers`` that are connected now has the ``count`` GPUs of the type
    ``kind`` that each step of the plan gets. Without any worker there is nothing to say yet: the plan is
    refused when it is created."""
    if not workers or any(has_gpu_count(worker, count, kind) for worker in workers):
        return None
    gpus = f"{count} {kind or ''} GPU{'' if count == 1 else 's'}".replace("  ", " ")
    return {
        "code": GPUS_GONE,
        "message": f"Each step of this plan gets {gpus}, but no connected worker has that now. {AGAIN}",
        "details": {"gpu_count": count, "gpu_type": kind},
    }


def changed_deft_model(context: CvContext, summary: Mapping[str, Any]) -> dict[str, Any] | None:
    """The refusal when the site has another model for the plan supervisor and the agents now than the
    ``summary`` of the proposal says."""
    change = deft_change(context, summary)
    if change is None:
        return None
    return {"code": DEFT_PROFILE_CHANGED, "message": deft_change_text(change), "details": change}


# ---- helpers -----------------------------------------------------------------------------------------------
def deft_change(context: CvContext, summary: Mapping[str, Any]) -> dict[str, Any] | None:
    """The vision model that a proposal was made with (``summary.deft_model``, ``summary.deft_base_url``) and
    the one of the site now, ``{"proposed", "current"}`` each ``{model, base_url}``, when they differ; else
    None."""
    current = context.vlm_endpoint or {}
    proposed = {"model": summary.get("deft_model"), "base_url": summary.get("deft_base_url")}
    now = {"model": current.get("model"), "base_url": current.get("base_url")}
    same = proposed["model"] == now["model"] and bare_url(proposed["base_url"]) == bare_url(now["base_url"])
    return None if same else {"proposed": proposed, "current": now}


def deft_change_text(change: Mapping[str, Mapping[str, Any]]) -> str:
    """Why a proposal cannot be approved as it is (``deft_change``)."""
    return (
        f"The DEFT VLM changed since this plan was proposed (proposed with {server_text(change['proposed'])};"
        f" /model deft is now {server_text(change['current'])}). Propose the plan again, so it uses the"
        " current DEFT VLM, and show the new proposal before approval."
    )


def bare_url(address: Any) -> str:
    """An address without a slash at its end, so that two of them can be compared."""
    return str(address or "").rstrip("/")


__all__ = [
    "AGAIN",
    "DEFT_PROFILE_CHANGED",
    "GPUS_GONE",
    "IMAGES_CHANGED",
    "SERVERS_CHANGED",
    "bare_url",
    "changed_deft_model",
    "changed_images",
    "changed_servers",
    "deft_change",
    "deft_change_text",
    "lost_gpus",
]
