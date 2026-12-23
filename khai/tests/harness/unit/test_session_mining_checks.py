# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a user sees when a mining plan cannot be laid out: the checks staging no longer makes
(embeddings in the policy's space, a model operation the site's mining method needs) are made
while the graph is built — by the mining step's layout, its ``prepare`` Job and the engine's own
check of the model operations a graph names — and each failure ends the stage with an error that
names the step and the cause.

The plan runs on the production stages over the scripted site (``harness_session_support``). The
layouts are the data gear's recorded answers; a Job that fails is scripted with the error
document its image reports (``OperationFailed``, as ``OperationClient`` raises it for a failed
Job).
"""

from collections.abc import Mapping
from typing import Any

from harness_session_support import ANSWERS, METRIC, SPACE, ScriptedSite, SessionHarness, data, stage_request
from recorded_decides import answer as recorded_answer

from khai.core.errors import ErrorCategory, ErrorInfo
from khai.harness.cv.runner.operations import OperationFailed

DATA_GEAR = "data_gear"  # the fixture documents' gear of the mining workflow
POLICY = {"embedding_space": SPACE, "top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
DEPLOYMENT = {"device": "local", "runtime": "ort"}
ROLES = ("proxy", "mining_pool", "benchmark", "calibration")
MINE_LAYOUT = "data.mine.layout"
STAGING = ["probe", "snapshot"] * 3 + ["check_disjoint"]
# What the data image's ``check_embeddings`` reports for a role without vectors in the space
# (``khai_data_services.ops.services.check_embeddings``; a ``ValueError`` of an operation is
# ``op_failed``).
NO_VECTORS = ErrorInfo(
    code="op_failed",
    message=f"mining_pool samples require embeddings in the pinned space {SPACE}",
    category=ErrorCategory.INTERNAL,
)
# What the data image's ``decide`` reports for a neighbour-selector policy that names no
# embedding space (``data.route.layout`` prepares the iteration settings before mining).
UNPINNED = ErrorInfo(
    code="invalid_arguments",
    message="Embedding mining requires one shared artifact space; give the workflow's "
            "embedding_space explicitly (shared spaces: [])",
    category=ErrorCategory.VALIDATION,
)


class HybridSite(ScriptedSite):
    """A site that mines with ``hybrid_mining`` and binds a model that offers no ``score``."""

    model = "dinov3"
    overrides = {"methods": {"mining": {"default": "hybrid_mining"}}}


class HybridHarness(SessionHarness):
    """The plan's stages on ``HybridSite``."""

    site_type = HybridSite


def _mining_task(**extra) -> dict[str, Any]:
    """A mining plan whose decisions the policy answers."""
    return stage_request(
        "deft_mining",
        data=data(*ROLES),
        **extra,
        kpi={"objectives": [{"metric": METRIC, "target": 0.9}]},
        deployment=DEPLOYMENT,
        decisions={"answerer": "policy"},
        deft_mining={"embedding_space": SPACE},
    )


def _failed_stage(harness: SessionHarness, task: Mapping[str, Any]) -> dict[str, Any]:
    """The one step of the plan's first stage, which failed."""
    plan_id = harness.start(task)
    harness.run_stage(plan_id)
    [stage] = harness.stage(plan_id)["stages"]
    assert (stage["stage"], stage["workflow"], stage["status"]) == (DATA_GEAR, "deft_mining", "failed")
    [step] = stage["steps"]
    return step


def test_data_without_embeddings_in_the_policys_space_fails_the_mine_steps_prepare_job(tmp_path, monkeypatch):
    """The neighbour selector's layout asks for a ``check_embeddings`` Job of the query and pool
    snapshots; the Job's failure is the stage's error, naming the mine step, the Job and the
    role and space that lack the vectors. No model Job ran. The request pins ``knn_embedding``:
    the bound model's own ``methods`` resolve ``deterministic_v2``'s layout, which embeds rather
    than checks."""

    def no_vectors(client, options):
        assert options["space"] == SPACE and len(options["datasets"]) == 2
        raise OperationFailed(NO_VECTORS)

    monkeypatch.setitem(ANSWERS, "check_embeddings", no_vectors)
    harness = SessionHarness(tmp_path)

    step = _failed_stage(harness, _mining_task(methods={"mining": {"name": "knn_embedding"}}))

    assert (step["step"], step["error_code"]) == ("session", "op_failed")
    assert step["error"] == (
        f"Step mine (i1_select): prepare Job check_embeddings of layout {MINE_LAYOUT} failed: "
        f"{NO_VECTORS.message}"
    )
    # staging, the graph's own role check, then the route and mine layouts and the refused check,
    # then the run's recovery pass re-lays it out once (the failed build leaves it needing recovery)
    assert harness.site.ran == [
        *STAGING,
        *("check_disjoint", "decide", "decide", "check_embeddings") * 2,
    ]


def test_embedding_mining_without_a_common_or_explicit_space_fails_the_layout(tmp_path, monkeypatch):
    """The gear refuses unpinned embedding mining while preparing the iteration settings;
    the host preserves the image's validation error and starts no model Job."""

    def no_spaces(client, options):
        return {role: {"format": client.data_format, "embedding_spaces": []} for role in options["datasets"]}

    def decide(client, options):
        if options["component"] == "data.route.layout":
            assert "embedding_space" not in options["input"]["state"]["settings"]
            raise OperationFailed(UNPINNED)
        return recorded_answer(options, client.cache)

    monkeypatch.setitem(ANSWERS, "check_disjoint", no_spaces)
    monkeypatch.setitem(ANSWERS, "decide", decide)
    task = _mining_task()
    del task["deft_mining"]["embedding_space"]

    step = _failed_stage(SessionHarness(tmp_path), task)

    assert (step["step"], step["error_code"]) == ("session", "invalid_arguments")
    assert step["error"] == (
        "Step route (i1_route): the decide Job of layout data.route.layout failed: "
        f"{UNPINNED.message}"
    )


def test_a_hybrid_site_whose_model_offers_no_score_fails_naming_the_score_job(tmp_path):
    """``hybrid_mining`` lays the mine step out as seeds, the bound model's ``score``, the
    selection and the accumulate Job. A model that offers no ``score`` fails the build with
    ``unsupported_operation`` naming the score Job, the operation and the model: nothing here
    knows the method, only that the graph names an operation the model lacks."""
    harness = HybridHarness(tmp_path)

    step = _failed_stage(harness, _mining_task())

    assert (step["step"], step["error_code"]) == ("session", "unsupported_operation")
    assert step["error"] == (
        "Step i1_select_score runs the bound model's score operation, which model dinov3 does "
        "not offer (it offers: embed, evaluate, infer, predict, train)"
    )
    # the route, mine and train layouts were decided; no embeddings check (the method needs none);
    # the run's recovery pass re-lays them out once (the failed build leaves it needing recovery)
    assert harness.site.ran == [*STAGING, *("check_disjoint", "decide", "decide", "decide") * 2]
