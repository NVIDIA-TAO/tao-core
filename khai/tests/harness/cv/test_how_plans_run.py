# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the plans of a gateway run, as segments or as workflows: where a site says it, and that a gateway is
not switched while plans of the other way have not ended (``refuse_unfinished``)."""

import json
from dataclasses import replace
from itertools import count

import pytest
from cv_gateway_support import site_config
from cv_plan_support import SITE_CONFIG

from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.loop.records import LoopStatus, Plan
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.loop.switch import refuse_unfinished
from khai.harness.cv.plan.gateway import DATABASE, plan_paths
from khai.harness.cv.site import SEGMENTS, WORKFLOWS, CvConfig

QUICK = {"workflow": {"intent": {"evaluate": True}}}  # it only scores the start model


# ---- where a site says it ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "in_config, in_site, chosen",
    [
        (None, None, SEGMENTS),
        (WORKFLOWS, None, WORKFLOWS),
        (None, WORKFLOWS, WORKFLOWS),
        (WORKFLOWS, SEGMENTS, SEGMENTS),
    ],
)
def test_the_site_file_goes_over_the_configuration(tmp_path, in_config, in_site, chosen):
    config = json.loads(SITE_CONFIG.read_text())
    assert "plans" not in config  # KHAI's own configuration leaves it to the site
    if in_config:
        config["plans"] = in_config
    (tmp_path / "khai-cv.json").write_text(json.dumps(config))
    (tmp_path / "site.json").write_text(json.dumps({"plans": in_site} if in_site else {}))
    assert CvConfig.load(tmp_path / "khai-cv.json", tmp_path).plans == chosen


def test_a_value_that_nobody_knows_is_refused(tmp_path):
    (tmp_path / "site.json").write_text('{"plans": "workflow"}')
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(SITE_CONFIG, tmp_path)
    assert refused.value.code == "invalid_config"
    assert refused.value.message == f"plans in {tmp_path / 'site.json'} is invalid"
    assert "'workflow' is not one of ['segments', 'workflows']" in str(refused.value.detail)


def test_the_folders_of_plans_that_run_as_workflows(tmp_path):
    folders = {
        name: path.replace(str(tmp_path), "") for name, path in plan_paths(site_config(tmp_path)).items()
    }
    assert folders == {
        "cv_database": "/state/plans.sqlite",
        "plans": "/state/work",
        "site": "/site.json",
        "jobs": "/gears/steps",
        "objects": "/gears/objects",
        "datasets": "/data",
        "models": "/models",
    }


# ---- plans that have not ended -----------------------------------------------------------------------------
def refused(config):
    """The plans that keep a gateway from starting with ``config``."""
    with pytest.raises(ConflictError) as error:
        refuse_unfinished(config)
    assert error.value.code == "unfinished_plans"
    other = SEGMENTS if config.plans == WORKFLOWS else WORKFLOWS
    assert f'Write "plans": "{other}" in {config.site}' in error.value.message
    return list(error.value.detail["plans"])


def test_plans_that_run_as_segments_end_before_a_gateway_runs_workflows(tmp_path):
    """A plan that has failed counts while KHAI would resume it by itself."""
    config = replace(site_config(tmp_path), plans=WORKFLOWS)
    config.db.parent.mkdir()
    store, times = LoopStore(config.db), count(1)

    def add(plan_id, status, **more):
        spec, time = {"budget": {"gpu_hours": 1}}, float(next(times))
        with store.transaction():
            store.add_plan(Plan(plan_id, spec=spec, status=status, reason="", created_at=time, **more))

    add("plan-met", LoopStatus.CANDIDATE_FOUND)
    add("plan-failed", LoopStatus.FAILED)
    refuse_unfinished(config)

    add("plan-queued", LoopStatus.QUEUED)
    add("plan-resumes", LoopStatus.FAILED, auto_resume_at=100.0)
    add("plan-decides", LoopStatus.AWAITING_DECISION)
    assert refused(config) == ["plan-queued", "plan-resumes", "plan-decides"]
    refuse_unfinished(replace(config, plans=SEGMENTS))
    store.close()


def test_plans_that_run_as_workflows_end_before_a_gateway_runs_segments(cv_gateway):
    gateway = cv_gateway()
    config = CvConfig.load(SITE_CONFIG, gateway.site.folder)
    ended, waiting, queued = gateway.start(**QUICK), gateway.start(**QUICK), gateway.approve(**QUICK)
    assert gateway.finish(ended)["status"] == "completed"

    assert refused(replace(config, plans=SEGMENTS)) == [waiting, queued]
    refuse_unfinished(replace(config, plans=WORKFLOWS))


def test_a_new_site_has_no_plans_of_the_other_way(tmp_path):
    """And looking for them makes no database."""
    config = site_config(tmp_path)
    before = set(tmp_path.rglob("*"))
    for way in (SEGMENTS, WORKFLOWS):
        refuse_unfinished(replace(config, plans=way))
    assert set(tmp_path.rglob("*")) == before
    assert not config.db.with_name(DATABASE).exists()
