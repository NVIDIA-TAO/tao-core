# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decisions: the runner's own rules. They read results (numbers and metadata), choose what runs next,
and never touch pixels, tensors or weights (that work is khai.cv's). Grouped like khai.cv, by gear and
module:

* ``common/``       gear-independent: the KPI & Config checker (``checker``: KPI resolution, the KPI stop
                    and the next branch after every evaluation), keep-best checkpoint (``checkpoints``),
                    root-cause report (``rootcause``)
* ``data_gear/``    ``failure_modes``: failure modes and root causes from the gap report (skeleton);
                    ``routing``: failure kind → path (mine, augment, generate) and the fix a plan allows;
                    ``iteration``: each iteration's mining params and epochs
* ``model_gear/``   ``ladder``: the fit ladder FP16 → INT8 → mixed precision → QKD → student
                    (``next_fit_action``); ``nas/``: the NAS controller (search space, strategies,
                    Pareto, SearchReport)

Every decision point (``vocab.DecisionPoint``) has a coded default (``DEFAULTS``): the rule always
recommends, so a run without an agent answers itself; Astra's answers are checked against the same rules.
Step builders (``runner/steps``) name these components in a graph; ``runner/compose`` registers them.
"""

from khai.core.cv.vocab import DecisionPoint
from khai.harness.cv.runner.decisions.common.checker import next_branch
from khai.harness.cv.runner.decisions.data_gear.failure_modes import failure_modes
from khai.harness.cv.runner.decisions.data_gear.iteration import ITERATION_SETTINGS, keep_previous
from khai.harness.cv.runner.decisions.data_gear.routing import default_routes
from khai.harness.cv.runner.decisions.model_gear.ladder import first_rung, recommend
from khai.harness.cv.runner.decisions.model_gear.nas.pareto import choose, shortfall
from khai.harness.cv.runner.decisions.model_gear.nas.space import catalog_candidates
from khai.harness.cv.runner.decisions.model_gear.nas.strategies import propose

# decision point -> the rule that gives its coded answer
DEFAULTS = {
    DecisionPoint.FAILURE_MODES: failure_modes,
    DecisionPoint.ROUTING: default_routes,
    ITERATION_SETTINGS: keep_previous,  # the harness's own point (not a khai.core DecisionPoint)
    DecisionPoint.NEXT_BRANCH: next_branch,
    DecisionPoint.NEXT_FIT_ACTION: recommend,
    DecisionPoint.STUDENT_PRECISION: first_rung,
    DecisionPoint.SEARCH_SPACE: catalog_candidates,
    DecisionPoint.STUDENTS: propose,
    DecisionPoint.PARETO_PICK: choose,
    DecisionPoint.STUDENT_SHORTFALL: shortfall,
}

__all__ = ["DEFAULTS"]
