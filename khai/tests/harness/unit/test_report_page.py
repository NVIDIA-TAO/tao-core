# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``report.html``: the run record laid out as one page, with the KPI and the cost of each round."""

from test_run_record import SHIRT, _group, _plan, _round, build

from khai.harness.cv.report import page
from khai.harness.cv.report import record as run_record


def _record(state=run_record.FINAL, **changes):
    first = _round(1, [_group(*SHIRT, 12, 0.1, 0.4)], 0.5, 0.6)
    first["cost"] |= {
        "wall_hours": 0.75,
        "planning_model": {"calls": 4, "input_tokens": 12000, "output_tokens": 300},
        "step_model": {
            "calls": 40,
            "input_tokens": 80000,
            "output_tokens": 2000,
            "by_group": {SHIRT[1]: {"calls": 40, "input_tokens": 80000, "output_tokens": 2000}},
        },
    }
    second = _round(2, [_group(*SHIRT, 10, 0.4, 0.45)], 0.6, 0.58, kept=False)
    plan = _plan([first, second], card=state == run_record.FINAL)
    plan["planning_model_outside_rounds"] = {
        "before": {"calls": 3, "input_tokens": 20000, "output_tokens": 400},
        "after": {"calls": 1, "input_tokens": 1000, "output_tokens": 100},
    }
    return build(plan | changes, state)


def test_the_first_screen_says_the_kpi_why_it_stopped_the_model_and_the_cost():
    record = _record()
    shown = page.render(record)
    texts = run_record.first_screen(record)
    assert shown.startswith("<!doctype html>") and "<script" not in shown
    assert f"<h1>{texts['title']}</h1>" in shown
    assert "<div class=big>0.500 → 0.620" in shown and "target ≥ 0.900, short by 0.280" in shown
    assert "<div class=big>1.200 GPU-h</div><div>of 2 · 1.500 hours since it started</div>" in shown
    assert "35,977 planning-model tokens in 9 calls" in shown
    assert "<h3>Cost</h3>" in shown  # the plan has ended: no "so far"
    assert "siglip2-pas.model" in shown  # the model to use


def test_each_round_has_its_kpi_and_its_cost_side_by_side():
    shown = page.render(_record())
    assert (
        "<tr><td>r1</td><td>data</td><td>0.500 → 0.600</td><td>+0.100 ± 0.010</td><td class=n>0.500</td>"
        "<td class=n>0.750</td><td class=n>4</td><td class=n>12,000 / 300</td><td class=n>40</td>"
        "<td class=n>80,000 / 2,000</td><td><span class='badge good'>kept</span></td></tr>"
    ) in shown
    # a round recorded before its hours and tokens were: n/a
    assert (
        "<td class=n>0.500</td><td class=n>n/a</td><td class=n>n/a</td><td class=n>n/a</td>"
        "<td class=n>n/a</td><td class=n>n/a</td>"
        "<td><span class='badge muted'>not kept</span></td></tr>"
    ) in shown
    assert "<tr class=outside><td colspan=6>before the rounds</td><td class=n>3</td>" in shown
    assert 'aria-label="retrieval_map on the tuning set after each round"' in shown
    assert 'class="target"' in shown and shown.count("<circle") == 3  # the start and two rounds


def test_each_root_cause_has_the_step_model_tokens_spent_on_it():
    shown = page.render(_record())
    assert "<th>Step-model calls</th><th>Step-model tokens, in / out</th><th>Status</th>" in shown
    assert "<td class=n>40</td><td class=n>80,000 / 2,000</td><td><span class='badge" in shown
    assert "82,000 step-model tokens in 40 calls" in shown  # the first screen


def test_a_long_word_wraps_inside_its_tile():
    shown = page.render(_record())
    assert ".tile{overflow-wrap:anywhere}" in shown
    assert "td.n{text-align:right;white-space:nowrap}" in shown  # "169,972 / 114,590" stays on one line


def test_the_words_of_the_record_are_escaped():
    shown = page.render(_record(reason="<b>stop</b> & go"))
    assert "&lt;b&gt;stop&lt;/b&gt; &amp; go" in shown and "<b>stop</b>" not in shown


def test_a_running_plan_has_a_page_without_a_model():
    shown = page.render(_record(run_record.RUNNING, status="running"))
    assert "not chosen yet: the plan is running" in shown and "<h3>Cost so far</h3>" in shown
    assert "<h2>KPI and cost by round</h2>" in shown
