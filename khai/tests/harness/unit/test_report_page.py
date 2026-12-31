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


def test_each_round_has_its_kpi_its_key_numbers_and_its_cost_side_by_side_and_a_total():
    shown = page.render(_record())
    assert (
        "<tr><td>r1</td><td>data</td><td>all failed samples</td><td>0.500 → 0.600</td><td>+0.100 ± 0.010</td>"
        "<td class=n>600</td><td class=n>n/a</td><td class=n>600</td><td class=n>1 / 1 / 1</td>"
        "<td class=n>0.500</td><td class=n>0.750</td><td class=n>4</td><td class=n>12,300</td>"
        "<td class=n>40</td><td class=n>82,000</td><td><span class='badge good'>kept</span></td></tr>"
    ) in shown  # found, worked on and improved the shirt
    # a round recorded before its hours and tokens were: n/a
    assert (
        "<td class=n>0 / 1 / 0</td><td class=n>0.500</td><td class=n>n/a</td><td class=n>n/a</td>"
        "<td class=n>n/a</td><td class=n>n/a</td><td class=n>n/a</td>"
        "<td><span class='badge muted'>not kept</span></td></tr>"
    ) in shown
    assert (
        "<tr class=total><td>total</td><td></td><td></td><td>0.500 → 0.620</td><td>+0.120</td>"
        "<td class=n>1,200</td><td class=n>n/a</td><td class=n>1,200</td><td class=n>1 / 1 / 1</td>"
        "<td class=n>1.000</td><td class=n>n/a</td><td class=n>9</td><td class=n>35,977</td>"
        "<td class=n>40</td><td class=n>82,000</td><td>1 of 2 kept</td></tr>"
    ) in shown
    assert "<tr class=outside><td>start</td><td></td><td></td><td>0.500</td>" in shown
    assert "<tr class=outside><td colspan=11>before the rounds</td><td class=n>3</td>" in shown
    assert 'aria-label="retrieval_map on the tuning set after each round"' in shown
    assert 'class="target"' in shown and shown.count("<circle") == 3  # the start and two rounds


def test_the_page_has_every_section_of_report_md_that_it_does_not_draw_itself():
    markdown = "\n".join(
        [
            "# KHAI run plan-1: short of the target",
            "",
            "- **Why it stopped:** max rounds",
            "",
            "## Data and scores by round",
            "",
            "The samples each round added; a <start> row.",
            "",
            "| Round | Mined | mAP |",
            "|---|---|---|",
            "| r1 | 5,855 | 0.630 |",
            "",
            "## Outcome",
            "",
            "1. **mined** `pool`",
            "2. kept",
            "  on a second line",
            "",
            "## Cost",
            "",
            "drawn by the page itself",
        ]
    )
    shown = page.render(_record(), markdown)
    said = "<p>The samples each round added; a &lt;start&gt; row.</p>"  # escaped
    assert f"<h2>Data and scores by round</h2>{said}" in shown
    assert (
        "<table><tr><th>Round</th><th>Mined</th><th>mAP</th></tr><tr><td>r1</td><td>5,855</td><td>0.630</td></tr>"
        "</table>"
    ) in shown
    assert "<ol><li><b>mined</b> <code>pool</code></li><li>kept<br>on a second line</li></ol>" in shown
    assert "drawn by the page itself" not in shown and "Why it stopped:** max" not in shown
    where = [shown.index(f"<h2>{title}</h2>") for title in ("What held it back", "Outcome", "Cost")]
    assert where == sorted(where)  # in the order of report.md, between the page's own sections


def test_a_section_that_report_md_has_before_the_root_causes_comes_before_them_on_the_page_too():
    markdown = "\n".join(
        ["# title", "", "## I. Root cause to result", "", "a table", "", "## What held it back", "",
         "drawn by the page", "", "## Rounds", "", "rows"]
    )
    shown = page.render(_record(), markdown)
    titles = ("I. Root cause to result", "What held it back", "Rounds")
    where = [shown.index(f"<h2>{title}</h2>") for title in titles]
    assert where == sorted(where) and "drawn by the page" not in shown


def test_each_root_cause_has_the_step_model_tokens_spent_on_it():
    shown = page.render(_record())
    assert "<th>Gain over mining seeds</th><th>Step-model calls</th>" in shown
    assert "<th>Step-model tokens</th><th>Status</th>" in shown
    assert "<td class=n>40</td><td class=n>82,000</td><td><span class='badge" in shown
    assert "82,000 step-model tokens in 40 calls" in shown  # the first screen


def test_a_long_word_wraps_inside_its_tile():
    shown = page.render(_record())
    assert ".tile{overflow-wrap:anywhere}" in shown
    assert "td.n{text-align:right;white-space:nowrap}" in shown  # "1,233,798" stays on one line


def test_the_words_of_the_record_are_escaped():
    shown = page.render(_record(reason="<b>stop</b> & go"))
    assert "&lt;b&gt;stop&lt;/b&gt; &amp; go" in shown and "<b>stop</b>" not in shown


def test_a_running_plan_has_a_page_without_a_model():
    shown = page.render(_record(run_record.RUNNING, status="running"))
    assert "not chosen yet: the plan is running" in shown and "<h3>Cost so far</h3>" in shown
    assert "<h2>Rounds summary</h2>" in shown


def test_the_root_cause_report_is_painted_as_a_heat_map():
    markdown = "\n".join(
        [
            "## II. Root cause analysis",
            "",
            "| ID | Failure group | R1 (baseline) | R2 | Change vs baseline "
            "| Next round | Why (VLM) |",
            "|---|---|---:|---:|---:|---|---|",
            "| RC-01 | shoe color=black | 40.0% | 10.0% | -75% | mine | a \\| b |",
            "| RC-02 | Suspected label error | 20.0% | – | – | review labels | person |",
        ]
    )
    shown = page.render(_record(), markdown)
    # the highest rate is the darkest, with white ink; a lower one lighter
    assert "<td class=heat style='background:rgba(198,40,40,0.90);color:#fff'>40.0%</td>" in shown
    assert "<td class=heat style='background:rgba(198,40,40,0.32)'>10.0%</td>" in shown
    blue = "<td class=heat style='background:rgba(26,95,180,0.51);color:#fff'>20.0%</td>"
    assert blue in shown  # a row that is no model error
    assert "<td class=change>-75%</td><td class='next warn'>mine</td><td>a | b</td>" in shown
    assert "<td class='next info'>review labels</td>" in shown and "<td>–</td>" in shown
    other = "## Data\n\n| Dataset | Share |\n|---|---|\n| a | 40.0% |"
    assert "<td class=heat" not in page.render(_record(), other)
