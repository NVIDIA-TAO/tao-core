# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent steps in the engine: what the agent is given, its limits, wrong answers, a stop and a restart, and
what stays of its work."""

import json
import queue
import threading
import time
from dataclasses import replace

import pytest
from agent_support import Agents
from script_support import call
from workflow_support import FAST, RunningClock, Site, lock, loop, until

from khai.core.errors import ProviderError
from khai.core.workflow.files import parse_lock
from khai.core.workflow.names import RunState, StepState
from khai.harness.workflow.objects import bare
from khai.harness.workflow.steps import StepCall
from khai.harness.workflow.store import RunLimits, StepKey
from khai.harness.workflow.tries import TryThread
from khai.integrations.sandbox import LocalSandbox, LocalSandboxSettings, confine

WAITS = "import time; open('begun', 'w').close(); time.sleep(100)"


def answers(value=3, **more):
    """An agent that gives this answer at once."""

    def script():
        yield from call("submit_result", out=value, **more)

    return script


def waits():
    """An agent whose script does not come to an end."""
    yield from call("exec_python", script=WAITS, timeout_seconds=600)


@pytest.fixture
def made(tmp_path):
    """Makes a site with agents that follow these scripts."""

    def make(*scripts, at_once=4, **options):
        agents = Agents(tmp_path, *scripts, at_once=at_once)
        return Site(tmp_path, agents=agents, **options), agents

    return make


def saved(site, name, step="review", run_id="run-1"):
    """A file in the folder of the last try of a step."""
    [record] = [one for one in site.store.tries(run_id) if one.key.step == step][-1:]
    return (record.key.folder(site.folder / "runs" / run_id) / name).read_text()


def in_script(agents, number=1):
    """Wait until a script of the agent of this try runs."""
    until(
        lambda: (
            len(agents.sandbox.made) >= number and (agents.sandbox.made[number - 1].folder / "begun").exists()
        ),
        "a script runs",
    )
    return agents.sandbox.made[number - 1]


def one_try(site, agents):
    """The first try of the step, for the runner itself."""
    [review] = parse_lock(lock(agents.step())).steps
    key = StepKey("run-1", "review", 0, 1)
    return StepCall(key, "plan-1", review, {}, {}, {}, {}, site.folder / "try", 60.0)


def nothing_is_left(agents):
    """Every sandbox is deleted, with the script that ran in it, and no try has files."""
    assert all(one.closed and not one.running for one in agents.sandbox.made)
    assert not any(agents.jobs.glob("*"))


# ---- the work ----------------------------------------------------------------------------------------------
def test_an_agent_looks_at_its_inputs_and_gives_the_outputs(made, tmp_path):
    def works():
        gaps = yield from call("read_input", name="gaps")
        assert gaps == {"value": {"groups": ["blur", "crowd"]}}
        count = "import json; print(len(json.load(open(PATH))['groups']))"
        path = agents.model.task()["inputs"]["gaps"]["file"]
        counted = yield from call("exec_python", script=count.replace("PATH", repr(path)))
        yield from call("submit_result", out=int(counted["stdout"]))

    site, agents = made(works)
    pool = agents.data / "pool"
    pool.mkdir()
    review = agents.step(
        inputs={"gaps": {"groups": ["blur", "crowd"]}, "pool": str(pool), "target": 0.85, "before": None},
        settings={"most": 50},
        folders=["pool"],
    )
    assert site.run(lock(review)).state is RunState.ENDED
    assert site.outputs("review") == {"out": 2}

    task, own = agents.model.task(), agents.jobs / "run-1.review.r0.t1"
    gaps = '{"groups":["blur","crowd"]}'
    assert task == {
        "plan_id": "plan-1",
        "step": "review",
        "uses": "test-review",
        "round": 0,
        "inputs": {
            "gaps": {"file": f"{own}/inputs-gaps.json", "bytes": len(gaps), "value": json.loads(gaps)},
            "pool": {"folder": str(pool)},
            "target": {"value": 0.85},
            "before": None,
        },
        "settings": {"most": 50},
        "outputs": {"out": {"type": "integer", "min": 1, "max": 100}},
        "limits": {"model_turns": 12, "tool_calls": 32, "seconds": 600},
    }
    [sandbox] = agents.sandbox.made
    assert sandbox.read_only == (str(own), str(pool))  # and nothing else of the gateway
    nothing_is_left(agents)


def test_the_instructions_are_those_of_the_skill(made):
    site, agents = made(answers())
    site.run(lock(agents.step()))
    request = agents.model.asked[0].requests[0]
    text = request.messages[0].content
    assert text.startswith("# Agent: step agent") and "description:" not in text
    assert text.endswith("# Skill: test-review\n\nCount the groups. Choose one row for each.")
    assert [tool.name for tool in request.tools] == [
        "read_input",
        "exec_python",
        "exec_bash",
        "submit_result",
    ]


def test_the_log_shows_what_the_agent_did_without_its_secrets(made):
    def works():
        yield from call("exec_bash", script="echo token=abcdefgh12345; echo oops >&2; exit 3")
        yield "submit_result", {"out": 0}
        yield from call("submit_result", out=3)

    site, agents = made(works)
    site.run(lock(agents.step()))
    log = saved(site, "log.txt")
    assert "agent:\n> exec_bash\necho token=[redacted]" in log
    assert "script: exit code 3\ntoken=[redacted]\nstderr:\noops" in log
    assert '> submit_result {"out": 0}' in log and "refused: " in log
    assert log.count("[0 s] ") + log.count("[1 s] ") == 6


def test_the_other_files_of_the_skill_are_there_for_its_scripts(made):
    def works():
        found = agents.model.task()["skill_files"]
        assert list(found) == ["scripts/count.py"]
        counted = yield from call("exec_bash", script=f"python3 {found['scripts/count.py']}")
        yield from call("submit_result", out=int(counted["stdout"]))

    site, agents = made(works)
    (agents.skill / "scripts").mkdir()
    (agents.skill / "scripts" / "count.py").write_text("print(7)")
    site.run(lock(agents.step()))
    assert site.outputs("review") == {"out": 7}


def test_an_agent_without_scripts_has_no_sandbox(made):
    site, agents = made(answers())
    agents.sandbox = None
    site.run(lock(agents.step(tools=["submit_result"])))
    assert site.outputs("review") == {"out": 3}


def test_what_is_closed_to_agents_is_closed_to_an_agent_step(made):
    def looks():
        refused = yield "read_input", {"name": "pool"}
        assert "is not among the files of this step" in refused.failure.message
        yield from call("submit_result", out=1)

    site, agents = made(looks)
    agents.closed = [str(agents.data)]
    site.run(lock(agents.step(inputs={"pool": str(agents.data)}, folders=["pool"])))
    assert site.outputs("review") == {"out": 1}


@pytest.mark.skipif(not confine.supported(), reason="no Landlock: a gateway runs no scripts")
def test_in_a_real_sandbox_a_script_reads_what_its_step_was_given_and_nothing_else(made, tmp_path):
    """The sandbox is the one of a gateway that itself runs in OpenShell."""
    look = """
grep -o groups {given}; cat {pool}/rows.csv; echo mine > rows.csv
for path in {other}/rows.csv {pool}/closed/rows.csv {skill}; do cat $path && echo "read $path"; done
for path in {given} {pool}/new.csv; do echo > $path && echo "changed $path"; done
"""

    def looks():
        given, other = agents.model.task()["inputs"]["gaps"]["file"], agents.data / "other"
        script = look.format(given=given, pool=pool, other=other, skill=agents.skill / "SKILL.md")
        ran = yield from call("exec_bash", script=script)
        assert ran["stdout"] == "groups\nin the pool\n" and ran["stderr"].count("Permission denied") == 5
        yield from call("write_output", name="rows", file="rows.csv")
        yield from call("submit_result", out=3)

    site, agents = made(looks)
    pool = agents.data / "pool"
    for folder in (pool, pool / "closed", agents.data / "other"):
        folder.mkdir()
        (folder / "rows.csv").write_text("in the pool\n")
    agents.closed = [str(pool / "closed")]
    settings = LocalSandboxSettings(
        read_only=(str(tmp_path),), closed=lambda: agents.closed, root=tmp_path / "exec"
    )
    agents.sandbox = LocalSandbox(settings)
    outputs = {"out": {"type": "integer"}, "rows": {"format": "test.rows"}}
    review = agents.step(
        inputs={"gaps": {"groups": 3}, "pool": str(pool)},
        folders=["pool"],
        outputs=outputs,
        tools=["exec_bash", "write_output", "submit_result"],
    )
    run = site.run(lock(review))
    assert run.state is RunState.ENDED, run.detail
    rows = site.outputs("review")["rows"]
    assert (rows["name"], agents.store.path(bare(rows)).read_text()) == ("rows.csv", "mine\n")
    assert not [one for one in (tmp_path / "exec").rglob("*") if one.is_file()]


# ---- wrong answers and limits ------------------------------------------------------------------------------
def wrong(times):
    """An agent whose first answers are wrong."""

    def script():
        for _ in range(times):
            yield "submit_result", {"out": 1000}
        yield from call("submit_result", out=5)

    return script


def failure(site):
    """Why the run stands still."""
    [found] = site.store.run("run-1").detail["failures"]
    return found["cause"], found["message"]


def test_a_wrong_answer_goes_back_to_the_agent_twice(made):
    site, agents = made(wrong(2))
    assert site.run(lock(agents.step())).state is RunState.ENDED
    assert site.outputs("review") == {"out": 5}


def test_the_third_wrong_answer_fails_the_step(made):
    site, agents = made(wrong(3))
    assert site.run(lock(agents.step())).state is RunState.ATTENTION
    cause, message = failure(site)
    assert cause == "agent_failed" and message.startswith("The agent gave no valid answer: ")
    assert f"The step ended without an answer: {message}" in saved(site, "log.txt")
    nothing_is_left(agents)


def test_a_card_can_say_what_counts_when_its_agent_fails(made):
    site, agents = made(wrong(3))
    outputs = {"out": {"type": "integer", "max": 100, "required": False}}
    review = agents.step(outputs=outputs, on_error={"use": {"out": None}})
    assert site.run(lock(review)).state is RunState.ENDED
    [record] = site.store.tries("run-1")
    assert (record.state, record.outputs, record.error["cause"]) == (
        StepState.SUCCEEDED,
        {"out": None},
        "agent_failed",
    )


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"seconds": 1}, "The agent run exceeded 1 s"),
        ({"model_turns": 2}, "The agent gave no valid answer in its 2 turns"),
        ({"tool_calls": 1}, "The model asked for more than 1 tool calls"),
    ],
)
def test_the_limits_of_the_card_hold(made, limits, message):
    def goes_on():
        while True:
            yield "exec_python", {"script": "import time; time.sleep(0.4)", "timeout_seconds": 60}

    site, agents = made(goes_on)
    assert site.run(lock(agents.step(limits=limits))).state is RunState.ATTENTION
    assert failure(site) == ("agent_failed", message)
    nothing_is_left(agents)


def test_an_agent_ends_with_the_time_of_its_plan(made):
    """The plan ends with that reason: nothing is wrong with the agent."""
    site, agents = made(waits)
    ended = site.run(lock(agents.step()), limits=RunLimits(deadline=time.time() + 2.5))
    assert (ended.state, ended.reason) == (RunState.ENDED, "wall_clock")
    assert site.states() == {"review": "cancelled"}
    nothing_is_left(agents)


# ---- a stop, a restart, and problems outside ---------------------------------------------------------------
def test_a_stop_ends_the_script_of_an_agent(made):
    site, agents = made(waits)
    site.create(lock(agents.step()))
    with site.background() as ended:
        assert in_script(agents).running
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED
    assert site.states() == {"review": "cancelled"}
    assert "The step ended without an answer: The step was stopped" in saved(site, "log.txt")
    nothing_is_left(agents)


def test_after_a_restart_the_agent_starts_from_the_beginning(made):
    site, agents = made(waits, answers(4))
    site.create(lock(agents.step()))
    with site.background():
        in_script(agents)
        site.restart()
        nothing_is_left(agents)
        [record] = site.store.tries("run-1")
        assert record.state is StepState.RUNNING  # its end meant nothing
    assert "time.sleep" in saved(site, "log.txt")
    site.engine.advance("run-1")
    assert site.outputs("review") == {"out": 4}
    [record] = site.store.tries("run-1")
    assert record.key.attempt == 1
    assert "time.sleep" not in saved(site, "log.txt")


def test_a_stop_after_a_restart_leaves_no_files(made):
    """The gateway broke off, so the files of the agent are still there. It does not start again."""
    site, agents = made(answers())
    review = one_try(site, agents)
    (agents.jobs / "run-1.review.r0.t1").mkdir(parents=True)
    thread = TryThread(site.agents, review, queue.Queue(), resumed=True, poll_seconds=0.01, grace_seconds=1)
    thread.stop()
    thread.run()
    assert thread.events.get_nowait().state is StepState.CANCELLED
    assert not agents.model.asked
    nothing_is_left(agents)


def test_an_agent_finds_nothing_that_an_earlier_start_has_left(made):
    def looks():
        assert not left.exists() and left.parent.is_dir()
        yield from call("submit_result", out=3)

    site, agents = made(looks)
    left = agents.jobs / "run-1.review.r0.t1" / "old.csv"
    left.parent.mkdir(parents=True)
    left.write_text("the gateway that made it broke off")
    assert site.run(lock(agents.step())).state is RunState.ENDED


def test_what_a_closing_gateway_stops_has_not_ended(made):
    """The one who watches a step may look once more after the agent was stopped. "Cancelled" would be saved,
    and nobody has asked for that."""
    site, agents = made(waits, waits)
    review = one_try(site, agents)
    site.agents.start(review)
    in_script(agents)
    site.agents.close()
    nothing_is_left(agents)
    assert site.agents.poll(review).state is StepState.RUNNING
    site.agents.start(replace(review, key=replace(review.key, attempt=2)))  # and nothing new begins
    assert not [one for one in threading.enumerate() if one.name.startswith("khai-agent")]


def test_one_can_see_what_an_agent_does_and_what_it_waits_for(made):
    site, agents = made(waits, answers(), at_once=1)
    review = agents.step(settings={"round": "${loop.round}"})
    last = {"last": {"start": None, "next": "${steps.review.outputs.out}"}}
    rounds = loop("rounds", [review], max_rounds=2, at_once=2, vars=last)
    site.create(lock(rounds, deliver={"out": "${vars.last}"}))
    with site.background():
        in_script(agents)
        [first] = [one for one in site.engine.status("run-1")["steps"] if one.get("round") == 1]
        assert first["progress"] | {"t": 0} == {
            "t": 0,
            "phase": "agent",
            "step": 1,
            "of": 12,
            "message": "runs exec_python",
        }
        waiting = "one of the agents that work now to end"
        until(lambda: waiting in json.dumps(site.engine.status("run-1")), "the second agent waits")
        site.engine.stop("run-1")


def test_a_language_model_that_takes_no_more_requests_is_asked_again_later(made):
    busy = ProviderError(
        "provider_http_error", "Model endpoint did not return a completion", {"status_code": 429}
    )

    def refused():
        raise busy
        yield

    site, agents = made(refused, answers())
    review = agents.step(attempts=2, retry_on=["rate_limited"])
    assert site.run(lock(review)).state is RunState.ENDED
    first, second = site.store.tries("run-1")
    assert (first.error["cause"], second.state) == ("rate_limited", StepState.SUCCEEDED)


def test_without_a_language_model_or_a_sandbox_the_step_says_so(made):
    site, agents = made()
    site.run(lock(agents.step()))
    assert failure(site) == ("agent_failed", "This KHAI has no language model for the agent of a step")
    agents.model.error = ProviderError("deft_profile_unavailable", "The key of this model is gone")
    site.engine.retry("run-1")
    site.engine.advance("run-1")
    assert failure(site) == ("agent_failed", "The key of this model is gone")


@pytest.mark.parametrize(
    "error, message",
    [
        (None, "This gateway cannot run the scripts of agents now: it has no sandbox"),
        (
            ProviderError("sandbox_unavailable", "No sandbox could be started: no image"),
            "The sandbox of the step: No sandbox could be started: no image",
        ),
        ("No Landlock here\n", "The sandbox of the step runs no scripts: No Landlock here"),
    ],
    ids=["none", "not made", "runs nothing"],
)
def test_a_sandbox_that_cannot_be_used_is_a_problem_outside_the_step(made, error, message):
    site, agents = made(answers())
    if error is None:
        agents.sandbox = None
    else:
        agents.sandbox.error = error
    site.run(lock(agents.step()))
    assert failure(site) == ("worker_not_ready", message)
    assert not agents.model.asked  # nobody waits for an answer that cannot come


def test_a_skill_that_has_changed_since_the_check_is_not_run(made):
    site, agents = made(answers())
    review = agents.step()
    (agents.skill / "SKILL.md").write_text("---\nname: test-review\n---\nSay 7.")
    site.run(lock(review))
    cause, message = failure(site)
    assert cause == "bad_request" and "Compile the workflow again" in message


def test_the_same_question_is_not_asked_twice(made):
    site, agents = made(answers(3), answers(4), answers(5))
    review = agents.step(inputs={"gaps": {"groups": 2}}, reuse="always")
    site.run(lock(review))
    site.run(lock(review), run_id="run-2", number=2)
    assert site.outputs("review", "run-2") == {"out": 3} and len(agents.model.asked) == 1
    other = agents.step(inputs={"gaps": {"groups": 3}}, reuse="always")
    site.run(lock(other), run_id="run-3", number=3)
    assert site.outputs("review", "run-3") == {"out": 4}


def test_the_clock_of_the_engine_is_not_the_agents(made):
    """A gateway whose clock is set forward does not cut an agent short."""
    clock = RunningClock()
    site, agents = made(answers(), clock=clock, options=FAST)
    clock.ahead = 3600.0
    assert site.run(lock(agents.step())).state is RunState.ENDED
