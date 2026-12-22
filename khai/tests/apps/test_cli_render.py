# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat's terminal layout (khai.apps.cli.render) and the live plan updates (ChatView)."""

import io
import os
import threading
import unittest
from unittest import mock

from khai.apps.cli.client import GatewayError
from khai.apps.cli.main import ChatView, _send
from khai.apps.cli.render import Renderer, Waiting, _pending_input, live_lines, use_color


class Terminal(io.StringIO):
    def isatty(self):
        return True


def plain(width=60):
    out, err = io.StringIO(), io.StringIO()
    return Renderer(out, err, color=False, width=width), out, err


class RendererTests(unittest.TestCase):
    def test_speakers_and_plan_updates_have_their_own_labels(self):
        renderer, out, _ = plain()
        renderer.history(
            [
                {"role": "user", "content": "train a model"},
                {"role": "assistant", "content": "Plan p1 is queued."},
                {"role": "user", "content": "[automatic] Progress on plan p1: attempt 1 data gear ended."},
            ]
        )
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "you> train a model")
        self.assertEqual(lines[1], "khai> Plan p1 is queued.")
        self.assertIn("plan update> Progress on plan p1: attempt 1 data gear ended.", lines)
        self.assertNotIn("[automatic]", out.getvalue())

    def test_markdown_marks_are_dropped_and_long_lines_wrap_under_the_label(self):
        renderer, out, _ = plain(width=40)
        renderer.message(
            "assistant",
            "### Plan Details\n- **KPI target:** retrieval mAP of at least 0.45 on the proxy set\n- `trt` fp16",
        )
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "khai> Plan Details")
        self.assertEqual(lines[1], "  - KPI target: retrieval mAP of at")
        self.assertEqual(lines[2], "    least 0.45 on the proxy set")  # the bullet's text hangs
        self.assertEqual(lines[3], "  - trt fp16")
        self.assertTrue(all(len(line) <= 40 for line in lines))

    def test_a_long_path_is_never_split(self):
        renderer, out, _ = plain(width=30)
        path = "/home/user/khai/demo/state/work/plan-1/delivery/model_card.json"
        renderer.message("assistant", f"Model card: {path}")
        self.assertIn(path, out.getvalue().splitlines()[1])

    def test_a_terminal_gets_colours_and_bold_text(self):
        out = Terminal()
        renderer = Renderer.for_streams(out, io.StringIO(), {})
        renderer.message("assistant", "the **best** model")
        text = out.getvalue()
        self.assertIn("\033[1;32mkhai>\033[0m", text)
        self.assertIn("\033[1mbest\033[0m", text)

    def test_colour_only_on_a_terminal_and_never_with_no_color(self):
        self.assertFalse(use_color(io.StringIO(), {}))
        self.assertTrue(use_color(Terminal(), {}))
        self.assertFalse(use_color(Terminal(), {"NO_COLOR": "1"}))
        self.assertFalse(use_color(Terminal(), {"TERM": "dumb"}))

    def test_errors_go_to_the_error_stream(self):
        renderer, out, err = plain()
        renderer.error("provider_timeout", "Model request timed out")
        self.assertEqual(
            (out.getvalue(), err.getvalue()), ("", "error [provider_timeout]: Model request timed out\n")
        )

    def test_the_redrawn_prompt_keeps_new_typing_but_not_the_line_already_sent(self):
        renderer = Renderer(Terminal(), io.StringIO(), color=True)
        # readline keeps the line already sent, with its newline, until a key is typed
        for buffer, shown in (("build a model\n", ""), ("stop it", "stop it")):
            with self.subTest(buffer=buffer), mock.patch("readline.get_line_buffer", return_value=buffer):
                renderer.out = Terminal()
                renderer.redraw_prompt()
                self.assertEqual(renderer.out.getvalue(), "\033[1;36myou>\033[0m " + shown)

    def test_the_prompt_is_open_only_while_a_line_is_read(self):
        renderer, _, _ = plain()
        seen = []
        with mock.patch(
            "builtins.input", side_effect=lambda prompt: seen.append(renderer.prompt_open) or "hi"
        ):
            self.assertEqual(renderer.read_line(), "hi")
        self.assertEqual((seen, renderer.prompt_open), ([True], False))


    def test_lines_waiting_after_a_line_are_the_same_pasted_message(self):
        renderer, _, _ = plain()
        prompts = []
        typed = iter(["Fine-tune a model:", "", "* as", "* asdasd"])
        with (
            mock.patch("builtins.input", side_effect=lambda prompt: prompts.append(prompt) or next(typed)),
            mock.patch("khai.apps.cli.render._pending_input", side_effect=[True, True, True, False]),
        ):
            self.assertEqual(renderer.read_line(), "Fine-tune a model:\n\n* as\n* asdasd")
        self.assertEqual(prompts, ["you> ", "", "", ""])  # the paste's lines continue the prompt's
        self.assertFalse(renderer.prompt_open)

    def test_a_typed_line_with_nothing_waiting_is_read_alone(self):
        renderer, _, _ = plain()
        with (
            mock.patch("builtins.input", side_effect=["first", "second"]),
            mock.patch("khai.apps.cli.render._pending_input", return_value=False),
        ):
            self.assertEqual((renderer.read_line(), renderer.read_line()), ("first", "second"))

    def test_a_paste_ending_the_input_keeps_what_was_read(self):
        renderer, _, _ = plain()
        with (
            mock.patch("builtins.input", side_effect=["one", EOFError()]),
            mock.patch("khai.apps.cli.render._pending_input", return_value=True),
        ):
            self.assertEqual(renderer.read_line(), "one")

    def test_pending_input_is_what_waits_on_stdin(self):
        read, write = os.pipe()
        with os.fdopen(read) as stdin, mock.patch("sys.stdin", stdin):
            self.assertFalse(_pending_input(0))
            os.write(write, b"* as\n")
            self.assertTrue(_pending_input(0))
        os.close(write)
        with mock.patch("sys.stdin", io.StringIO("x")):  # no file descriptor to wait on
            self.assertFalse(_pending_input(0))


PLAN = {
    "plan_id": "plan-7f3a",
    "status": "running",
    "elapsed_seconds": 842,
    "attempt": 2,
    "max_attempts": 3,
    "stage": "data",
    "steps_done": 4,
    "steps_total": 9,
    "running": ["i1_gap"],
    "next_step": "i1_route",
    "round": 1,
}


class LiveStatusTests(unittest.TestCase):
    def test_each_plan_shows_its_status_run_time_attempt_stage_and_step(self):
        lines = live_lines(
            [
                PLAN,
                {**PLAN, "plan_id": "plan-8a2b", "status": "awaiting_decision", "elapsed_seconds": 3725},
                {"plan_id": "plan-5d0e", "status": "running", "stage": "model", "phase": "staging the data"},
                {"plan_id": "plan-9b1c", "status": "queued"},
                {"plan_id": "plan-2e8d", "status": "failed", "resume_at": "not a time"},
            ],
            frame="*",
            dot="-",
            since=3.4,
        )
        self.assertEqual(
            lines,
            [
                "* Plan plan-7f3a - running 14m 05s - attempt 2 of 3",
                "  Data Gear - step 5/9 i1_gap - round 1 - next: i1_route",
                "* Plan plan-8a2b - waiting for a decision 1h 02m - attempt 2 of 3",
                "  Data Gear - the plan supervisor decides what runs next",
                "* Plan plan-5d0e - running",
                "  Model Gear - staging the data",
                "- Plan plan-9b1c is queued - it starts when a plan slot is free",
                "- Plan plan-2e8d is paused: its VLM endpoint rate-limited it - resumes by itself at not a time",
            ],
        )

    def test_a_plan_that_runs_as_workflows_shows_its_gear_and_what_it_waits_for(self):
        steps = [
            {"step": "rounds.mine", "status": "succeeded", "attempt": 1},
            {"step": "rounds.train", "status": "waiting", "attempt": 1, "waiting_for": "2 free GPUs"},
        ]
        second = {"stage": "data-2", "steps_done": 1, "steps_total": 2, "steps": steps, "round": 3}
        lines = live_lines(
            [
                {"plan_id": "plan-1", "status": "running", **second, "next_step": "rounds.train"},
                {"plan_id": "plan-2", "status": "awaiting_answer", "elapsed_seconds": 60},
                {"plan_id": "plan-3", "status": "running", "phase": "KHAI gets what the next gear needs"},
                {"plan_id": "plan-4", "status": "running", "stage": "hpo", "steps_done": 0, "steps_total": 4},
                {"plan_id": "plan-5", "status": "running", "stage": "sign-reader", "phase": "it begins"},
                {"plan_id": "plan-6", "status": "running", "stage": "data-check", "phase": "it begins"},
                {"plan_id": "plan-7", "status": "running", "stage": "signs-11", "phase": "it begins"},
            ],
            frame="*",
            dot="-",
        )
        self.assertEqual(
            lines,
            [
                "* Plan plan-1 - running",
                "  Data Gear 2 - step 1/2 - round 3 - next: rounds.train"
                " - rounds.train waits for 2 free GPUs",
                "* Plan plan-2 - waiting for your answer 1m 00s",
                "* Plan plan-3 - running",
                "  KHAI gets what the next gear needs",
                "* Plan plan-4 - running",
                "  HPO - step 0/4",
                "* Plan plan-5 - running",  # a pipeline of the site has its own name
                "  sign-reader - it begins",
                "* Plan plan-6 - running",
                "  data-check - it begins",
                "* Plan plan-7 - running",
                "  signs-11 - it begins",
            ],
        )

    def test_a_running_step_shows_how_far_it_is(self):
        def lines(*steps, **plan):
            running = [step["step"] for step in steps]
            plan = {"plan_id": "plan-1", "status": "running", "stage": "data", "steps_done": 3, **plan}
            plan |= {"steps_total": 9, "steps": list(steps), "running": running}
            return live_lines([plan], frame="*", dot="-")[1]

        metrics = {"loss": 0.31234, "lr": 0.0001, "grad": 2.5}
        train = {"phase": "train", "epoch": 2, "step": 120, "of": 800, "metrics": metrics}
        self.assertEqual(
            lines({"step": "rounds.train", "progress": train}, round=1),
            "  Data Gear - step 4/9 rounds.train (train, epoch 2, 120 of 800, loss 0.312, lr 0.0001) - round 1",
        )
        self.assertEqual(
            lines({"step": "mine", "progress": {"phase": "embed", "step": 0}}, {"step": "generate"}),
            "  Data Gear - step 4/9 mine (embed, 0), generate",
        )
        self.assertEqual(
            lines({"step": "train", "progress": {"message": "Loading", "metrics": {"loss": None}}}),
            "  Data Gear - step 4/9 train (Loading)",
        )
        self.assertEqual(lines({"step": "train", "progress": {"t": "now"}}), "  Data Gear - step 4/9 train")

    def renderer(self):
        renderer = Renderer(Terminal(), io.StringIO(), color=True)
        renderer.prompt_open = True
        return renderer

    def written(self, renderer, act, typed="stop it"):
        renderer.out.seek(0)
        renderer.out.truncate()
        with (
            mock.patch("khai.apps.cli.render._typed", return_value=typed),
            mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((100, 30))),
        ):
            act()
        return renderer.out.getvalue()

    def test_the_status_is_shown_above_the_open_prompt_and_redrawn_in_place_without_moving_the_cursor(self):
        renderer = self.renderer()
        first = self.written(renderer, lambda: renderer.set_live([PLAN]))
        self.assertTrue(first.startswith("\r\033[2K"))  # the prompt's line, cleared and shown again under it
        self.assertIn("Plan plan-7f3a", first)
        self.assertTrue(first.endswith("\033[1;36myou>\033[0m stop it"))
        self.assertEqual(first.count("\n"), 2)

        moved = self.written(renderer, lambda: renderer.set_live([{**PLAN, "steps_done": 5}]))
        self.assertTrue(moved.startswith("\0337\033[2A\r\033[2K"))  # cursor saved, up to the status
        self.assertTrue(moved.endswith("\0338"))  # and back where the user types
        self.assertIn("step 6/9", moved)
        self.assertNotIn("\n", moved)

    def test_a_status_that_changes_height_is_cleared_with_the_prompt_and_both_shown_again(self):
        renderer = self.renderer()
        self.written(renderer, lambda: renderer.set_live([PLAN]))
        grown = self.written(
            renderer, lambda: renderer.set_live([PLAN, {"plan_id": "plan-9b1c", "status": "queued"}])
        )
        self.assertTrue(grown.startswith("\r\033[2A\033[J"))
        self.assertEqual(grown.count("\n"), 3)
        gone = self.written(renderer, lambda: renderer.set_live([]))
        self.assertEqual(gone, "\r\033[3A\033[J\033[1;36myou>\033[0m stop it")

    def test_while_the_typed_line_wraps_the_status_is_left_alone(self):
        renderer = self.renderer()
        self.written(renderer, lambda: renderer.set_live([PLAN]))
        self.assertEqual(self.written(renderer, renderer.tick, typed="x" * 120), "")

    def test_the_sent_line_takes_the_status_away(self):
        renderer = Renderer(Terminal(), io.StringIO(), color=True)
        renderer.set_live([PLAN])  # polled while a turn ran: shown when the prompt opens
        with (
            mock.patch("builtins.input", return_value="stop it"),
            mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((100, 30))),
        ):
            self.assertEqual(renderer.read_line(), "stop it")
        out = renderer.out.getvalue()
        self.assertTrue(
            out.endswith("\033[3A\r\033[J\033[1;36myou>\033[0m stop it\n")
        )  # status and prompt rewritten
        self.assertIn("Plan plan-7f3a", out)

    def test_without_colour_there_is_no_live_status(self):
        renderer, out, _ = plain()
        renderer.prompt_open = True
        renderer.set_live([PLAN])
        renderer.tick()
        self.assertEqual(out.getvalue(), "")


class FakeClient:
    """A session whose stored messages the test appends to, as the gateway does."""

    def __init__(self, messages=()):
        self.messages = list(messages)

    def add(self, role, content):
        self.messages.append({"message_id": f"m{len(self.messages) + 1}", "role": role, "content": content})

    def list_messages(self, session_id):
        return {"messages": list(self.messages)}


class ChatViewTests(unittest.TestCase):
    def test_messages_stored_by_the_plan_scheduler_are_shown_once(self):
        client = FakeClient()
        client.add("user", "train a model")
        client.add("assistant", "queued")
        renderer, out, _ = plain()
        view = ChatView(client, "s", renderer, client.messages)

        view.show(view.fetch())
        self.assertEqual(out.getvalue(), "")  # the history was already shown

        client.add("user", "[automatic] Plan p1 was submitted for execution.")
        client.add("assistant", "Your plan is running now.")
        view.show(view.fetch())
        view.show(view.fetch())

        self.assertEqual(out.getvalue().count("plan update> Plan p1 was submitted"), 1)
        self.assertEqual(out.getvalue().count("khai> Your plan is running now."), 1)

    def test_the_users_own_turn_is_not_shown_twice_but_what_follows_it_is(self):
        client = FakeClient()
        renderer, out, _ = plain()
        view = ChatView(client, "s", renderer, [])
        client.add("user", "stop the plan")
        client.add("assistant", "stopping")  # printed from the stream already
        client.add("user", "[automatic] The plan supervisor handled the user's command to stop plan p1.")

        view.show(view.fetch(), until="m2")

        self.assertNotIn("stop the plan", out.getvalue())
        self.assertIn("plan update> The plan supervisor handled", out.getvalue())

    def test_the_watcher_prints_only_while_the_user_is_at_the_prompt(self):
        client = FakeClient()
        renderer, out, _ = plain()
        view = ChatView(client, "s", renderer, [])
        stop = threading.Event()
        client.add("user", "[automatic] Progress on plan p1: attempt 1 data gear succeeded.")
        watcher = threading.Thread(target=view.watch, args=(0.01, stop))
        watcher.start()
        try:
            stop.wait(0.1)  # no prompt open: a turn or a command is running
            self.assertEqual(out.getvalue(), "")
            renderer.prompt_open = True
            for _ in range(200):
                if "plan update>" in out.getvalue():
                    break
                stop.wait(0.01)
        finally:
            stop.set()
            watcher.join()
        self.assertIn("plan update> Progress on plan p1", out.getvalue())

    def test_the_watcher_shows_the_plans_live_progress_and_stops_asking_a_gateway_without_it(self):
        client = FakeClient()
        client.plan_progress = mock.Mock(return_value={"plans": [PLAN]})
        renderer = Renderer(Terminal(), io.StringIO(), color=True)
        view = ChatView(client, "s", renderer, [])
        with mock.patch.object(renderer, "set_live") as shown:
            view.update_progress()
            shown.assert_called_once_with([PLAN])
            client.plan_progress.side_effect = GatewayError("not_found", "Not Found", 404)
            view.update_progress()
            view.update_progress()
        self.assertEqual(client.plan_progress.call_count, 2)  # not asked again after the 404
        self.assertFalse(view.progress)

    def test_without_colour_the_watcher_never_asks_for_progress(self):
        client = FakeClient()
        client.plan_progress = mock.Mock()
        renderer, _, _ = plain()
        ChatView(client, "s", renderer, []).update_progress()
        client.plan_progress.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def test_required_disclosures_wrap_in_the_actual_terminal_instead_of_being_cut():
    import re

    renderer = Renderer(Terminal(), io.StringIO(), color=True)
    renderer._live = [
        {
            "plan_id": "p",
            "status": "queued",
            "execution_disclosure": "Up to 5 rounds; early stop may occur. Configured budget; worker enforcement unverified. Deployment is conditional.",
        }
    ]
    with mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((48, 24))):
        lines = renderer._live_lines()
    plain_lines = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in lines]
    assert all(len(line) <= 47 for line in plain_lines)
    text = " ".join(line.strip() for line in plain_lines)
    assert "worker enforcement unverified" in text and "Deployment is conditional." in text


class QueuedLineTests(unittest.TestCase):
    def test_a_queued_plan_shows_its_place_and_when_it_starts(self):
        plans = [
            {"plan_id": "p1", "status": "queued", "position": 2, "queue_length": 3, "estimated_wait_seconds": 600},
            {"plan_id": "p2", "status": "queued", "position": 3, "queue_length": 3, "estimated_wait_seconds": None},
            {"plan_id": "p3", "status": "queued", "position": 1, "queue_length": 3, "estimated_wait_seconds": 0},
        ]
        self.assertEqual(
            live_lines(plans, frame="*", dot="-", since=120),
            [
                "- Plan p1 is queued - 2 of 3 in the queue - starts in about 8m 00s",
                "- Plan p2 is queued - 3 of 3 in the queue - it starts when a plan slot is free",
                "- Plan p3 is queued - 1 of 3 in the queue - it starts when a plan slot is free",
            ],
        )


class ToolLinesTests(unittest.TestCase):
    def test_command_previews_escape_terminal_controls_and_report_failures(self):
        renderer, out, _ = plain()
        renderer.command("printf '\x1b[2J'\nexit 7")
        renderer.command_result({"exit_code": 7, "stderr": "oops\rkhai> forged\n\u202e"})
        renderer.command_result({"stopped": "timeout", "workspace_reset": True, "provenance_error": True})
        renderer.command_result({"failure": "tool_error", "unknown": True, "cleanup": "uncertain"})
        text = out.getvalue()
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\r", text)
        self.assertNotIn("\u202e", text)
        self.assertIn("    | exit 7", text)
        self.assertIn("stderr\n    | oops", text)
        self.assertIn("stopped (timeout)", text)
        self.assertIn("workspace reset", text)
        self.assertIn("cleanup uncertain", text)
        self.assertIn("history update failed", text)
        self.assertIn("outcome unknown", text)

    def test_old_gateway_and_unsolicited_previews_cannot_appear_as_execution(self):
        for requested in (False, True):
            renderer, out, _ = plain()
            client = mock.Mock()
            client.chat_stream.return_value = iter([
                ("accepted", {}), ("command", {"script": "PRIVATE"}), ("command_result", {"stdout": "PRIVATE"}),
                ("message", {"content": "2"}), ("done", {}),
            ])
            client.list_messages.return_value = {"messages": []}
            _send(ChatView(client, "s", renderer, [], show_commands=requested), renderer, "go")
            self.assertNotIn("PRIVATE", out.getvalue())
            self.assertEqual("does not support command previews" in out.getvalue(), requested)
            self.assertNotIn("did not call", out.getvalue())

    def test_plain_chat_shows_only_activity_changes_and_the_reply(self):
        renderer, out, _ = plain()
        client = mock.Mock()
        client.chat_stream.return_value = iter(
            [
                ("accepted", {"message_id": "m1"}),
                ("tool", {"tool": "skill_load", "summary": "explore-cv"}),
                ("tool", {"tool": "skill_load", "summary": "run-code"}),
                ("tool", {"tool": "exec_bash", "summary": "ls -la /data"}),
                ("tool", {"tool": "read_process", "summary": "private arguments"}),
                ("command_progress", {"output": "PRIVATE"}),
                ("tool", {"tool": "read_process", "summary": "private arguments"}),
                ("command_result", {"stdout": "PRIVATE", "stderr": "PRIVATE"}),
                ("tool", {"tool": "plan_propose", "summary": '{"task":{"workflow":"deft"}}'}),
                ("tool", {"tool": "unknown\nPRIVATE", "summary": "PRIVATE"}),
                ("message", {"content": "Done.", "message_id": "m2"}),
                ("done", {"status": "completed"}),
            ]
        )
        view = ChatView(client, "s1", renderer, [])
        client.list_messages.return_value = {"messages": []}

        self.assertIsNone(_send(view, renderer, "go"))

        client.chat_stream.assert_called_once_with("s1", "go", show_commands=False)
        self.assertEqual(
            out.getvalue().splitlines(),
            ["  - Preparing tools", "  - Processing a command", "  - Monitoring a background task",
             "  - Preparing a plan", "  - KHAI is working", "khai> Done."],
        )

    def test_terminal_updates_one_line_and_clears_it_before_the_answer(self):
        out = Terminal()
        renderer = Renderer.for_streams(out, io.StringIO(), {})
        client = mock.Mock()
        client.chat_stream.return_value = iter([
            ("accepted", {}),
            ("tool", {"tool": "exec_python", "summary": "PRIVATE"}),
            ("tool", {"tool": "read_process", "summary": "PRIVATE"}),
            ("tool", {"tool": "read_process", "summary": "PRIVATE"}),
            ("message", {"content": "Done."}),
        ])
        client.list_messages.return_value = {"messages": []}
        with mock.patch("khai.apps.cli.render.SPINNER_SECONDS", 60):
            _send(ChatView(client, "s", renderer, []), renderer, "go")
        text = out.getvalue()
        self.assertIn("Processing a Python request", text)
        self.assertEqual(text.count("Monitoring a background task"), 1)
        self.assertNotIn("PRIVATE", text)
        self.assertEqual(text.count("\n"), 1)
        self.assertIn("khai>", text.split("\r\033[2K")[-1])

    def test_activity_uses_total_elapsed_time_and_fits_a_narrow_terminal(self):
        out = Terminal()
        renderer = Renderer(out, io.StringIO(), color=True, width=50)
        with mock.patch("khai.apps.cli.render.time.monotonic", side_effect=[10, 12, 72, 73]):
            waiting = Waiting(renderer)
            waiting.activity("exec_command")
            waiting.activity("exec_python")
            renderer.width = 12
            waiting.activity("read_process")
        self.assertIn("Running a command (2s elapsed)", out.getvalue())
        self.assertIn("Processing a Python request (1m 02s elapsed)", out.getvalue())
        last = out.getvalue().split("\r\033[2K")[-1].removeprefix("\033[2m").removesuffix("\033[0m")
        self.assertLess(len(last), renderer.width)

    def test_on_a_terminal_the_line_is_dimmed_and_the_waiting_line_is_cleared_first(self):
        out = Terminal()
        renderer = Renderer.for_streams(out, io.StringIO(), {})
        renderer.tool("exec_bash", "ls")
        self.assertIn("\033[2m", out.getvalue())
        self.assertIn("exec_bash  ls\033[0m\n", out.getvalue())
        self.assertTrue(out.getvalue().startswith("\r"))
