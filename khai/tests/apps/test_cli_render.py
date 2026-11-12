# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat's terminal layout (khai.apps.cli.render) and the live plan updates (ChatView)."""

import io
import threading
import unittest
from unittest import mock

from khai.apps.cli.main import ChatView
from khai.apps.cli.render import Renderer, use_color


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
        self.assertEqual((out.getvalue(), err.getvalue()), ("", "error [provider_timeout]: Model request timed out\n"))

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
        with mock.patch("builtins.input", side_effect=lambda prompt: seen.append(renderer.prompt_open) or "hi"):
            self.assertEqual(renderer.read_line(), "hi")
        self.assertEqual((seen, renderer.prompt_open), ([True], False))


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


if __name__ == "__main__":
    unittest.main()
