# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Job's progress lines and cooperative cancel (``khai.op.progress``, the container contract)."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from khai.core.cv.container import CANCEL_FILE, PROGRESS_FILE, ProgressLine
from khai.core.errors import ErrorCategory
from khai.op.progress import END_PHASE, NO_PROGRESS, Cancelled, Pace, Progress, Update, active, current


class Clock:
    """Monotonic seconds a test moves by hand."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.clock = Clock()

    def tearDown(self):
        self.directory.cleanup()

    def progress(self, pace=Pace(every_s=5, poll_s=0)):
        return Progress(self.root, pace, self.clock)

    def lines(self):
        return [ProgressLine.check(json.loads(line)) for line in (self.root / PROGRESS_FILE).read_text().splitlines()]

    def test_one_line_per_phase_per_interval_and_always_on_a_phase_change_and_at_the_end(self):
        progress = self.progress()
        for second in range(12):                       # train: lines at 0, 5 and 10 s
            self.clock.now = second
            progress.tick(Update("train", step=second, of=20, epoch=1, metrics={"loss": 1 / (second + 1)}))
        progress.tick(Update("evaluate", step=0, of=2))   # a new phase: written at once
        progress.tick(Update("evaluate", step=1, of=2))   # held back ...
        progress.finish("succeeded")                     # ... and written at the end, before the end line
        lines = self.lines()
        self.assertEqual([(line["phase"], line["step"]) for line in lines],
                         [("train", 0), ("train", 5), ("train", 10), ("evaluate", 0), ("evaluate", 1), (END_PHASE, None)])
        self.assertEqual((lines[0]["epoch"], lines[0]["metrics"], lines[-1]["message"]), (1, {"loss": 1.0}, "succeeded"))
        self.assertTrue(lines[0]["t"].endswith("Z"))

    def test_a_line_that_cannot_be_written_never_fails_the_job_and_is_logged_once(self):
        progress = Progress(self.root / "missing", Pace(every_s=0, poll_s=0), self.clock)
        with self.assertLogs("khai.op.progress", "WARNING") as logged:
            progress.tick(Update("train", step=1))
            progress.tick(Update("train", step=2, metrics={"loss": "not a number"}))
            progress.finish("succeeded")
        self.assertEqual(len(logged.records), 1)

    def test_the_cancel_file_stops_the_job_at_the_next_check(self):
        progress = self.progress(Pace(every_s=5, poll_s=10))
        progress.tick(Update("train", step=0))           # checked at 0 s: nothing to stop
        (self.root / CANCEL_FILE).touch()
        self.clock.now = 9
        progress.tick(Update("train", step=1))           # not checked again before 10 s
        self.clock.now = 10
        with self.assertRaises(Cancelled) as stopped:
            progress.tick(Update("train", step=2))
        self.assertEqual((stopped.exception.code, stopped.exception.category), ("cancelled", ErrorCategory.CANCELLED))

    def test_a_past_deadline_cancels_at_the_first_tick(self):
        progress = self.progress(Pace(every_s=5, poll_s=60, deadline=datetime.now(timezone.utc) - timedelta(seconds=1)))
        with self.assertRaises(Cancelled) as stopped:
            list(progress.each("embed", ["a", "b"]))
        self.assertEqual(stopped.exception.code, "deadline_passed")
        later = self.progress(Pace(every_s=5, poll_s=0, deadline=datetime.now(timezone.utc) + timedelta(hours=1)))
        self.assertEqual(list(later.each("embed", iter(["a", "b"]))), ["a", "b"])

    def test_each_ticks_before_every_item_with_the_count_when_known(self):
        progress = self.progress(Pace(every_s=0, poll_s=0))
        self.assertEqual(list(progress.each("predict", ["a", "b", "c"])), ["a", "b", "c"])
        self.assertEqual([(line["step"], line["of"]) for line in self.lines()], [(0, 3), (1, 3), (2, 3)])

    def test_outside_a_job_ticks_do_nothing_and_active_sets_the_current_job(self):
        self.assertIs(current(), NO_PROGRESS)
        NO_PROGRESS.tick(Update("train"))
        NO_PROGRESS.finish("succeeded")
        self.assertEqual(list(NO_PROGRESS.each("predict", [1, 2])), [1, 2])
        progress = self.progress()
        with active(progress):
            self.assertIs(current(), progress)
        self.assertIs(current(), NO_PROGRESS)
        self.assertFalse((self.root / PROGRESS_FILE).exists())


if __name__ == "__main__":
    unittest.main()
