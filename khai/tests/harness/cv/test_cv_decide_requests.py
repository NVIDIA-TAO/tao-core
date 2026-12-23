# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The size of the decide requests: every field that is the same for all the decide Jobs of one
run moved into the run's ``RunContext`` document (staged into each Job's inputs, named by the
request's ``context`` and read through ``{$context:}`` markers), so a recorded request carries
only what varies. These tests keep the recorded fixtures small: a median request fits in five
kilobytes, and the mechanism is present — a request names its context and marks its members.
"""

import json
import statistics
import unittest
from pathlib import Path

DECIDES = Path(__file__).resolve().parent / "fixtures" / "decides"


def _requests() -> list[dict]:
    """Every recorded decide request of every gear fixture."""
    records = []
    for path in sorted(DECIDES.glob("*.json")):
        records += json.loads(path.read_text())["records"]
    return [record["request"] for record in records]


class DecideRequestSizeTests(unittest.TestCase):
    """The recorded requests after the run context moved out of them."""

    def test_the_median_request_fits_in_five_kilobytes(self):
        requests = _requests()
        sizes = sorted(len(json.dumps(request, sort_keys=True).encode()) for request in requests)
        median, biggest = statistics.median(sizes), sizes[-1]
        self.assertLessEqual(
            median,
            5000,
            f"median decide request is {median}B (max {biggest}B over {len(sizes)} requests)",
        )

    def test_a_request_names_its_run_context_and_marks_the_moved_members(self):
        requests = _requests()
        named = [request for request in requests if (request.get("context") or {}).get("sha256")]
        self.assertGreater(len(named), len(requests) // 2)
        marked = [
            request
            for request in named
            if '"$context"' in json.dumps(request["input"])
        ]
        self.assertTrue(marked)
        for request in requests:  # a request without a context keeps its fields inline
            self.assertIsInstance(request.get("context"), (dict, type(None)))


if __name__ == "__main__":
    unittest.main()
