# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One output cursor counts retained UTF-8 bytes across both pipes and progress."""

import asyncio
from unittest.mock import patch

import pytest

from khai.harness.tools.process_output import OutputJournal


def test_pages_replay_without_consuming_or_splitting_unicode():
    async def scenario():
        journal = OutputJournal()
        raw = "A🐍B".encode()
        journal.append("stdout", raw[:3])
        journal.append("stderr", b"!")
        journal.append("stdout", raw[3:])
        journal.append("progress", b"done")
        page = await journal.read(0, 0, 5)
        assert page == {
            "events": [{"stream": "stdout", "text": "A"}, {"stream": "stderr", "text": "!"}],
            "next_cursor": 2, "end_cursor": 11, "gap": False,
        }
        assert await journal.read(0, 0, 5) == page
        tail = await journal.read(page["next_cursor"], 0, 20)
        assert tail["events"] == [
            {"stream": "stdout", "text": "🐍B"}, {"stream": "progress", "text": "done"},
        ]
        assert tail["next_cursor"] == tail["end_cursor"] == 11
        for cursor in (-1, 3, 12):
            with pytest.raises(ValueError):
                await journal.read(cursor, 0, 1024)

    asyncio.run(scenario())


def test_byte_limit_trims_partial_character_and_reports_gap():
    async def scenario():
        journal = OutputJournal()
        journal.append("stdout", b"prefix" * 12000 + "🐍".encode() + b"x" * 65534)
        journal.close()
        page = await journal.read(0, 0, 65536)
        assert page["gap"] and page["next_cursor"] == page["end_cursor"] == 72000 + 4 + 65534
        assert "".join(event["text"] for event in page["events"]) == "x" * 65534
        replay = await journal.read(72004, 0, 65536)
        assert not replay["gap"] and replay["events"] == page["events"]

    asyncio.run(scenario())


def test_many_writes_share_one_wakeup_and_bound_event_counts():
    async def scenario():
        journal = OutputJournal()
        loop = asyncio.get_running_loop()
        readers = [asyncio.create_task(journal.read(0, 3000, 1024)) for _ in range(2)]
        await asyncio.sleep(0)
        with patch.object(loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe) as wake:
            for _ in range(1000):
                journal.append("stdout", b"x")
            assert wake.call_count == 1
        page, duplicate = await asyncio.gather(*readers)
        assert page == duplicate and page["gap"]
        assert len(page["events"]) == 32 and page["next_cursor"] == 1000 - 256 + 32
        count = len(page["events"])
        while page["next_cursor"] < page["end_cursor"]:
            page = await journal.read(page["next_cursor"], 0, 1024)
            assert page["events"] and not page["gap"]
            count += len(page["events"])
        assert count == 256

    asyncio.run(scenario())


def test_timeout_cancellation_thread_output_and_close_leave_receipts_readable():
    async def scenario():
        journal = OutputJournal()
        assert not (await journal.read(0, 1, 64))["events"]
        abandoned = asyncio.create_task(journal.read(0, 5000, 64))
        waiting = asyncio.create_task(journal.read(0, 5000, 64))
        await asyncio.sleep(0)
        abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned
        await asyncio.to_thread(journal.append, "stdout", b"ok\xe2")
        first = await asyncio.wait_for(waiting, 1)
        assert first["events"] == [{"stream": "stdout", "text": "ok"}]
        waiting = asyncio.create_task(journal.read(first["next_cursor"], 5000, 64))
        await asyncio.sleep(0)
        journal.close()
        journal.close()
        await asyncio.to_thread(journal.append, "stderr", b"late")
        tail = await asyncio.wait_for(waiting, 1)
        assert tail["events"] == [{"stream": "stdout", "text": "\ufffd"}]
        assert tail["next_cursor"] == tail["end_cursor"] == 5
        assert not (await asyncio.wait_for(journal.read(5, 5000, 64), 1))["events"]

    asyncio.run(scenario())
