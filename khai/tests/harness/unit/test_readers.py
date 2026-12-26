# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading logs and other text files for an agent: in pieces, with the secrets masked."""

import pytest

from khai.core.errors import ValidationError
from khai.harness import readers
from khai.harness.readers import LogReader, read_page, read_tail

SECRET = "api_key=nvapi-abcdefghijklmnopqrstuvwxyz123456"


# ---- a page of a file --------------------------------------------------------------------------------------
def test_a_long_file_comes_a_page_at_a_time(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("".join(f"line {number}\n" for number in range(1, 1001)))
    pages, start = [], 1
    while start is not None:
        pages.append(read_page(path, start))
        start = pages[-1]["next_start"]
    assert [(page["start"], len(page["lines"])) for page in pages] == [(1, 400), (401, 400), (801, 200)]
    assert [line for page in pages for line in page["lines"]] == [f"line {n}" for n in range(1, 1001)]
    assert pages[0]["path"] == str(path)


def test_a_page_ends_after_so_many_bytes_and_a_long_line_comes_in_pieces(tmp_path):
    path = tmp_path / "wide.json"
    path.write_text("x" * (3 * readers.READ_BYTES))
    page = read_page(path)
    assert sum(len(line) for line in page["lines"]) == readers.READ_BYTES
    assert {len(line) for line in page["lines"]} == {readers.READ_LINE_BYTES}
    assert read_page(path, page["next_start"])["lines"][0].startswith("x")


def test_a_page_after_the_end_is_empty(tmp_path):
    path = tmp_path / "short.txt"
    path.write_text("one\ntwo")
    assert read_page(path, 3) == {"path": str(path), "start": 3, "lines": [], "next_start": None}


def test_secrets_are_masked_and_what_is_no_text_is_refused(tmp_path):
    (tmp_path / "config.yaml").write_text(f"a: 1\n{SECRET}\n")
    assert read_page(tmp_path / "config.yaml")["lines"] == ["a: 1", "api_key=[redacted]"]
    assert read_tail(tmp_path / "config.yaml", 1) == "api_key=[redacted]"
    (tmp_path / "weights.pth").write_bytes(b"PK\x03\x04\x00\x00")
    with pytest.raises(ValidationError) as refused:
        read_page(tmp_path / "weights.pth")
    assert refused.value.code == "binary_file"


def test_the_end_of_a_file_is_bounded(tmp_path):
    path = tmp_path / "log.txt"
    path.write_text("".join(f"epoch {number}\n" for number in range(50_000)))
    assert read_tail(path, 2) == "epoch 49998\nepoch 49999"
    assert len(read_tail(path, 50_000)) <= readers.TAIL_BYTES
    path.write_text("")
    assert read_tail(path, 5) == ""


# ---- the gateway's logs ------------------------------------------------------------------------------------
OLD = """\
2026-12-01 08:00:00,000 INFO khai.plans [main] plan.started plan_id=plan-2 session_id=s1
2026-12-01 08:00:01,000 INFO khai.plans [main] plan.started plan_id=plan-21 session_id=s2
"""
NEW = f"""\
2026-12-02 09:00:00,000 ERROR khai.steps [main] step.failed plan_id=plan-2 {SECRET}
Traceback (most recent call last):
  File "train.py", line 3, in <module>

RuntimeError: out of memory
2026-12-02 09:30:00,000 INFO khai.plans [main] plan.ended plan_id=plan-21
an unstamped line that belongs to the other plan
2026-12-02 10:00:00,000 INFO khai.plans [main] plan.ended plan_id=plan-2 status=failed
"""


@pytest.fixture
def logs(tmp_path):
    """The logs of two starts of the gateway."""
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "20261201T080000Z.log").write_text(OLD)
    (folder / "20261202T090000Z.log").write_text(NEW)
    (folder / "notes.txt").write_text("plan-2")
    return LogReader(folder)


def test_the_log_lines_of_a_plan_come_with_their_tracebacks_and_without_secrets(logs):
    found = logs.search(["plan-2"])
    assert found["log_dir"] == str(logs.folder)
    assert [line.split(" [main] ")[-1] for line in found["lines"]] == [
        "plan.started plan_id=plan-2 session_id=s1",
        "step.failed plan_id=plan-2 api_key=[redacted]",
        "Traceback (most recent call last):",
        '  File "train.py", line 3, in <module>',
        "RuntimeError: out of memory",
        "plan.ended plan_id=plan-2 status=failed",
    ]
    assert len(logs.search(["plan-2", "plan-21"])["lines"]) == 9


def test_a_search_can_be_narrowed_by_text_and_time(logs):
    def lines(**limits):
        return [line[:16] for line in logs.search(["plan-2"], **limits)["lines"] if line[:4] == "2026"]

    first, second, third = "2026-12-01 08:00", "2026-12-02 09:00", "2026-12-02 10:00"
    assert lines(text="STEP.failed") == [second]
    assert lines(since="2026-12-02") == [second, third]
    assert lines(until="2026-12-02 09:00") == [first, second]
    assert lines(since="2026-12-01", until="2026-12-01 08:00:00") == [first]
    assert lines(last=1) == [third]
    assert lines(last=0) == [third]  # at least one
    with pytest.raises(ValidationError) as refused:
        logs.search(["plan-2"], since="yesterday")
    assert "YYYY-MM-DD" in refused.value.message


def test_a_search_returns_at_most_so_many_lines(tmp_path):
    stamp = "2026-12-01 08:00:00,000 INFO khai [main] tick plan_id=plan-1"
    (tmp_path / "a.log").write_text("".join(f"{stamp} number={number}\n" for number in range(1000)))
    logs = LogReader(tmp_path)
    assert len(logs.search(["plan-1"])["lines"]) == readers.DEFAULT_LOG_LINES
    assert len(logs.search(["plan-1"], last=5000)["lines"]) == readers.MAX_LOG_LINES
    assert logs.search(["plan-1"], last=1)["lines"][0].endswith("number=999")


def test_only_the_newest_logs_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "LOG_FILES", 2)
    for day in (1, 2, 3):
        (tmp_path / f"2026120{day}.log").write_text(f"2026-12-0{day} 08:00:00,000 INFO plan-1\n")
    assert [line[:10] for line in LogReader(tmp_path).all_lines()] == ["2026-12-02", "2026-12-03"]
    monkeypatch.setattr(readers, "LOG_SCAN_BYTES", 50)  # the newest log and a part of the one before
    assert [line[:10] for line in LogReader(tmp_path).all_lines()] == ["2026-12-03"]


def test_a_gateway_without_logs_finds_nothing(tmp_path):
    assert LogReader(None).search(["plan-1"]) == {"log_dir": None, "lines": []}
    gone = tmp_path / "gone"
    assert LogReader(gone).search(["plan-1"]) == {"log_dir": str(gone), "lines": []}
    assert list(LogReader(gone).all_lines()) == []


def test_a_search_for_no_name_finds_nothing(logs):
    assert logs.search([])["lines"] == []
