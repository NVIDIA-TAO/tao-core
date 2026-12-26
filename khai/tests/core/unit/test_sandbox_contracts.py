# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scripts of agents that a worker runs, and the files that come back: what fits in a message."""

import json
from dataclasses import replace
from pathlib import PurePosixPath

import pytest

from khai.core.contracts.sandboxes import (
    MAX_CLOSED,
    MAX_CODE_CHARS,
    MAX_CODE_SECONDS,
    MAX_PART_BYTES,
    MAX_STREAM_CHARS,
    CodeResult,
    CodeRun,
    FilePart,
)
from khai.core.errors import ValidationError
from khai.core.interfaces.sandbox import closed_in

RUN = CodeRun(run_id="r1", interpreter="python", script="print(1)", timeout_seconds=60)
ENDED = CodeResult(run_id="r1", ended=True, seconds=2.0, exit_code=0, stdout="1\n")
PART = FilePart(path="rows.json", offset=0, size=10)


@pytest.mark.parametrize(
    "record",
    [
        replace(RUN, closed=("/khai/sites/data/test",)),
        ENDED,
        CodeResult(run_id="r1", ended=False, seconds=0.0),
        CodeResult(run_id="r1", ended=True, seconds=9.0, stopped="output_limit", truncated=True),
        replace(PART, closed=("/khai/sites/data/test",)),
    ],
)
def test_the_records_come_back_as_they_were_sent(record):
    assert type(record).from_dict(json.loads(json.dumps(record.to_dict()))) == record


@pytest.mark.parametrize(
    "change, code",
    [
        ({"run_id": ""}, "invalid_code_run"),
        ({"run_id": "../r1"}, "invalid_code_run"),
        ({"run_id": "r" * 65}, "invalid_code_run"),
        ({"run_id": "r1\n"}, "invalid_code_run"),
        ({"interpreter": "ruby"}, "invalid_interpreter"),
        ({"script": "print('\ud800')"}, "invalid_script"),
        ({"timeout_seconds": 0}, "invalid_code_run"),
        ({"timeout_seconds": MAX_CODE_SECONDS + 1}, "invalid_code_run"),
        ({"closed": ("test",)}, "invalid_sandbox_path"),
        ({"closed": ("",)}, "invalid_sandbox_path"),
        ({"closed": ("/a\0b",)}, "invalid_sandbox_path"),
        ({"closed": tuple(f"/{n}" for n in range(MAX_CLOSED + 1))}, "invalid_sandbox_path"),
    ],
)
def test_a_script_that_no_worker_can_run_is_refused(change, code):
    with pytest.raises(ValidationError) as refused:
        replace(RUN, **change)
    assert refused.value.code == code


def test_the_limit_of_a_script_is_the_text_that_travels():
    """A message is JSON of a limited size, in which some characters take six or twelve times their place."""
    assert replace(RUN, script="x" * (MAX_CODE_CHARS - 2))
    a_sixth = MAX_CODE_CHARS // 6 + 1
    for script in ("x" * (MAX_CODE_CHARS - 1), "\0" * a_sixth, "é" * a_sixth):
        with pytest.raises(ValidationError) as refused:
            replace(RUN, script=script)
        assert refused.value.code == "script_too_large"


@pytest.mark.parametrize(
    "change",
    [
        {"seconds": -1.0},
        {"exit_code": None},  # it has ended, but how?
        {"ended": False},  # it runs, and has an exit code
        {"stdout": "x" * (MAX_STREAM_CHARS + 1)},
        {"stderr": "x" * (MAX_STREAM_CHARS + 1)},
        {"run_id": "r 1"},
    ],
)
def test_a_result_that_contradicts_itself_is_refused(change):
    with pytest.raises(ValidationError):
        replace(ENDED, **change)


@pytest.mark.parametrize("change", [{"stdout": "1"}, {"stderr": "1"}, {"truncated": True}])
def test_a_script_that_runs_has_no_output_yet(change):
    with pytest.raises(ValidationError):
        CodeResult(run_id="r1", ended=False, seconds=1.0, **change)


@pytest.mark.parametrize(
    "change, code",
    [
        ({"path": ""}, "invalid_sandbox_path"),
        ({"path": "a\0b"}, "invalid_sandbox_path"),
        ({"offset": -1}, "invalid_read"),
        ({"size": 0}, "invalid_read"),
        ({"size": MAX_PART_BYTES + 1}, "invalid_read"),
        ({"closed": ("test",)}, "invalid_sandbox_path"),
    ],
)
def test_a_part_of_a_file_that_cannot_be_read_is_refused(change, code):
    with pytest.raises(ValidationError) as refused:
        replace(PART, **change)
    assert refused.value.code == code


def test_what_is_closed_here_is_named_as_a_sandbox_sees_it(tmp_path):
    """The folders of a sandbox can have other paths there, and the links that lead to them stay here."""
    disk = tmp_path / "disk"
    (disk / "pas" / "test").mkdir(parents=True)
    (tmp_path / "home").symlink_to(disk)
    linked = tmp_path / "home" / "pas"

    mounts = [(linked, PurePosixPath("/khai/data/pas")), (disk / "pas" / "test", PurePosixPath("/test"))]
    both = ["/khai/data/pas/test/a.json", "/test/a.json"]
    assert closed_in(mounts, [str(linked / "test" / "a.json")]) == both
    assert closed_in(mounts, [str(disk)]) == ["/khai/data/pas", "/test"]  # they are in it
    assert closed_in(mounts, [str(disk / "pas" / "train"), str(disk / "other")]) == ["/khai/data/pas/train"]
    assert closed_in(mounts, []) == closed_in([], [str(disk)]) == []
