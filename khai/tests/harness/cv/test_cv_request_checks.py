# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What requests of every kind share: the words for the limits, and the checks of files and folders."""

import os

import pytest

from khai.harness.cv.limits import most_text
from khai.harness.cv.site_files import folder_problem, into_store

HOURS = {"limit_hours": 2.5}


# ---- the limits --------------------------------------------------------------------------------------------
def test_a_plan_with_a_budget_only():
    assert most_text({"budget": HOURS}) == (
        "The plan may use at most 2.5 GPU-hours (hours x GPUs). When a limit is reached, KHAI stops what"
        " runs. That takes a moment, so it can use a little more."
    )


def test_a_plan_with_every_limit():
    limits = {"budget": HOURS, "runtime": {"limit_seconds": 7200}}
    text = most_text(limits, "each step gets 2 GPUs", ["10 rounds"])
    assert text.startswith(
        "The plan may use at most 2.5 GPU-hours (hours x GPUs; each step gets 2 GPUs), 2 hours from its start"
        " and 10 rounds. "
    )


# ---- files and folders -------------------------------------------------------------------------------------
def test_a_folder_that_the_gateway_can_read(tmp_path):
    assert folder_problem(tmp_path) is None


def test_a_folder_that_is_not_there_or_no_folder(tmp_path):
    (tmp_path / "file").write_text("text")
    assert folder_problem(tmp_path / "missing") == "does not exist on the gateway's machine"
    assert folder_problem(tmp_path / "file") == "is not a folder"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read every folder")
def test_a_folder_that_the_gateway_may_not_read(tmp_path):
    closed = tmp_path / "closed"
    (closed / "inside").mkdir(parents=True)
    closed.chmod(0)
    try:
        assert folder_problem(closed) == "is not readable by the gateway (check its permissions)"
        assert folder_problem(closed / "inside").startswith("cannot be read by the gateway")
    finally:
        closed.chmod(0o700)


def test_a_single_file_gets_into_the_store_under_its_own_name(tmp_path):
    store, file = tmp_path / "store", tmp_path / "home" / "my start.pth"
    store.mkdir()
    file.parent.mkdir()
    file.write_text("weights")
    (move,) = into_store([str(file)], store).values()
    assert move.location == str(store / "my start.pth")
    assert move.commands == (
        f"cp -al '{file}' '{store / 'my start.pth'}'",
        f"mv '{file}' '{store / 'my start.pth'}'",
    )
    assert str(move) == (
        f"Bring it in with `{move.commands[0]}` (hard links on the same filesystem: no extra space, the"
        f" original stays) or `{move.commands[1]}`, then use {move.location}"
    )


def test_a_name_that_the_store_has_already_gets_a_number(tmp_path):
    store, home = tmp_path / "store", tmp_path / "home"
    for folder in (store, home):
        (folder / "set-1.0").mkdir(parents=True)
        (folder / "start.pth").write_text(str(folder))
    (store / "start-2.pth").write_text("one more")
    file, folder = f"file://{home / 'start.pth'}", str(home / "set-1.0")
    assert into_store([file], store)[file].location == str(store / "start-3.pth")  # keeps its ending
    assert into_store([folder], store)[folder].location == str(store / "set-1.0-2")
