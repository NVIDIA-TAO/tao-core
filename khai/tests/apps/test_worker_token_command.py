# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker token`` prints the token that a worker is set up with, and can replace it."""

import io
from pathlib import Path

import pytest

from khai.apps.cli.main import main
from khai.integrations.compute.logins import SharedToken


@pytest.fixture
def work(tmp_path) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    return folder


def khai(*arguments: str, environment: dict[str, str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["worker", *arguments], environment=environment, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_it_prints_the_token_and_nothing_else(work):
    site = SharedToken(work / "worker-token")
    site.ensure()
    assert khai("token", environment={"KHAI_WORK_DIR": str(work)}) == (0, site.read() + "\n", "")


def test_it_finds_the_working_folder_in_the_settings_file(work, tmp_path):
    SharedToken(work / "worker-token").ensure()
    settings = tmp_path / "settings.env"
    settings.write_text(f"KHAI_WORK_DIR={work}\n")
    environment = {"KHAI_ENV_FILE": str(settings), "HOME": str(tmp_path / "home")}
    assert khai("token", environment=environment)[1] == (work / "worker-token").read_text()


def test_a_new_token_replaces_the_old_one(work):
    site = SharedToken(work / "worker-token")
    site.ensure()
    before = site.read()
    code, out, err = khai("token", "--new", environment={"KHAI_WORK_DIR": str(work)})
    assert code == 0
    assert out.strip() == site.read() != before
    assert site.path.stat().st_mode & 0o777 == 0o600
    assert "KHAI_WORKER_TOKEN" in err and "restart the gateway" in err
    assert before not in err and out.strip() not in err


@pytest.mark.parametrize("arguments", [("token",), ("token", "--new")])
def test_before_the_first_start_it_says_that_the_gateway_makes_the_token(work, arguments):
    """A new token in a folder that no gateway uses would only confuse."""
    code, out, err = khai(*arguments, environment={"KHAI_WORK_DIR": str(work)})
    assert (code, out) == (1, "")
    assert "no_worker_token" in err and str(work / "worker-token") in err
    assert not (work / "worker-token").exists()


def test_a_damaged_token_is_an_error_that_does_not_show_it(work):
    (work / "worker-token").write_text("damaged token")
    code, out, err = khai("token", environment={"KHAI_WORK_DIR": str(work)})
    assert (code, out) == (1, "")
    assert "invalid_worker_token" in err and "damaged token" not in err
