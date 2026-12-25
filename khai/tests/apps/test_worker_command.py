# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker``: what a worker logs in with. ``token`` is for a plain channel; ``add``, ``list`` and
``remove`` are for an encrypted one, where each worker has a key of its own."""

import io
from pathlib import Path

import pytest

from khai.apps.cli.main import main
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.integrations.compute.logins import SharedToken, WorkerKeys
from khai.integrations.compute.workers.settings import is_worker_key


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


@pytest.fixture
def encrypted(work) -> dict[str, str]:
    """The settings of a gateway whose worker channel is encrypted; no command reads the two files."""
    return {
        "KHAI_WORK_DIR": str(work),
        "KHAI_WORKER_LISTENER_CERTIFICATE": "channel.pem",
        "KHAI_WORKER_LISTENER_KEY": "channel.key",
    }


def test_add_prints_the_key_of_one_worker_and_nothing_else(work, encrypted):
    code, out, err = khai("add", "gpu-1", environment=encrypted)
    keys = WorkerKeys(work / "worker-keys.json")
    keys.load()
    assert code == 0 and is_worker_key(out.strip())
    assert keys.login(out.strip()).worker_id == "gpu-1"
    assert "KHAI_WORKER_TOKEN" in err and "KHAI_WORKER_ID=gpu-1" in err and out.strip() not in err


def test_the_settings_file_says_whether_the_channel_is_encrypted(work, encrypted, tmp_path):
    settings = tmp_path / "settings.env"
    settings.write_text("".join(f"{name}={value}\n" for name, value in encrypted.items()))
    environment = {"KHAI_ENV_FILE": str(settings), "HOME": str(tmp_path / "home")}
    assert khai("add", "gpu-1", environment=environment)[0] == 0
    assert list(WorkerKeys(work / "worker-keys.json").workers()) == ["gpu-1"]


def test_list_shows_the_workers_and_remove_takes_a_key_back(work, encrypted):
    assert khai("list", environment=encrypted) == (0, "", "no worker has a key of its own\n")
    key = khai("add", "gpu-1", environment=encrypted)[1].strip()
    khai("add", "gpu-2", environment=encrypted)
    keys = WorkerKeys(work / "worker-keys.json")
    keys.load()
    scope = AccessScope(user_id="local", workspace_id="default")
    keys.register(
        keys.login(key),
        WorkerRegistration(worker_id="gpu-1", instance_id="1", scope=scope, target_id="gpu-1-anna"),
    )

    code, out, err = khai("list", environment=encrypted)
    first, second = out.splitlines()
    assert (code, err) == (0, "")
    assert first.startswith("gpu-1  added 2") and first.endswith(
        "target gpu-1-anna  user local  workspace default"
    )
    assert second.startswith("gpu-2  added 2") and second.endswith("never connected")
    assert key not in out

    assert khai("remove", "gpu-1", environment=encrypted) == (0, "removed gpu-1\n", "")
    assert list(keys.workers()) == ["gpu-2"]


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (("add", "gpu-1"), "worker_exists"),
        (("add", "gpu 2"), "invalid_worker_id"),
        (("remove", "gpu-2"), "unknown_worker"),
        (("token",), "worker_channel_encrypted"),
        (("token", "--new"), "worker_channel_encrypted"),
    ],
)
def test_what_an_encrypted_site_refuses(work, encrypted, arguments, code):
    khai("add", "gpu-1", environment=encrypted)
    SharedToken(work / "worker-token").ensure()  # left from the time when the channel was plain
    before = {path: path.read_bytes() for path in work.iterdir()}
    exit_code, out, err = khai(*arguments, environment=encrypted)
    assert (exit_code, out) == (1, "") and code in err
    assert {path: path.read_bytes() for path in work.iterdir()} == before


def test_a_plain_site_gives_no_worker_a_key_of_its_own(work):
    """The worker would never send it: such a key goes only over an encrypted channel."""
    empty = {"KHAI_WORKER_LISTENER_CERTIFICATE": "", "KHAI_WORKER_LISTENER_KEY": ""}
    code, out, err = khai("add", "gpu-1", environment={"KHAI_WORK_DIR": str(work), **empty})
    assert (code, out) == (1, "") and "worker_channel_not_encrypted" in err
    assert "KHAI_WORKER_LISTENER_CERTIFICATE" in err and "khai worker token" in err
    assert list(work.iterdir()) == []


def test_a_certificate_without_its_key_is_an_error_and_never_a_plain_channel(work, encrypted):
    SharedToken(work / "worker-token").ensure()
    del encrypted["KHAI_WORKER_LISTENER_KEY"]
    code, out, err = khai("token", environment=encrypted)
    assert (code, out) == (1, "") and "invalid_config" in err and "KHAI_WORKER_LISTENER_KEY" in err
