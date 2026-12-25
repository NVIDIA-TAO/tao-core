# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker``: the login of the site's GPU workers. It works on the gateway's own files, so it runs on the
gateway's machine, as the account that the gateway runs as.

On a plain channel every worker logs in with the site's token (``token``). On an encrypted one each worker has a
key of its own (``add``, ``list``, ``remove``). A login alone goes to ``out``, so a script can take it from
there."""

import argparse
from collections.abc import Mapping
from typing import TextIO

from khai.core.errors import ValidationError
from khai.integrations.compute.logins import SharedToken, WorkerKeys

from khai.apps.config.dotenv import load_settings_file
from khai.apps.config.worker_listener import (
    CERTIFICATE,
    CERTIFICATE_KEY,
    host_certificate,
    worker_keys_file,
    worker_token_file,
)


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add the commands of ``khai worker``."""
    commands = groups.add_parser(
        "worker", help="the login of GPU workers (on the gateway's machine)"
    ).add_subparsers(dest="command", required=True)
    token = commands.add_parser(
        "token",
        help="print the token that each GPU worker is set up with (KHAI_WORKER_TOKEN), on a plain worker channel",
    )
    token.add_argument(
        "--new",
        action="store_true",
        help="make a new token first, for instance when the old one leaked; set up each worker again with it",
    )
    add = commands.add_parser(
        "add",
        help="print a key for one GPU worker (its KHAI_WORKER_TOKEN), on an encrypted worker channel",
    )
    commands.add_parser("list", help="show the GPU workers that have a key of their own")
    remove = commands.add_parser(
        "remove", help="take the key of a GPU worker back; when it is connected, it is disconnected"
    )
    for command in (add, remove):
        command.add_argument(
            "worker_id", help="the worker's ID: its KHAI_WORKER_ID, by default the name of its machine"
        )


def run(arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    """Run one ``khai worker`` command."""
    settings = {**load_settings_file(environment), **environment}
    encrypted = host_certificate(settings) is not None
    if arguments.command == "token":
        if encrypted:
            raise ValidationError(
                "worker_channel_encrypted",
                "The worker channel is encrypted, so each worker has a key of its own: khai worker add",
            )
        return _token(SharedToken(worker_token_file(settings)), arguments.new, out, err)
    keys = WorkerKeys(worker_keys_file(settings))
    if arguments.command == "add":
        if not encrypted:
            raise ValidationError(
                "worker_channel_not_encrypted",
                f"A worker has a key of its own only on an encrypted channel, which needs {CERTIFICATE} and"
                f" {CERTIFICATE_KEY}. On a plain one it logs in with the site's token: khai worker token",
            )
        return _add(keys, arguments.worker_id, out, err)
    if arguments.command == "remove":
        keys.remove(arguments.worker_id)
        print(f"removed {arguments.worker_id}", file=out)
        return 0
    return _list(keys, out, err)


def _token(token: SharedToken, new: bool, out: TextIO, err: TextIO) -> int:
    if not token.path.exists():
        raise ValidationError(
            "no_worker_token",
            f"There is no {token.path} yet: the gateway makes it when it starts the first time",
        )
    if new:
        token.renew()
        print(
            "info: this is a new token. Set up each worker again with it (KHAI_WORKER_TOKEN). A worker that is"
            " connected now stays connected; restart the gateway to end its connection",
            file=err,
        )
    print(token.read(), file=out)
    return 0


def _add(keys: WorkerKeys, worker_id: str, out: TextIO, err: TextIO) -> int:
    key = keys.add(worker_id)
    print(
        f"info: this is the key of worker {worker_id}, and it is shown only now. Set that worker up with it"
        f" (KHAI_WORKER_TOKEN) and with KHAI_WORKER_ID={worker_id}",
        file=err,
    )
    print(key, file=out)
    return 0


def _list(keys: WorkerKeys, out: TextIO, err: TextIO) -> int:
    workers = keys.workers()
    if not workers:
        print("no worker has a key of its own", file=err)
    for worker_id, worker in workers.items():
        target = (
            "never connected"
            if worker.target is None
            else f"target {worker.target_id}  user {worker.user_id}  workspace {worker.workspace_id}"
        )
        print(f"{worker_id}  added {worker.added_at}  {target}", file=out)
    return 0
