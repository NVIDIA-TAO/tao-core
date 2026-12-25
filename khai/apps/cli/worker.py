# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker``: the login of the site's GPU workers. It works on the gateway's own files, so it runs on the
gateway's machine, as the account that the gateway runs as."""

import argparse
from collections.abc import Mapping
from typing import TextIO

from khai.core.errors import ValidationError
from khai.integrations.compute.logins import SharedToken

from khai.apps.config.dotenv import load_settings_file
from khai.apps.config.worker_listener import worker_token_file


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add the commands of ``khai worker``."""
    commands = groups.add_parser(
        "worker", help="the login of GPU workers (on the gateway's machine)"
    ).add_subparsers(dest="command", required=True)
    token = commands.add_parser(
        "token", help="print the token that each GPU worker is set up with (KHAI_WORKER_TOKEN)"
    )
    token.add_argument(
        "--new",
        action="store_true",
        help="make a new token first, for instance when the old one leaked; set up each worker again with it",
    )


def run(arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO, err: TextIO) -> int:
    """Run one ``khai worker`` command. The token alone goes to ``out``, so a script can take it from there."""
    token = SharedToken(worker_token_file({**load_settings_file(environment), **environment}))
    if not token.path.exists():
        raise ValidationError(
            "no_worker_token",
            f"There is no {token.path} yet: the gateway makes it when it starts the first time",
        )
    if arguments.new:
        token.renew()
        print(
            "info: this is a new token. Set up each worker again with it (KHAI_WORKER_TOKEN). A worker that is"
            " connected now stays connected; restart the gateway to end its connection",
            file=err,
        )
    print(token.read(), file=out)
    return 0
