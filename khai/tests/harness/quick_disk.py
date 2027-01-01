# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests that do not wait for the disk.

A test that runs a whole plan saves thousands of small changes, and each one waits until the disk has it, so
that a power cut loses nothing. A test needs that for none of its temporary files: what it stops is a process,
and the system keeps what a process has written. On a slow disk these waits take most of the time.
"""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock


@contextmanager
def no_disk_waits() -> Iterator[None]:
    """Within it, neither a file nor a new SQLite connection of this process waits for the disk."""
    connect = sqlite3.connect

    def quick(*args: Any, **options: Any) -> sqlite3.Connection:
        database = connect(*args, **options)
        database.execute("PRAGMA synchronous = OFF")
        return database

    with (
        mock.patch.object(sqlite3, "connect", quick),
        mock.patch.object(os, "fsync", lambda descriptor: None),
    ):
        yield
