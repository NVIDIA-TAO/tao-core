# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One KHAI gateway process with its own work folder, database and ports, for one trial."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

from khai_eval.client import Client
from khai_eval.errors import InfraError
from khai_eval.schema import Khai

STOP_SECONDS = 30


class Gateway:
    """``with Gateway(...) as gateway:`` starts KHAI on a clean state and stops it at the end."""

    def __init__(self, khai: Khai, folder: Path, extra: Mapping[str, str], start_seconds: float) -> None:
        folder = folder.absolute()
        self.work, self.database = folder / "khai-work", folder / "state" / "khai.db"
        self.log = folder / "gateway.log"
        self._khai, self._extra, self._start_seconds = khai, extra, start_seconds
        self._process: subprocess.Popen | None = None
        self.client: Client

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def __enter__(self) -> Gateway:
        self.work.mkdir(parents=True)
        self.database.parent.mkdir(parents=True)
        (self.work / "site.json").write_text(self._site(), encoding="utf-8")
        port, worker_port = _free_ports(2)
        self.client = Client(port)
        environment = self._environment(port, worker_port)
        try:
            with open(self.log, "wb") as log:
                self._process = subprocess.Popen(
                    self._khai.command, cwd=self._khai.checkout, env=environment, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
        except OSError as error:
            raise InfraError(f"KHAI cannot be started: {error}") from None
        try:
            self._wait_ready()
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self._stop()

    def _site(self) -> str:
        if self._khai.site_file:
            try:
                return Path(self._khai.site_file).read_text(encoding="utf-8")
            except OSError as error:
                raise InfraError(f"khai.site_file cannot be read: {error}") from None
        return json.dumps({
            "stores": {name: {"backend": "local", "root": name} for name in ("data", "models")},
            "data_gear": {"execution": {"container_user": f"{os.getuid()}:{os.getgid()}"}},
        }, indent=2)

    def _environment(self, port: int, worker_port: int) -> dict[str, str]:
        """This process's environment without its own KHAI settings, which would change the trial, and without the
        harness's (``EVAL_``), which say where the hidden test is."""
        inherited = {name: value for name, value in os.environ.items() if not name.startswith(("KHAI_", "EVAL_"))}
        env_file = Path(self._khai.env_file).absolute() if self._khai.env_file else Path(os.devnull)
        if self._khai.env_file and not env_file.is_file():
            raise InfraError(f"khai.env_file {env_file} is not a file")
        return {
            **inherited, **self._khai.env, **self._extra,
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_WORK_DIR": str(self.work), "KHAI_DATABASE_PATH": str(self.database),
            "KHAI_GATEWAY_PORT": str(port), "KHAI_WORKER_LISTENER_PORT": str(worker_port),
        }

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self._start_seconds
        while time.monotonic() < deadline:
            if not self.running:
                raise InfraError(f"KHAI stopped while starting (exit {self._process.returncode}); see {self.log}")
            if self.client.ready():
                return
            time.sleep(0.2)
        raise InfraError(f"KHAI was not ready in {self._start_seconds:g} s; see {self.log}")

    def _stop(self) -> None:
        """Ask the gateway to stop, then end what is left of the process group this harness started."""
        if self._process is None:
            return
        if self.running:
            self._process.terminate()
            try:
                self._process.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(self._process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # nothing is left
            pass
        self._process.wait()


def _free_ports(count: int) -> list[int]:
    held = [socket.socket() for _ in range(count)]
    try:
        for item in held:
            item.bind(("127.0.0.1", 0))
        return [item.getsockname()[1] for item in held]
    finally:
        for item in held:
            item.close()
