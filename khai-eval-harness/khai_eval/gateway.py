# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One KHAI for one trial: a gateway and its GPU worker, with their own work folder, database and ports."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from khai_eval.client import Client
from khai_eval.errors import InfraError
from khai_eval.schema import Khai

STOP_SECONDS = 30
REGISTERED = b"Registered with host"  # the worker's log line once the gateway has accepted it


class Gateway:
    """``with Gateway(...) as gateway:`` starts KHAI on a clean state and stops it at the end."""

    def __init__(self, khai: Khai, folder: Path, extra: Mapping[str, str], start_seconds: float) -> None:
        folder = folder.absolute()
        self.work, self.database = folder / "khai-work", folder / "state" / "khai.db"
        self.log, self.worker_log = folder / "gateway.log", folder / "worker.log"
        self._worker_folder = folder / "worker"
        self._khai, self._extra, self._start_seconds = khai, extra, start_seconds
        self._processes: list[subprocess.Popen] = []
        self.client: Client

    @property
    def running(self) -> bool:
        """Both are: without its worker KHAI cannot run a job."""
        return len(self._processes) == 2 and all(process.poll() is None for process in self._processes)

    def __enter__(self) -> Gateway:
        self.work.mkdir(parents=True)
        self.database.parent.mkdir(parents=True)
        site = self._site()
        (self.work / "site.json").write_text(json.dumps(site, indent=2), encoding="utf-8")
        port, worker_port = _free_ports(2)
        config = self._worker_config(site, worker_port)
        self.client = Client(port)
        shell = self._shell()
        try:
            self._start(self._khai.command, self._environment(shell, port, worker_port), self.log)
            self._wait("KHAI", self.log, self.client.ready)
            self._start([*self._khai.worker, "--config", str(config)],
                        {**shell, "KHAI_WORK_DIR": str(self.work)}, self.worker_log)
            self._wait("KHAI's GPU worker", self.worker_log, lambda: REGISTERED in self.worker_log.read_bytes())
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self._stop()

    def _site(self) -> dict[str, Any]:
        site: dict[str, Any] = {"data_gear": {"execution": {"container_user": f"{os.getuid()}:{os.getgid()}"}}}
        if self._khai.site_file:
            try:
                site = json.loads(Path(self._khai.site_file).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise InfraError(f"khai.site_file cannot be read: {error}") from None
        stores = site.setdefault("stores", {})
        for name in ("data", "models"):
            stores.setdefault(name, {"backend": "local", "root": name})
            if name in self._khai.stores:
                stores[name] = {"backend": "local", "root": self._khai.stores[name]}
        return site

    def _worker_config(self, site: dict[str, Any], port: int) -> Path:
        """The worker's settings (KHAI's worker.json, version 2). Containers may mount the trial's work folder and
        the stores, nothing else. Its own target id keeps it apart from a KHAI worker installed on this machine."""
        roots = [self.work]
        for name in ("data", "models"):
            root = self.work / site["stores"][name]["root"]
            if root.is_relative_to(self.work):
                root.mkdir(parents=True, exist_ok=True)
            else:
                roots.append(root)
        name = f"khai-eval-{port}"
        path = self._worker_folder / "worker.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "schema_version": 2,
            "scope": {"schema_version": 1, "user_id": "dummy-user", "workspace_id": "default"},
            "worker_id": name, "target_id": name, "state_dir": str(self._worker_folder / "state"),
            "docker_endpoint": "unix:///var/run/docker.sock",
            "allowed_mount_roots": [str(root) for root in roots], "data_dir": str(self.work),
            "host": "127.0.0.1", "host_port": port,
        }, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _shell() -> dict[str, str]:
        """This process's environment without its own KHAI settings, which would change the trial, and without the
        harness's (``EVAL_``), which say where the hidden test is."""
        return {name: value for name, value in os.environ.items() if not name.startswith(("KHAI_", "EVAL_"))}

    def _environment(self, shell: dict[str, str], port: int, worker_port: int) -> dict[str, str]:
        env_file = Path(self._khai.env_file).absolute() if self._khai.env_file else Path(os.devnull)
        if self._khai.env_file and not env_file.is_file():
            raise InfraError(f"khai.env_file {env_file} is not a file")
        return {
            **shell, **self._khai.env, **self._extra,
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_WORK_DIR": str(self.work), "KHAI_DATABASE_PATH": str(self.database),
            "KHAI_GATEWAY_PORT": str(port), "KHAI_WORKER_LISTENER_PORT": str(worker_port),
            "KHAI_WORKER_LISTENER_ADDRESS": "127.0.0.1",  # the channel has no password: this machine only
        }

    def _start(self, command: list[str], environment: dict[str, str], log: Path) -> None:
        try:
            with open(log, "wb") as stream:
                self._processes.append(subprocess.Popen(
                    command, cwd=self._khai.checkout, env=environment, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                ))
        except OSError as error:
            raise InfraError(f"KHAI cannot be started: {error}") from None

    def _wait(self, what: str, log: Path, ready: Callable[[], bool]) -> None:
        """Until the process started last is ready."""
        deadline = time.monotonic() + self._start_seconds
        while time.monotonic() < deadline:
            if self._processes[-1].poll() is not None:
                raise InfraError(f"{what} stopped while starting (exit {self._processes[-1].returncode}); see {log}")
            if ready():
                return
            time.sleep(0.2)
        raise InfraError(f"{what} was not ready in {self._start_seconds:g} s; see {log}")

    def _stop(self) -> None:
        """Ask the worker, then the gateway, to stop, then end what is left of the process groups started here."""
        while self._processes:
            process = self._processes.pop()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # nothing is left
                pass
            process.wait()


def _free_ports(count: int) -> list[int]:
    held = [socket.socket() for _ in range(count)]
    try:
        for item in held:
            item.bind(("127.0.0.1", 0))
        return [item.getsockname()[1] for item in held]
    finally:
        for item in held:
            item.close()
