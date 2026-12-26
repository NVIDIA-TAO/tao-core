# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The login of workers at the gateway.

A worker gives a token in the HTTP request that opens its connection (``LOGIN_HEADER``). The gateway answers a
peer without a right one with status 401, so such a peer cannot send a single message.

- ``SharedToken``, for a trusted network: all workers of the site have the same token, and it travels as plain
  text.
- ``WorkerKeys``, for the encrypted channel (``tls``): each worker has a key of its own.
"""

import fcntl
import hashlib
import hmac
import json
import os
import secrets
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, StrictStr, StringConstraints
from pydantic import ValidationError as DocumentError

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import (
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.compute.workers.settings import (
    WORKER_KEY_PREFIX,
    SettingsError,
    identity,
    login_token,
)

LOGIN_HEADER = "Authorization"
LOGIN_SCHEME = "Bearer"
_NEW_TOKEN_BYTES = 32
_KEYS_VERSION = 1


def read_token(path: Path) -> str:
    """The token in the file ``path``. The errors name the file and never quote what is in it."""
    try:
        return login_token(path.read_text(encoding="ascii"))
    except (OSError, UnicodeError):
        raise ProviderError(
            "worker_token_unavailable", f"Cannot read {path}, the file with the login token of workers"
        ) from None
    except SettingsError as error:
        raise ValidationError("invalid_worker_token", f"{path}: {error}") from None


def _replace(path: Path, text: str) -> None:
    """Put a new file with ``text`` in place of the one before, readable only by this account."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, newer = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(newer, path)
    finally:
        Path(newer).unlink(missing_ok=True)


@dataclass(frozen=True, kw_only=True)
class WorkerLogin:
    """What a valid token stands for: the worker ``worker_id``, or any worker of the site when it is None."""

    worker_id: str | None = None
    key_sha256: str | None = None


class WorkerLogins(Protocol):
    """Decides which workers may connect."""

    advice: str  # for the gateway's log: how a worker gets its login

    def load(self) -> None:
        """Read again which logins are valid (from a file, so call it off the event loop). ``KhaiError`` when
        that fails; the logins known before then stay valid."""
        ...

    def login(self, token: str) -> WorkerLogin | None:
        """What ``token`` stands for, as of the last ``load``; None when nobody may connect with it."""
        ...

    def valid(self, login: WorkerLogin) -> bool:
        """Whether a worker that logged in with ``login`` may stay connected, as of the last ``load``."""
        ...

    def register(self, login: WorkerLogin, registration: WorkerRegistration) -> None:
        """Refuse, with a ``KhaiError``, a worker that registers as another one than its login stands for. It
        works on a file: call it off the event loop."""
        ...


class SharedToken:
    """The one token that all workers of a site log in with, in the gateway's own file ``path``.

    Another process can change the file (``khai worker token --new``): ``load`` reads it again. Workers that
    are connected then stay connected; they need the new token at their next login."""

    advice = "A worker gets the token that 'khai worker token' prints when it is set up (KHAI_WORKER_TOKEN)"

    def __init__(self, path: Path) -> None:
        self.path = path
        self._token: str | None = None  # none is valid before the first load

    def ensure(self) -> bool:
        """Make a token when the site has none yet, else check the one it has and keep other accounts from
        reading it. Whether the token is new."""
        try:
            made = not self.path.exists()
            if not made and self.path.stat().st_mode & 0o077:
                self.path.chmod(0o600)
        except OSError:
            raise self._not_written() from None
        if made:
            self.renew()
        self.load()
        return made

    def renew(self) -> str:
        """Put a new token in place of the one before; the new one."""
        token = secrets.token_urlsafe(_NEW_TOKEN_BYTES)
        try:
            _replace(self.path, token + "\n")
        except OSError:
            raise self._not_written() from None
        return token

    def read(self) -> str:
        """The token that is in the file now."""
        return read_token(self.path)

    def load(self) -> None:
        self._token = self.read()

    def login(self, token: str) -> WorkerLogin | None:
        known = self._token is not None and token.isascii() and hmac.compare_digest(self._token, token)
        return WorkerLogin() if known else None

    def valid(self, login: WorkerLogin) -> bool:
        return True

    def register(self, login: WorkerLogin, registration: WorkerRegistration) -> None:
        """Every worker has the same token, so it says nothing about which one this is."""

    def _not_written(self) -> ProviderError:
        return ProviderError(
            "worker_token_unavailable",
            f"Cannot write {self.path}, the file with the login token of workers",
        )


class KnownWorker(BaseModel):
    """A worker that has a key of its own: the key's digest, and the scope and target ID that the worker gave
    at its first registration (None before that)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key_sha256: Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    added_at: StrictStr
    user_id: StrictStr | None = None
    workspace_id: StrictStr | None = None
    target_id: StrictStr | None = None

    @property
    def target(self) -> tuple[str, str, str] | None:
        """What a Job names its worker by."""
        named = (self.user_id, self.workspace_id, self.target_id)
        return None if None in named else named


class _KeysFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = _KEYS_VERSION
    workers: dict[StrictStr, KnownWorker] = {}


class WorkerKeys:
    """The keys of the workers of a site, one for each, in the gateway's own file ``path``.

    The file holds a digest of each key, not the key. A key stands for one worker ID. The first registration
    with it also fixes the worker's scope and target ID. A Job names its worker by those, so no worker can
    take the place of another one, also while that one is away.

    ``khai worker add`` and ``khai worker remove`` change the file from another process: ``load`` reads it
    again. A worker without a key any more does not stay connected.
    """

    advice = (
        "A worker gets a key of its own when it is set up: 'khai worker add <worker ID>' prints it"
        " (KHAI_WORKER_TOKEN)"
    )

    def __init__(self, path: Path) -> None:
        self.path = path
        self._loaded: dict[str, str] = {}  # the worker's ID by the digest of its key

    def add(self, worker_id: str) -> str:
        """A new worker; its key, which is saved nowhere."""
        try:
            worker_id = identity(worker_id, "A worker ID")
        except SettingsError as error:
            raise ValidationError("invalid_worker_id", str(error)) from None
        key = WORKER_KEY_PREFIX + secrets.token_urlsafe(_NEW_TOKEN_BYTES)
        with self._changing() as workers:
            if worker_id in workers:
                raise ConflictError(
                    "worker_exists",
                    f"Worker {worker_id} has a key already. For a new one, remove the worker first:"
                    f" khai worker remove {worker_id}",
                )
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            workers[worker_id] = KnownWorker(key_sha256=_digest(key), added_at=now)
        return key

    def remove(self, worker_id: str) -> None:
        """Forget a worker: its key is no longer valid."""
        with self._changing() as workers:
            if workers.pop(worker_id, None) is None:
                raise NotFoundError(
                    "unknown_worker", f"No worker has the ID {worker_id}: see khai worker list"
                )

    def workers(self) -> dict[str, KnownWorker]:
        """The workers in the file, by their ID."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:  # no worker has a key yet
            return {}
        except (OSError, UnicodeError):
            raise self._unavailable("read") from None
        damaged = ValidationError(
            "invalid_worker_keys", f"{self.path}, the file with the keys of workers, is damaged"
        )
        try:
            document = json.loads(text)
        except (ValueError, RecursionError):
            raise damaged from None
        version = document.get("schema_version") if type(document) is dict else None
        if type(version) is int and version > _KEYS_VERSION:
            raise SchemaVersionError(
                "unsupported_schema_version", f"{self.path} was written by a newer KHAI (version {version})"
            )
        try:
            return dict(_KeysFile.model_validate(document).workers)
        except DocumentError:
            raise damaged from None

    def load(self) -> None:
        self._loaded = {worker.key_sha256: worker_id for worker_id, worker in self.workers().items()}

    def login(self, token: str) -> WorkerLogin | None:
        digest = _digest(token)
        worker_id = self._loaded.get(digest)
        return None if worker_id is None else WorkerLogin(worker_id=worker_id, key_sha256=digest)

    def valid(self, login: WorkerLogin) -> bool:
        return login.key_sha256 is not None and self._loaded.get(login.key_sha256) == login.worker_id

    def register(self, login: WorkerLogin, registration: WorkerRegistration) -> None:
        scope = registration.scope
        target = (scope.user_id, scope.workspace_id, registration.target_id)
        with self._changing() as workers:
            known = workers.get(login.worker_id)
            if known is None or known.key_sha256 != login.key_sha256:
                raise ValidationError(
                    "worker_key_removed", f"The key of worker {login.worker_id} was removed"
                )
            if registration.worker_id != login.worker_id:
                raise ValidationError(
                    "worker_key_mismatch",
                    f"It has the key of worker {login.worker_id}. Set it up with that KHAI_WORKER_ID, or"
                    " with a key of its own",
                )
            if known.target == target:
                return
            if known.target is not None:
                raise ValidationError(
                    "worker_target_changed",
                    f"It registered first with the target ID {known.target_id}, user {known.user_id} and"
                    f" workspace {known.workspace_id}. Set it up with these again, or remove the worker and"
                    " add it as a new one",
                )
            for other, one in workers.items():
                if one.target == target:
                    raise ConflictError(
                        "worker_target_taken",
                        f"Its target ID {registration.target_id} belongs to worker {other}. Set it up with"
                        f" another KHAI_TARGET_ID, or remove worker {other}",
                    )
            workers[login.worker_id] = known.model_copy(
                update={"user_id": target[0], "workspace_id": target[1], "target_id": target[2]}
            )

    @contextmanager
    def _changing(self) -> Iterator[dict[str, KnownWorker]]:
        """The workers in the file, to change them there: they are saved at the end. Another process that
        wants to change them waits meanwhile."""
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock = os.open(
                self.path.with_name(f".{self.path.name}.lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
            )
        except OSError:
            raise self._unavailable("write") from None
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            before = self.workers()
            workers = dict(before)
            yield workers
            if workers != before:
                document = _KeysFile(workers=workers).model_dump(mode="json", exclude_none=True)
                try:
                    _replace(self.path, json.dumps(document, indent=2) + "\n")
                except OSError:
                    raise self._unavailable("write") from None
        finally:
            os.close(lock)

    def _unavailable(self, action: str) -> ProviderError:
        return ProviderError(
            "worker_keys_unavailable", f"Cannot {action} {self.path}, the file with the keys of workers"
        )


def _digest(key: str) -> str:
    """What is kept of a key. A key is long and random, so its plain digest does not give it away."""
    return hashlib.sha256(key.encode("utf-8", "surrogateescape")).hexdigest()


__all__ = [
    "LOGIN_HEADER",
    "LOGIN_SCHEME",
    "KnownWorker",
    "SharedToken",
    "WorkerKeys",
    "WorkerLogin",
    "WorkerLogins",
    "read_token",
]
