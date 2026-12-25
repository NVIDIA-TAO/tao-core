# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The login of workers at the gateway.

A worker gives a token in the HTTP request that opens its connection (``LOGIN_HEADER``). The gateway answers a
peer without the right one with status 401, so such a peer cannot send a single message.

``SharedToken`` is the token of a site on a trusted network: all its workers have the same one, and it travels
as plain text.
"""

import hmac
import os
import secrets
import tempfile
from pathlib import Path
from typing import Protocol

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.workers.settings import SettingsError, login_token

LOGIN_HEADER = "Authorization"
LOGIN_SCHEME = "Bearer"
_NEW_TOKEN_BYTES = 32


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


class WorkerLogins(Protocol):
    """Decides which workers may connect."""

    def load(self) -> None:
        """Read again which logins are valid (from a file, so call it off the event loop). ``KhaiError`` when
        that fails; the logins known before then stay valid."""
        ...

    def accepts(self, token: str) -> bool:
        """Whether a worker that gives ``token`` may connect, as of the last ``load``."""
        ...


class SharedToken:
    """The one token that all workers of a site log in with, in the gateway's own file ``path``.

    Another process can change the file (``khai worker token --new``): ``load`` reads it again. Workers that
    are connected then stay connected; they need the new token at their next login."""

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
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor, newer = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}-")
            try:
                with os.fdopen(descriptor, "w", encoding="ascii") as stream:
                    stream.write(token + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(newer, self.path)
            finally:
                Path(newer).unlink(missing_ok=True)
        except OSError:
            raise self._not_written() from None
        return token

    def read(self) -> str:
        """The token that is in the file now."""
        return read_token(self.path)

    def load(self) -> None:
        self._token = self.read()

    def accepts(self, token: str) -> bool:
        return self._token is not None and token.isascii() and hmac.compare_digest(self._token, token)

    def _not_written(self) -> ProviderError:
        return ProviderError(
            "worker_token_unavailable",
            f"Cannot write {self.path}, the file with the login token of workers",
        )


__all__ = ["LOGIN_HEADER", "LOGIN_SCHEME", "SharedToken", "WorkerLogins", "read_token"]
