# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NGC model versions (``ngc://<org>/[<team>/]<model>:<version>``) over the NGC REST API.

A version never changes, so it is its own pin. The API key is the gateway's ``NGC_API_KEY``
(``API_KEY_ENV``), never logged: a personal key (``nvapi-...``) is sent as the bearer token itself; a
legacy API key is first exchanged for a bearer token per org, and either is used on the org's routes
(``/v2/org/<org>/...``), which answer 401 without a key, public models included. Without a key the
public catalog's routes (``/v2/models/<org>/...``) are used with no header: a public model (such as
TAO PeopleNet) downloads, and any other is refused there (401, 403, or 404 for a model that is not
public), which is ``source_key_missing``. Limits: only the first page of a file listing is read.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote

from khai.core.errors import ProviderError
from khai.integrations.model_sources._http import HttpSource, key_missing, stream_to
from khai.integrations.model_sources.base import (
    SOURCE_AUTH,
    SOURCE_NOT_FOUND,
    Release,
    ReleaseFile,
    SourceName,
)

API_URL = "https://api.ngc.nvidia.com"
PERSONAL_KEY_PREFIX = "nvapi-"  # personal keys authenticate the API directly; legacy keys need a token
AUTH_URL = "https://authn.nvidia.com/token"
API_KEY_ENV = "NGC_API_KEY"  # the gateway's environment variable holding the API key


class NgcSource(HttpSource):
    """``ModelSource`` for ``ngc://``, with the API key in ``API_KEY_ENV``."""

    def __init__(self, *, api_url: str = API_URL, auth_url: str = AUTH_URL, client: Any = None) -> None:
        super().__init__(client)
        self._api, self._auth = api_url.rstrip("/"), auth_url
        self._tokens: dict[str, str] = {}
        self._last_key = None
        self._token_lock = Lock()

    def resolve(self, uri: str) -> Release:
        url, headers, version = self._route(uri)
        with self._keyless(uri, headers):
            listing = self._get_json(url, uri, headers=headers)
        entries = listing.get("modelFiles") or []
        files = (
            ReleaseFile(e["path"], e.get("sizeInBytes")) for e in entries if isinstance(e.get("path"), str)
        )
        return Release(uri, version, tuple(files))

    def fetch(
        self, release: Release, file: ReleaseFile, destination: Path, progress: Callable[[int], None]
    ) -> None:
        url, headers, _ = self._route(release.uri)
        request = (release.uri, headers)
        with self._keyless(release.uri, headers):
            stream_to(self._http(), f"{url}/{quote(file.path)}", request, destination, progress)

    def _route(self, uri: str) -> tuple[str, dict[str, str], str]:
        """The files URL of an ``ngc://`` URI's version, the headers its requests carry and the version:
        with a key, the org's route and its bearer token; without one, the public catalog's route and none."""
        source = SourceName.parse(uri)
        org, *team, model = source.name.split("/")
        version = f"versions/{quote(source.version)}/files"
        key = os.environ.get(API_KEY_ENV)
        if not key:
            return f"{self._api}/v2/models/{source.name}/{version}", {}, source.version
        scope = f"/v2/org/{org}" + (f"/team/{team[0]}" if team else "")
        return f"{self._api}{scope}/models/{model}/{version}", self._headers(org, uri, key), source.version

    @staticmethod
    @contextmanager
    def _keyless(uri: str, headers: dict[str, str]) -> Iterator[None]:
        """Without a key (no header), the public catalog refusing ``uri`` is ``source_key_missing``."""
        try:
            yield
        except ProviderError as error:
            if headers or error.code not in (SOURCE_AUTH, SOURCE_NOT_FOUND):
                raise
            reason = f"NGC has no public {uri}: downloading it needs an NGC API key"
            raise key_missing(uri, reason, API_KEY_ENV) from None

    def _headers(self, org: str, uri: str, key: str) -> dict[str, str]:
        if key.startswith(PERSONAL_KEY_PREFIX):
            return {"Authorization": f"Bearer {key}"}
        with self._token_lock:
            if key != self._last_key:
                self._tokens.clear()
                self._last_key = key
            if org not in self._tokens:
                params = {"service": "ngc", "scope": f"group/ngc:{org}"}
                token = self._get_json(self._auth, uri, params=params, auth=("$oauthtoken", key)).get("token")
                if not isinstance(token, str) or not token:
                    raise ProviderError(SOURCE_AUTH, f"NGC returned no token for org {org}", {"uri": uri})
                self._tokens[org] = token
            return {"Authorization": f"Bearer {self._tokens[org]}"}
