# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NGC model versions (``ngc://<org>/[<team>/]<model>:<version>``) over the NGC REST API.

A version never changes, so it is its own pin. The API key is the gateway's ``NGC_API_KEY``
(``API_KEY_ENV``), never logged: a personal key (``nvapi-...``) is sent as the bearer token itself; a
legacy API key is first exchanged for a bearer token per org. The NGC API answers 401 without a key,
public models included, so a download without one fails with ``source_key_missing`` before any request.
Limits: only the first page of a file listing is read.
"""

import os
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote

from khai.core.errors import ProviderError
from khai.integrations.model_sources._http import HttpSource, key_missing, stream_to
from khai.integrations.model_sources.base import SOURCE_AUTH, Release, ReleaseFile, SourceName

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
        url, org, version = self._files_url(uri)
        listing = self._get_json(url, uri, headers=self._headers(org, uri))
        entries = listing.get("modelFiles") or []
        files = (
            ReleaseFile(e["path"], e.get("sizeInBytes")) for e in entries if isinstance(e.get("path"), str)
        )
        return Release(uri, version, tuple(files))

    def fetch(
        self, release: Release, file: ReleaseFile, destination: Path, progress: Callable[[int], None]
    ) -> None:
        url, org, _ = self._files_url(release.uri)
        headers = self._headers(org, release.uri)
        stream_to(self._http(), f"{url}/{quote(file.path)}", (release.uri, headers), destination, progress)

    def _files_url(self, uri: str) -> tuple[str, str, str]:
        """The files URL of an ``ngc://`` URI's version, its org and version."""
        source = SourceName.parse(uri)
        org, *team, model = source.name.split("/")
        scope = f"/v2/org/{org}" + (f"/team/{team[0]}" if team else "")
        return (
            f"{self._api}{scope}/models/{model}/versions/{quote(source.version)}/files",
            org,
            source.version,
        )

    def _headers(self, org: str, uri: str) -> dict[str, str]:
        key = os.environ.get(API_KEY_ENV)
        if not key:
            raise key_missing(uri, f"Downloading {uri} needs an NGC API key", API_KEY_ENV)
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
