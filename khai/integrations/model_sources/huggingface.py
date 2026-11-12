# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face Hub repositories (``hf://<org>/<repo>@<revision>``), pinned to the revision's commit.

An optional token is read from the configured environment variable per request; never logged or in errors.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from khai.core.errors import ProviderError
from khai.integrations.model_sources._http import HttpSource, stream_to
from khai.integrations.model_sources.base import SOURCE_UNAVAILABLE, Release, ReleaseFile, SourceName

HUB_URL = "https://huggingface.co"


class HuggingFaceSource(HttpSource):
    """``ModelSource`` for ``hf://``; ``token_env`` names the token's variable (None: anonymous)."""

    def __init__(self, token_env: str | None = None, *, base_url: str = HUB_URL, client: Any = None) -> None:
        super().__init__(client)
        self._token_env, self._base = token_env, base_url.rstrip("/")

    def resolve(self, uri: str) -> Release:
        source = SourceName.parse(uri)
        url = f"{self._base}/api/models/{source.name}/revision/{quote(source.version, safe='')}"
        info = self._get_json(url, uri, params={"blobs": "true"}, headers=self._headers())
        commit = info.get("sha")
        if not isinstance(commit, str) or not commit:
            raise ProviderError(SOURCE_UNAVAILABLE, f"The Hub returned no commit for {uri}", {"uri": uri})
        siblings = info.get("siblings") or []
        files = (
            ReleaseFile(e["rfilename"], e.get("size"))
            for e in siblings
            if isinstance(e.get("rfilename"), str)
        )
        return Release(uri, commit, tuple(files))

    def fetch(
        self, release: Release, file: ReleaseFile, destination: Path, progress: Callable[[int], None]
    ) -> None:
        url = f"{self._base}/{SourceName.parse(release.uri).name}/resolve/{release.pinned}/{quote(file.path)}"
        stream_to(self._http(), url, (release.uri, self._headers()), destination, progress)

    def _headers(self) -> dict[str, str]:
        token = os.environ.get(self._token_env) if self._token_env else None
        return {"Authorization": f"Bearer {token}"} if token else {}
