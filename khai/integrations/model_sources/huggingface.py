# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face Hub repositories (``hf://<org>/<repo>@<revision>``), pinned to the revision's commit.

The optional token is the gateway's ``HF_TOKEN`` (``TOKEN_ENV``), read per request; never logged or in
errors. Public repositories need none. Without one, the Hub refuses a gated or private repository's files (and
answers a repository that does not exist the same way), which is ``source_key_missing``; a refusal of
the token given is ``source_auth``.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote

from khai.core.errors import ProviderError
from khai.integrations.model_sources._http import HttpSource, key_missing, stream_to
from khai.integrations.model_sources.base import (
    SOURCE_AUTH,
    SOURCE_UNAVAILABLE,
    Release,
    ReleaseFile,
    SourceName,
)

HUB_URL = "https://huggingface.co"
TOKEN_ENV = "HF_TOKEN"  # the gateway's environment variable holding the token (optional)
Result = TypeVar("Result")


class HuggingFaceSource(HttpSource):
    """``ModelSource`` for ``hf://``, with the token in ``TOKEN_ENV`` when it holds one (else anonymous)."""

    def __init__(self, *, base_url: str = HUB_URL, client: Any = None) -> None:
        super().__init__(client)
        self._base = base_url.rstrip("/")

    def resolve(self, uri: str) -> Release:
        source = SourceName.parse(uri)
        url = f"{self._base}/api/models/{source.name}/revision/{quote(source.version, safe='')}"
        info = self._authorized(
            uri, lambda headers: self._get_json(url, uri, params={"blobs": "true"}, headers=headers)
        )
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
        self._authorized(
            release.uri,
            lambda headers: stream_to(self._http(), url, (release.uri, headers), destination, progress),
        )

    def _authorized(self, uri: str, call: Callable[[dict[str, str]], Result]) -> Result:
        """``call(headers)`` with the token, when ``TOKEN_ENV`` holds one; a refusal without a token is
        ``source_key_missing``."""
        token = os.environ.get(TOKEN_ENV)
        try:
            return call({"Authorization": f"Bearer {token}"} if token else {})
        except ProviderError as error:
            if token or error.code != SOURCE_AUTH:
                raise
            reason = (
                f"Hugging Face refused {uri} without a token: the repository is gated or private, or does"
                " not exist"
            )
            raise key_missing(uri, reason, TOKEN_ENV) from None
