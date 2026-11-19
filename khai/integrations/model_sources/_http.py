# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the HTTP model sources share: error mapping and streamed downloads (``httpx``, the apps extra)."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from khai.core.errors import ProviderError
from khai.integrations.model_sources.base import (
    SOURCE_AUTH,
    SOURCE_KEY_MISSING,
    SOURCE_NOT_FOUND,
    SOURCE_UNAVAILABLE,
)

TIMEOUT_SECONDS = 60.0
CHUNK_BYTES = 1 << 20


def key_missing(uri: str, reason: str, variable: str) -> ProviderError:
    """``source_key_missing``: ``reason`` (why downloading ``uri`` needs a key), and the gateway's
    ``variable`` for it is unset or empty. Names the variable, never a value."""
    message = f"{reason}, and {variable} is not set: set it in the gateway's .env and recreate the gateway"
    return ProviderError(SOURCE_KEY_MISSING, message, {"uri": uri, "variable": variable})


def checked(response: Any, uri: str) -> Any:
    """``response`` if it succeeded, else its source error (no body or header quoted: secrets)."""
    status = response.status_code
    if status < 400:
        return response
    if status in (401, 403):
        raise ProviderError(SOURCE_AUTH, f"The source refused access to {uri} (HTTP {status})", {"uri": uri})
    if status == 404:
        raise ProviderError(SOURCE_NOT_FOUND, f"The source has no {uri}", {"uri": uri})
    raise ProviderError(SOURCE_UNAVAILABLE, f"The source failed for {uri} (HTTP {status})", {"uri": uri})


def unavailable(uri: str, error: Exception) -> ProviderError:
    """A transport failure as ``source_unavailable`` (its type only: messages may name hosts)."""
    message = f"Could not reach the source of {uri} ({type(error).__name__})"
    return ProviderError(SOURCE_UNAVAILABLE, message, {"uri": uri})


class HttpSource:
    """An HTTP source's ``httpx.Client`` (made on first use unless given) and JSON GET."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=TIMEOUT_SECONDS)
        return self._client

    def _get_json(self, url: str, uri: str, **options: Any) -> Any:
        import httpx

        try:
            response = self._http().get(url, **options)
        except httpx.HTTPError as error:
            raise unavailable(uri, error) from None
        return checked(response, uri).json()


def stream_to(
    client: Any,
    url: str,
    request: tuple[str, Mapping[str, str]],
    destination: Path,
    progress: Callable[[int], None],
) -> None:
    """Stream ``url`` into ``destination``; ``request`` is the URI (for errors) and its headers."""
    import httpx

    uri, headers = request
    try:
        with client.stream("GET", url, headers=dict(headers), follow_redirects=True) as response:
            checked(response, uri)
            with destination.open("wb") as out:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    out.write(chunk)
                    progress(len(chunk))
    except httpx.HTTPError as error:
        raise unavailable(uri, error) from None
