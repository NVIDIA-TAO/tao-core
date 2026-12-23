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
    command = "/hugging_face" if variable == "HF_TOKEN" else "/ngc_api"
    message = f"{reason}. Set {variable} with {command} in the KHAI CLI."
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
    """A transport failure as ``source_unavailable``: its type in the message (the exception's own
    message may quote a URL), and in its details the host of the request that failed (``host``: a
    download's redirect target when that is where it failed) and what to check (``remediation``)."""
    message = f"Could not reach the source of {uri} ({type(error).__name__})"
    details: dict[str, Any] = {"uri": uri}
    host = _failed_host(error)
    if host is not None:
        details["host"] = host
        details["remediation"] = (
            f"Check that the gateway can reach {host}: under OpenShell, the sandbox policy's model_sources"
            " rule must list it"
        )
    return ProviderError(SOURCE_UNAVAILABLE, message, details)


def _failed_host(error: Exception) -> str | None:
    """The host of the request an ``httpx`` error is about, when it carries one."""
    try:
        request = error.request  # type: ignore[attr-defined]  # httpx raises RuntimeError when unset
    except (AttributeError, RuntimeError):
        return None
    host = getattr(getattr(request, "url", None), "host", None)
    return host if isinstance(host, str) and host else None


class HttpSource:
    """An HTTP source's ``httpx.Client`` (made on first use unless given) and JSON GET."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    def _http(self) -> Any:
        if self._client is None:
            import httpx  # optional: apps

            self._client = httpx.Client(timeout=TIMEOUT_SECONDS)
        return self._client

    def _get_json(self, url: str, uri: str, **options: Any) -> Any:
        import httpx  # optional: apps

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
    import httpx  # optional: apps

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
