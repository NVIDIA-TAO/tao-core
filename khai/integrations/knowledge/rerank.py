# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An optional cross-encoder reranker behind an HTTPS ranking endpoint (the NVIDIA NIM ranking API shape).

Request ``{"model", "query": {"text"}, "passages": [{"text"}], "truncate": "END"}``; response
``{"rankings": [{"index", "logit"}]}``. The knowledge provider fuses keyword and vector candidates as before
and
lets the reranker order them; it is off unless configured, and a site keeps it only when its evaluation
(``khai knowledge evaluate``) improves. The API key is read from the named environment variable per call.
"""

import asyncio
import math
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from khai.core.errors import ProviderError, ValidationError

MAX_PASSAGE_CHARS = 8192


@dataclass(frozen=True, kw_only=True)
class EndpointRerankerConfig:
    """The ranking endpoint's full URL, the model and the credential's environment variable."""

    url: str
    model: str
    api_key_env_var: str | None = None
    timeout_seconds: float = 30.0
    truncate: str = "END"

    def __post_init__(self) -> None:
        try:
            parts = urlsplit(self.url)
        except ValueError:
            parts = None
        if parts is None or parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValidationError(
                "invalid_rerank_endpoint", "The reranker needs an https URL without credentials"
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("invalid_rerank_endpoint", "The reranker model is required")
        if self.api_key_env_var is not None and not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var
        ):
            raise ValidationError("invalid_rerank_endpoint", "Invalid credential environment reference")
        if not 0 < self.timeout_seconds < 3600:
            raise ValidationError("invalid_rerank_endpoint", "The reranker timeout must be positive")


class EndpointReranker:
    """``rerank(query, passages)`` → the passages' indices, best first."""

    def __init__(self, config: EndpointRerankerConfig, client: Any = None) -> None:
        self.config, self._client = config, client

    async def rerank(self, query: str, passages: list[str]) -> tuple[int, ...]:
        if not passages:
            return ()
        import httpx

        headers = {"Accept": "application/json"}
        if self.config.api_key_env_var:
            key = os.environ.get(self.config.api_key_env_var)
            if not key:
                raise ProviderError("credential_unavailable", "Reranker credential is unavailable")
            headers["Authorization"] = "Bearer " + key
        payload = {
            "model": self.config.model,
            "query": {"text": query},
            "passages": [{"text": text[:MAX_PASSAGE_CHARS]} for text in passages],
            "truncate": self.config.truncate,
        }
        try:
            if self._client is not None:
                response = await asyncio.wait_for(
                    self._client.post(self.config.url, json=payload, headers=headers),
                    self.config.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
                    response = await asyncio.wait_for(
                        client.post(self.config.url, json=payload, headers=headers),
                        self.config.timeout_seconds,
                    )
        except (httpx.HTTPError, asyncio.TimeoutError):
            raise ProviderError(
                "retrieval_unavailable", "Reranker transport unavailable", retryable=True
            ) from None
        if response.status_code != 200:
            raise ProviderError(
                "retrieval_unavailable",
                "The reranker rejected the request",
                {"status_code": response.status_code},
                retryable=response.status_code in (408, 429) or response.status_code >= 500,
            )
        try:
            rankings = response.json()["rankings"]
            order = []
            if any(not math.isfinite(float(row["logit"])) for row in rankings):
                raise ValueError("logit")
            for item in sorted(rankings, key=lambda row: -float(row["logit"])):
                index = item["index"]
                if type(index) is not int or not 0 <= index < len(passages) or index in order:
                    raise ValueError("index")
                order.append(index)
        except (KeyError, TypeError, ValueError):
            raise ProviderError("invalid_rerank_response", "Invalid reranker response") from None
        return tuple(order)
