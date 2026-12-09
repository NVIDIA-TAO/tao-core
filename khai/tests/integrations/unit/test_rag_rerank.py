# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional endpoint reranker (NIM ranking API shape)."""

import asyncio
import json

import httpx
import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.knowledge.rerank import EndpointReranker, EndpointRerankerConfig


def rerank(response, passages=("a", "b", "c"), seen=None):
    def handle(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return response if isinstance(response, httpx.Response) else httpx.Response(200, json=response)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            reranker = EndpointReranker(
                EndpointRerankerConfig(url="https://rank.example/v1/ranking", model="rr"), client
            )
            return await reranker.rerank("q", list(passages))

    return asyncio.run(run())


def test_the_ranking_orders_passages_by_logit_and_sends_the_nim_shape():
    seen = []
    order = rerank(
        {"rankings": [{"index": 2, "logit": 3.0}, {"index": 0, "logit": 1.0}, {"index": 1, "logit": -2}]},
        seen=seen,
    )
    assert order == (2, 0, 1)
    assert seen == [
        {
            "model": "rr",
            "query": {"text": "q"},
            "passages": [{"text": "a"}, {"text": "b"}, {"text": "c"}],
            "truncate": "END",
        }
    ]


@pytest.mark.parametrize(
    "response",
    [
        {"rankings": [{"index": 5, "logit": 1.0}]},
        {"rankings": [{"index": 0, "logit": 1.0}, {"index": 0, "logit": 2.0}]},
        {"nothing": []},
        httpx.Response(500),
    ],
)
def test_a_bad_or_failed_ranking_is_a_provider_error(response):
    with pytest.raises(ProviderError):
        rerank(response)


def test_the_reranker_needs_https_and_a_model():
    with pytest.raises(ValidationError):
        EndpointRerankerConfig(url="http://rank.example/v1/ranking", model="rr")
    with pytest.raises(ValidationError):
        EndpointRerankerConfig(url="https://rank.example/v1/ranking", model=" ")
