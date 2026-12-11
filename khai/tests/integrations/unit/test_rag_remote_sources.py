# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face model cards as knowledge sources, pinned to the commit they were read at."""

import asyncio

import httpx
import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.knowledge.remote_sources import fetch_hf_model_card
from khai.integrations.knowledge.sources import MAX_SOURCE_BYTES, parse_source

SHA = "75de2d55" + "0" * 32
README = """---
license: apache-2.0
tags: [vision]
---
# SigLIP 2 Base

SigLIP 2 extends the pretraining objective of SigLIP.
"""


def transport(status=200, readme=README, license="apache-2.0", seen=None):
    def handle(request):
        if seen is not None:
            seen.append(str(request.url))
        if request.url.path == "/api/models/google/siglip2-base-patch16-224/revision/main":
            return httpx.Response(
                status, json={"sha": SHA, "cardData": {"license": license}, "lastModified": "2025-02-21"}
            )
        if request.url.path == f"/google/siglip2-base-patch16-224/raw/{SHA}/README.md":
            return httpx.Response(200, text=readme)
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def fetch(**options):
    async def run():
        async with httpx.AsyncClient(transport=transport(**options)) as client:
            return await fetch_hf_model_card(
                "google/siglip2-base-patch16-224@main", client=client, today="2026-12-09"
            )

    return asyncio.run(run())


def test_a_model_card_is_pinned_to_the_commit_with_its_licence_and_fetch_date():
    seen = []
    source = fetch(seen=seen)
    assert source.source_id == "hf:google/siglip2-base-patch16-224" and source.source_version == SHA
    assert all(SHA in url or "/revision/main" in url for url in seen)
    parsed = parse_source(source)
    assert parsed.metadata["source_revision"] == SHA and parsed.metadata["fetched_at"] == "2026-12-09"
    assert parsed.metadata["licence"] == "apache-2.0"
    assert (
        parsed.metadata["source_url"]
        == f"https://huggingface.co/google/siglip2-base-patch16-224/blob/{SHA}/README.md"
    )
    text = parsed.pages[0].text
    assert "SigLIP 2 extends" in text and "Licence (from the model card): apache-2.0" in text
    assert "tags:" not in text  # the Hub's own front-matter is not indexed


def test_a_refused_or_missing_repository_is_a_source_error():
    with pytest.raises(ProviderError):
        fetch(status=401)
    with pytest.raises(ProviderError):
        fetch(status=404)


@pytest.mark.parametrize("spec", ["google/siglip2", "a@b@c", "../x@main", "google/siglip2@"])
def test_the_spec_must_be_a_repository_at_a_revision(spec):
    with pytest.raises(ValidationError):
        asyncio.run(fetch_hf_model_card(spec, client=None))


def test_an_oversized_card_is_refused():
    with pytest.raises(ValidationError):
        fetch(readme="x" * MAX_SOURCE_BYTES)


def test_without_a_client_the_fetch_uses_the_environment_proxy_like_model_downloads(monkeypatch):
    options = {}

    class Recording(httpx.AsyncClient):
        def __init__(self, **given):
            options.update(given)
            super().__init__(**given, transport=transport())

    monkeypatch.setattr(httpx, "AsyncClient", Recording)
    source = asyncio.run(fetch_hf_model_card("google/siglip2-base-patch16-224@main", today="2026-12-09"))
    assert source.source_version == SHA
    assert options.get("trust_env", True) is True
