# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: fetch_hf_model_card edges (spec, front-matter, licence, encoding, revisions, token)."""

import asyncio

import httpx
import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.knowledge.remote_sources import fetch_hf_model_card, parse_hf_spec
from khai.integrations.knowledge.sources import parse_source

SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "org/model"


def hub(readme=b"# Card\n\nBody text.\n", card=None, seen=None, revision_path="main", info=None):
    def handle(request):
        if seen is not None:
            seen.append(request)
        path = request.url.raw_path.decode()
        if path.startswith(f"/api/models/{REPO}/revision/"):
            return httpx.Response(200, json=info if info is not None else {"sha": SHA, "cardData": card})
        if path == f"/{REPO}/raw/{SHA}/README.md":
            return httpx.Response(200, content=readme)
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def fetch(spec=f"{REPO}@main", **options):
    async def run():
        async with httpx.AsyncClient(transport=hub(**options)) as client:
            return await fetch_hf_model_card(spec, client=client, today="2026-12-09")

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("org/repo@main", ("org/repo", "main")),
        ("org/repo@v1.0", ("org/repo", "v1.0")),
        ("org/repo@refs/pr/1", ("org/repo", "refs/pr/1")),
        (f"org/repo@{SHA}", ("org/repo", SHA)),
    ],
)
def test_valid_specs(spec, expected):
    assert parse_hf_spec(spec) == expected


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "@main",
        "org@main",
        "org/repo/extra@main",
        "org/repo@../x",
        "org/repo@-x",
        "org/../x@main",
        "org/repo@main ",
        " org/repo@main",
        "org/repo@a b",
        "org/repo@" + "a" * 129,
        "hf:org/repo@main",
    ],
)
def test_invalid_specs(spec):
    with pytest.raises(ValidationError):
        parse_hf_spec(spec)


def test_a_card_without_front_matter_keeps_its_whole_body_and_licence_not_stated():
    source = fetch(readme=b"# Plain card\n\nNo metadata here.\n", card=None)
    parsed = parse_source(source)
    assert "licence" not in parsed.metadata
    text = parsed.pages[0].text
    assert "No metadata here." in text and "Licence (from the model card): not stated." in text


@pytest.mark.parametrize("licence", [None, "", "  ", ["mit", "apache-2.0"], 3])
def test_a_missing_or_odd_licence_is_not_stated(licence):
    parsed = parse_source(fetch(card={"license": licence}))
    assert "licence" not in parsed.metadata
    assert "not stated" in parsed.pages[0].text


@pytest.mark.parametrize(
    "licence", ["other: see LICENSE", "cc-by-nc-4.0 # non-commercial", "[mit]", "'quoted"]
)
def test_a_licence_with_yaml_specials_still_yields_a_parsable_source(licence):
    """The licence is written unquoted into the source's YAML front-matter."""
    parsed = parse_source(fetch(card={"license": licence}))
    assert parsed.metadata["licence"] == licence


def test_a_non_utf8_card_is_an_encoding_error():
    with pytest.raises(ValidationError) as error:
        fetch(readme=b"\xff\xfe# Card\x00")
    assert error.value.info.code == "knowledge_source_encoding"


def test_a_utf8_bom_is_dropped():
    parsed = parse_source(fetch(readme="﻿# Café\n\nBody.\n".encode()))
    assert "﻿" not in parsed.pages[0].text and "Café" in parsed.pages[0].text


def test_a_hub_front_matter_with_crlf_is_dropped():
    parsed = parse_source(fetch(readme=b"---\r\nlicense: mit\r\ntags: [x]\r\n---\r\n# Card\r\n\r\nBody.\r\n"))
    assert "tags:" not in parsed.pages[0].text


def test_a_revision_with_slashes_is_url_encoded_in_the_api_call():
    """The Hub's /api/models/{repo}/revision/{revision} route takes the revision as one path segment
    (huggingface_hub quotes it with safe=''); refs/pr/1 sent raw is three segments."""
    seen = []
    source = fetch(spec=f"{REPO}@refs/pr/1", seen=seen)
    assert source.source_version == SHA
    api = seen[0].url.raw_path.decode()
    assert api == f"/api/models/{REPO}/revision/refs%2Fpr%2F1", api


def test_the_readme_is_read_at_the_resolved_commit_not_the_revision():
    seen = []
    fetch(spec=f"{REPO}@refs/pr/1", seen=seen)
    assert seen[1].url.raw_path.decode() == f"/{REPO}/raw/{SHA}/README.md"


@pytest.mark.parametrize("info", [{"sha": "abc"}, {"sha": None}, {}, [], {"sha": SHA.upper()}])
def test_a_hub_answer_without_a_full_commit_is_refused(info):
    with pytest.raises(ProviderError):
        fetch(info=info)


def test_the_token_is_sent_as_bearer_and_never_reaches_the_source(monkeypatch):
    token = "hf_" + "S3cr3t" * 6
    monkeypatch.setenv("HF_TOKEN", token)
    seen = []
    source = fetch(seen=seen)
    assert all(request.headers.get("Authorization") == f"Bearer {token}" for request in seen)
    assert token.encode() not in source.data and token not in repr(source)


def test_no_token_no_authorization_header(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    seen = []
    fetch(seen=seen)
    assert all("Authorization" not in request.headers for request in seen)


def test_an_empty_token_sends_no_authorization_header(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    seen = []
    fetch(seen=seen)
    assert all("Authorization" not in request.headers for request in seen)


def test_a_cross_host_redirect_drops_the_token(monkeypatch):
    """The default client follows redirects: the bearer token must not follow to another host."""
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token_value")
    seen = []

    def handle(request):
        seen.append(request)
        if request.url.host == "cdn.example":
            return httpx.Response(200, content=b"# Card\n\nFrom the CDN.\n")
        path = request.url.path
        if path.startswith(f"/api/models/{REPO}/revision/"):
            return httpx.Response(200, json={"sha": SHA})
        if path == f"/{REPO}/raw/{SHA}/README.md":
            return httpx.Response(302, headers={"Location": "https://cdn.example/readme"})
        return httpx.Response(404)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
            return await fetch_hf_model_card(f"{REPO}@main", client=client, base_url="https://huggingface.co")

    source = asyncio.run(run())
    assert b"From the CDN." in source.data
    cdn = [request for request in seen if request.url.host == "cdn.example"]
    assert cdn and "Authorization" not in cdn[0].headers


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "source_auth"), (403, "source_auth"), (404, "source_not_found"), (500, "source_unavailable")],
)
def test_hub_status_codes_map_to_source_errors(status, code):
    def handle(request):
        return httpx.Response(status)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await fetch_hf_model_card(f"{REPO}@main", client=client)

    with pytest.raises(ProviderError) as error:
        asyncio.run(run())
    assert error.value.info.code == code


def test_a_transport_failure_is_retryable():
    def handle(request):
        raise httpx.ConnectError("down")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await fetch_hf_model_card(f"{REPO}@main", client=client)

    with pytest.raises(ProviderError) as error:
        asyncio.run(run())
    assert error.value.info.retryable
