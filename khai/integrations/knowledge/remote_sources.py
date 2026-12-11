# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Knowledge sources fetched on demand by an administrator's command, each pinned to the revision it was
read at.

``fetch_hf_model_card("org/repo@revision")``: the Hub resolves the revision to its commit, and the model card
(``README.md``) is read at that commit. The result is a Markdown source whose front-matter records the card's
URL at the commit, the commit, the fetch date and the card's licence; the Hub's own front-matter is dropped.
The optional token is ``HF_TOKEN`` (read per call, never logged); the request goes through ``HTTPS_PROXY``
when the environment sets one. Agents never call this: knowledge reaches them only through a reviewed,
evaluated snapshot.
"""

import os
import re
from datetime import date
from typing import Any
from urllib.parse import quote

import yaml

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.knowledge.sources import MAX_SOURCE_BYTES, SourceInput, split_front_matter

HUB_URL = "https://huggingface.co"
TOKEN_ENV = "HF_TOKEN"
TIMEOUT_SECONDS = 30.0
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


def parse_hf_spec(spec: str) -> tuple[str, str]:
    """``org/repo@revision`` → (repo, revision); ``invalid_knowledge_source`` otherwise."""
    repo, separator, revision = spec.partition("@")
    if (
        not separator
        or "@" in revision
        or not _REPO.fullmatch(repo)
        or ".." in repo
        or not _REVISION.fullmatch(revision)
        or ".." in revision
    ):
        raise ValidationError("invalid_knowledge_source", "Name a Hugging Face model as org/repo@revision")
    return repo, revision


async def fetch_hf_model_card(
    spec: str, *, client: Any = None, base_url: str = HUB_URL, today: str | None = None
) -> SourceInput:
    """The model card of ``spec`` (``org/repo@revision``) at the revision's commit, as a Markdown source."""
    repo, revision = parse_hf_spec(spec)
    import httpx

    token = os.environ.get(TOKEN_ENV)
    headers = {"Accept": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}

    async def run(http: Any) -> SourceInput:
        info = await _get(
            http, f"{base_url}/api/models/{repo}/revision/{quote(revision, safe='')}", headers, spec
        )
        try:
            document = info.json()
        except ValueError:
            raise ProviderError("source_unavailable", f"The Hub returned no JSON for {spec}") from None
        commit = document.get("sha") if isinstance(document, dict) else None
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ProviderError("source_unavailable", f"The Hub returned no commit for {spec}")
        card = (document.get("cardData") or {}) if isinstance(document, dict) else {}
        licence = card.get("license") if isinstance(card, dict) else None
        response = await _get(http, f"{base_url}/{repo}/raw/{commit}/README.md", headers, spec)
        if len(response.content) > MAX_SOURCE_BYTES - 4096:
            raise ValidationError(
                "invalid_knowledge_source", f"The model card of {spec} exceeds the source limit"
            )
        try:
            text = response.content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValidationError("knowledge_source_encoding", "The model card is not UTF-8") from None
        _, body = _without_front_matter(text)
        licence_text = licence if isinstance(licence, str) and licence.strip() else "not stated"
        front = {
            "title": repo,
            "source_url": f"{base_url}/{repo}/blob/{commit}/README.md",
            "source_revision": commit,
            "fetched_at": today or date.today().isoformat(),
            **({"licence": licence_text} if licence_text != "not stated" else {}),
        }
        markdown = (
            "---\n"
            + yaml.safe_dump(front, sort_keys=False, allow_unicode=True)
            + "---"
            + (
                f"\n# Hugging Face model card: {repo}\n\nRevision {commit}. Licence (from the model card): "
                f"{licence_text}.\n\n{body.strip()}\n"
            )
        )
        return SourceInput(
            source_id=f"hf:{repo}", source_version=commit, name="README.md", data=markdown.encode()
        )

    if client is not None:
        return await run(client)
    # The environment's HTTPS_PROXY and CA bundle apply, as they do to model downloads from the Hub
    # (khai.integrations.model_sources): a site behind a proxy reaches the Hub the same way for both.
    async with httpx.AsyncClient(follow_redirects=True, timeout=TIMEOUT_SECONDS) as http:
        return await run(http)


async def _get(http: Any, url: str, headers: dict[str, str], spec: str) -> Any:
    import httpx

    try:
        response = await http.get(url, headers=headers)
    except httpx.HTTPError as error:
        raise ProviderError(
            "source_unavailable",
            f"Could not reach the Hub for {spec} ({type(error).__name__})",
            retryable=True,
        ) from None
    if response.status_code in (401, 403):
        raise ProviderError("source_auth", f"The Hub refused {spec}: gated or private (set {TOKEN_ENV})")
    if response.status_code == 404:
        raise ProviderError("source_not_found", f"The Hub has no {spec}")
    if response.status_code >= 400:
        raise ProviderError("source_unavailable", f"The Hub failed for {spec} (HTTP {response.status_code})")
    return response


def _without_front_matter(text: str) -> tuple[dict, str]:
    """Drop the Hub's own YAML front-matter (any keys) from a model card."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3)
    if end < 0:
        return {}, text
    return {}, text[end + 5 :]


__all__ = ["fetch_hf_model_card", "parse_hf_spec", "split_front_matter"]
