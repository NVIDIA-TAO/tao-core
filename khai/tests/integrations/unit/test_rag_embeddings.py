# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedding-space isolation, no truncation/fallback, and bounded endpoint decoding."""

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from khai.core.contracts.embeddings import EmbeddingPurpose, EmbeddingRequest, EmbeddingSpace
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.knowledge.embeddings import (
    EndpointEmbeddingConfig,
    EndpointEmbeddingProvider,
    LocalCPUEmbeddingConfig,
    LocalCPUEmbeddingProvider,
    model_directory_sha256,
)


def endpoint(**changes):
    return EndpointEmbeddingConfig(
        base_url="https://embed.example/v1", model="mini", revision="weights-v1", dimensions=2, **changes
    )


def request(provider, texts=("first", "second"), purpose=EmbeddingPurpose.DOCUMENT):
    return EmbeddingRequest(space=provider.space, purpose=purpose, texts=texts)


def test_http_preserves_index_order_prefixes_and_caller_client():
    async def scenario():
        def handle(req):
            assert req.url.path == "/v1/embeddings"
            assert json.loads(req.content) == {
                "model": "mini",
                "input": ["q:first", "q:second"],
                "encoding_format": "float",
            }
            return httpx.Response(
                200,
                json={
                    "model": "mini",
                    "data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = EndpointEmbeddingProvider(endpoint(query_prefix="q:"), client)
            result = await provider.embed(request(provider, purpose=EmbeddingPurpose.QUERY))
            assert result.vectors == ((1.0, 0.0), (0.0, 1.0))
            assert not client.is_closed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "data",
    [
        {"model": "other", "data": []},
        {"model": "mini", "data": [{"index": 0, "embedding": [1, 0]}]},
        {"model": "mini", "data": [{"index": 0, "embedding": [1, 0]}] * 2},
        {
            "model": "mini",
            "data": [{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 0]}],
        },
        {"model": "mini", "data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [0, 1]}]},
        {
            "model": "mini",
            "data": [{"index": 0, "embedding": [True, 1]}, {"index": 1, "embedding": [0, 1]}],
        },
    ],
)
def test_endpoint_rejects_incompatible_or_malformed_results(data):
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=data))
        ) as client:
            provider = EndpointEmbeddingProvider(endpoint(), client)
            with pytest.raises(ProviderError, match="Invalid embedding response"):
                await provider.embed(request(provider))

    asyncio.run(scenario())


def test_endpoint_failure_does_not_expose_body_credentials_or_query(monkeypatch):
    monkeypatch.setenv("EMBED_SECRET", "test-secret-value")

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(429, text="sensitive-query test-secret-value")
            )
        ) as client:
            provider = EndpointEmbeddingProvider(endpoint(api_key_env_var="EMBED_SECRET"), client)
            with pytest.raises(ProviderError) as caught:
                await provider.embed(request(provider))
            assert caught.value.info.retryable
            assert "test-secret" not in repr(caught.value.info)
            assert "sensitive-query" not in str(caught.value)

    asyncio.run(scenario())


def test_endpoint_is_bounded_before_dispatch_and_during_read():
    async def scenario():
        calls = []

        def handle(req):
            calls.append(req)
            return httpx.Response(200, content=b"x" * 100)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = EndpointEmbeddingProvider(
                endpoint(max_input_chars=2, max_response_bytes=10), client
            )
            with pytest.raises(CapabilityError):
                await provider.embed(request(provider))
            assert not calls
            with pytest.raises(ProviderError, match="response exceeds limit"):
                await provider.embed(request(provider, texts=("ok",)))
            assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "url",
    [
        "http://example/v1",
        f"https://test-user:{uuid4().hex}@example.invalid/v1",
        "https://example/v1?key=secret",
        "file:///tmp/model",
    ],
)
def test_endpoint_requires_explicit_safe_configuration(url):
    with pytest.raises(ValidationError):
        EndpointEmbeddingConfig(base_url=url, model="m", revision="r", dimensions=2)


def test_local_hash_tracks_bytes_not_directory(tmp_path):
    model = tmp_path / "a"
    model.mkdir()
    (model / "config.json").write_text('{"a":1}')
    first = model_directory_sha256(model)
    other = tmp_path / "b"
    model.rename(other)
    assert model_directory_sha256(other) == first
    (other / "config.json").write_text('{"a":2}')
    assert model_directory_sha256(other) != first


def test_local_no_truncation_and_prefixes_count_toward_limit():
    calls = []

    def encode(texts, **kwargs):
        calls.append((texts, kwargs))
        return [[1.0, 0.0] for _ in texts]

    model = SimpleNamespace(
        tokenizer=lambda text, **_: {"input_ids": list(text) + [0, 0]}, encode=encode
    )
    space = EmbeddingSpace(
        provider="test", model="mini", revision="r", dimensions=2, configuration_sha256="a" * 64
    )
    provider = LocalCPUEmbeddingProvider(
        LocalCPUEmbeddingConfig(
            model_directory=Path("/unused"), document_prefix="d:", max_input_tokens=6
        ),
        model,
        space,
    )
    assert provider.fits_document("ok")
    assert not provider.fits_document("long")
    asyncio.run(provider.embed(request(provider, texts=("ok",))))
    assert calls[0][0] == ["d:ok"]
    assert calls[0][1]["prompt"] == ""
    with pytest.raises(CapabilityError):
        asyncio.run(provider.embed(request(provider, texts=("long",))))
    assert len(calls) == 1


def test_missing_local_model_fails_without_network(tmp_path):
    with pytest.raises(ProviderError, match="directory is missing"):
        asyncio.run(
            LocalCPUEmbeddingProvider.open(LocalCPUEmbeddingConfig(model_directory=tmp_path / "missing"))
        )


def test_configuration_change_is_a_different_embedding_space():
    first = EndpointEmbeddingProvider(endpoint())
    changed = EndpointEmbeddingProvider(endpoint(query_prefix="query:"))
    assert first.space != changed.space
    with pytest.raises(CapabilityError):
        asyncio.run(changed.embed(request(first)))


def test_model_hash_ignores_download_metadata_but_bounds_payload_files(tmp_path, monkeypatch):
    from khai.integrations.knowledge import embeddings

    (tmp_path / "weights.safetensors").write_bytes(b"weights")
    first = model_directory_sha256(tmp_path)
    cache = tmp_path / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    (cache / "download.lock").write_text("volatile")
    assert model_directory_sha256(tmp_path) == first
    (cache / "download.lock").write_text("changed")
    assert model_directory_sha256(tmp_path) == first
    monkeypatch.setattr(embeddings, "MAX_MODEL_FILES", 1)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValidationError, match="file limit"):
        model_directory_sha256(tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_prefix", None),
        ("query_prefix", 9),
        ("model", 7),
        ("revision", []),
        ("api_key_env_var", 1),
        ("base_url", None),
        ("base_url", "https://example/\nsecret"),
        ("timeout_seconds", 10**1000),
    ],
)
def test_endpoint_configuration_fails_with_typed_errors(field, value):
    options = dict(base_url="https://example/v1", model="m", revision="r", dimensions=2)
    options[field] = value
    with pytest.raises(ValidationError):
        EndpointEmbeddingConfig(**options)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"wrong","model":"mini","data":[{"index":0,"embedding":[1,0]}]}',
        b'{"model":"mini","data":[{"index":0,"embedding":[1,0],"embedding":[0,1]}]}',
        b'{"model":"mini","data":[{"index":0,"embedding":[NaN,1]}]}',
        ('{"model":"mini","data":[{"index":0,"embedding":[' + "9" * 400 + ",1]}]}").encode(),
    ],
)
def test_endpoint_rejects_duplicate_keys_nonfinite_and_overflow(raw):
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=raw))
        ) as client:
            provider = EndpointEmbeddingProvider(endpoint(), client)
            with pytest.raises(ProviderError) as caught:
                await provider.embed(request(provider, texts=("one",)))
            assert caught.value.code == "invalid_embedding_response"

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_endpoint_timeout_and_cancellation_close_inflight_request(cancel):
    async def scenario():
        started, closed = asyncio.Event(), asyncio.Event()

        async def handle(_):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = EndpointEmbeddingProvider(endpoint(timeout_seconds=0.05), client)
            task = asyncio.create_task(provider.embed(request(provider)))
            await started.wait()
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(ProviderError) as caught:
                    await task
                assert caught.value.info.retryable
            assert closed.is_set()
            assert not client.is_closed

    asyncio.run(scenario())


def test_cancelled_cpu_request_keeps_bounded_admission_until_native_completion(monkeypatch):
    from khai.integrations.knowledge import embeddings

    monkeypatch.setattr(embeddings, "MAX_PENDING_CPU_REQUESTS", 1)
    release = threading.Event()
    calls = []

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def encode(texts, **_):
            calls.append(texts)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(2)
            return [[1.0, 0.0] for _ in texts]

        provider = LocalCPUEmbeddingProvider(
            LocalCPUEmbeddingConfig(model_directory=Path("/unused")),
            SimpleNamespace(tokenizer=lambda text, **_: {"input_ids": list(text)}, encode=encode),
            EmbeddingSpace(
                provider="test", model="m", revision="r", dimensions=2, configuration_sha256="a" * 64
            ),
        )
        task = asyncio.create_task(provider.embed(request(provider)))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        try:
            with pytest.raises(ProviderError) as caught:
                await asyncio.wait_for(provider.embed(request(provider)), 0.1)
            assert caught.value.code == "embedding_busy"
            assert caught.value.info.retryable
            assert len(calls) == 1
        finally:
            release.set()
        # Inference completion releases the slot even when the original waiter was cancelled.
        for _ in range(100):
            try:
                result = await provider.embed(request(provider))
                assert len(result.vectors) == 2
                break
            except ProviderError as error:
                assert error.code == "embedding_busy"
                await asyncio.sleep(0.01)
        else:
            pytest.fail("Native inference never released admission")

    asyncio.run(scenario())


def test_oversized_batch_rejected_before_endpoint_dispatch(monkeypatch):
    from khai.integrations.knowledge import embeddings

    monkeypatch.setattr(embeddings, "MAX_EMBEDDING_TEXTS", 1)
    provider = EndpointEmbeddingProvider(endpoint())
    with pytest.raises(CapabilityError, match="batch exceeds"):
        asyncio.run(provider.embed(request(provider)))


def test_embedding_telemetry_preserves_failure_and_never_records_content():
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, json={"model": "mini", "data": [{"index": 0, "embedding": [1, 0]}]}
                )
            )
        ) as client:
            provider = EndpointEmbeddingProvider(endpoint(), client, telemetry=recorder)
            await provider.embed(request(provider, texts=("PRIVATE_DOCUMENT",)))
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(503, text="PRIVATE_PROVIDER_BODY"))
        ) as client:
            provider = EndpointEmbeddingProvider(endpoint(), client, telemetry=recorder)
            with pytest.raises(ProviderError):
                await provider.embed(
                    request(provider, texts=("PRIVATE_QUERY",), purpose=EmbeddingPurpose.QUERY)
                )

    asyncio.run(scenario())
    assert recorder.failed_events == 0 and len(events) == 2
    assert events[0].measurements["input_count"] == events[0].measurements["vector_count"] == 1
    assert events[1].outcome == "error" and events[1].attributes["purpose"] == "query"
    assert "vector_count" not in events[1].measurements
    assert "PRIVATE_" not in json.dumps([event.to_dict() for event in events])


@pytest.mark.parametrize(
    "purpose,expected", [(EmbeddingPurpose.DOCUMENT, "passage"), (EmbeddingPurpose.QUERY, "query")]
)
def test_asymmetric_endpoint_sends_the_input_type_of_each_purpose_and_truncate(purpose, expected):
    seen = []

    async def scenario():
        def handle(req):
            seen.append(json.loads(req.content))
            return httpx.Response(200, json={"model": "mini", "data": [{"index": 0, "embedding": [1, 0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = EndpointEmbeddingProvider(
                endpoint(document_input_type="passage", query_input_type="query", truncate="NONE"), client
            )
            await provider.embed(request(provider, texts=("text",), purpose=purpose))

    asyncio.run(scenario())
    assert seen == [
        {
            "model": "mini",
            "input": ["text"],
            "encoding_format": "float",
            "input_type": expected,
            "truncate": "NONE",
        }
    ]


def test_symmetric_endpoint_sends_no_input_type():
    seen = []

    async def scenario():
        def handle(req):
            seen.append(json.loads(req.content))
            return httpx.Response(200, json={"model": "mini", "data": [{"index": 0, "embedding": [1, 0]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = EndpointEmbeddingProvider(endpoint(), client)
            await provider.embed(request(provider, texts=("text",)))

    asyncio.run(scenario())
    assert "input_type" not in seen[0] and "truncate" not in seen[0]


@pytest.mark.parametrize(
    "changes",
    [{"document_input_type": "passage", "query_input_type": "query"}, {"truncate": "END"}],
)
def test_input_type_and_truncate_are_part_of_the_embedding_space(changes):
    assert EndpointEmbeddingProvider(endpoint()).space != EndpointEmbeddingProvider(endpoint(**changes)).space


@pytest.mark.parametrize(
    "changes",
    [
        {"document_input_type": "passage"},  # both purposes or neither
        {"query_input_type": "query"},
        {"document_input_type": " ", "query_input_type": "query"},
        {"document_input_type": "passage", "query_input_type": 3},
        {"truncate": "MIDDLE"},
    ],
)
def test_invalid_input_type_or_truncate_is_rejected(changes):
    with pytest.raises(ValidationError):
        endpoint(**changes)


def test_local_query_over_the_token_limit_is_cut_not_refused():
    calls = []

    def encode(texts, **kwargs):
        calls.append(texts)
        return [[1.0, 0.0] for _ in texts]

    def tokenizer(text, truncation=False, max_length=None, return_offsets_mapping=False, **_):
        ids = list(text)[: max_length - 2] if truncation else list(text)
        encoded = {"input_ids": ids + [0, 0]}
        if return_offsets_mapping:
            encoded["offset_mapping"] = [(i, i + 1) for i in range(len(ids))] + [(0, 0), (0, 0)]
        return encoded

    space = EmbeddingSpace(
        provider="test", model="mini", revision="r", dimensions=2, configuration_sha256="a" * 64
    )
    provider = LocalCPUEmbeddingProvider(
        LocalCPUEmbeddingConfig(model_directory=Path("/unused"), query_prefix="q:", max_input_tokens=6),
        SimpleNamespace(tokenizer=tokenizer, encode=encode),
        space,
    )
    queries = request(provider, texts=("ab", "a long question"), purpose=EmbeddingPurpose.QUERY)
    asyncio.run(provider.embed(queries))
    assert calls == [["q:ab", "q:a "]]  # 4 characters plus the 2 special tokens fill the 6-token limit
    with pytest.raises(CapabilityError):  # documents are still never cut
        asyncio.run(provider.embed(request(provider, texts=("a long passage",))))
