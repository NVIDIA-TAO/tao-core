# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Endpoint-local model discovery contracts with no live HTTP or real credentials."""

import asyncio
import gzip
import json
from dataclasses import replace
from uuid import uuid4

import httpx
import pytest

from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError
from khai.integrations.llm.discovery import (
    PROBE_IMAGE,
    PROBE_OUTPUT_TOKENS,
    DiscoveredModelLimits,
    ModelDiscoveryConfig,
    check_responses_model,
    discover_model_limits,
)


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> ModelDiscoveryConfig:
    monkeypatch.setenv("KHAI_TEST_DISCOVERY_KEY", "discovery-test-credential")
    return ModelDiscoveryConfig(
        model_name="configured-model",
        base_url="https://model.example.invalid/v1",
        api_key_env_var="KHAI_TEST_DISCOVERY_KEY",
        timeout_seconds=1,
        max_response_bytes=65536,
    )


def _catalog(**metadata: object) -> dict:
    return {"data": [{"id": "configured-model", **metadata}]}


async def _discover_response(config: ModelDiscoveryConfig, response: httpx.Response):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
        return await discover_model_limits(config, client)


def _discover(config: ModelDiscoveryConfig, document: object) -> DiscoveredModelLimits:
    return asyncio.run(_discover_response(config, httpx.Response(200, json=document)))


def _assert_safe_failure(error: ProviderError, *private_values: str) -> None:
    rendered = repr(error.info.to_dict()) + str(error)
    for value in private_values:
        assert value not in rendered
    assert error.__context__ is None
    assert error.__cause__ is None


def test_discovery_uses_one_catalog_get_at_the_configured_endpoint(config) -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_catalog(max_model_len=32768))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await discover_model_limits(replace(config, base_url=config.base_url + "/"), client)
            assert not client.is_closed
            return result

    assert asyncio.run(run()) == DiscoveredModelLimits(max_context_tokens=32768)
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url == "https://model.example.invalid/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer discovery-test-credential"
    assert requests[0].headers["Accept"] == "application/json"
    assert requests[0].content == b""


@pytest.mark.parametrize("owner", ["vllm", "nvidia"])
def test_vllm_and_nim_report_context_without_inventing_an_output_limit(config, owner) -> None:
    result = _discover(
        config,
        _catalog(
            object="model",
            owned_by=owner,
            max_model_len=32768,
            max_tokens=2048,
            max_output_tokens=4096,
            default_sampling_params={"max_tokens": 1024},
        ),
    )
    assert result.max_context_tokens == 32768
    assert result.max_output_tokens is None


def test_standard_openai_model_listing_has_unknown_limits(config) -> None:
    assert _discover(config, _catalog(object="model", created=1710000000, owned_by="openai")) == (
        DiscoveredModelLimits()
    )


def test_unrecognized_metadata_names_are_not_guessed(config) -> None:
    result = _discover(
        config,
        _catalog(context_window=100000, max_context_tokens=100000, max_output_tokens=10000),
    )
    assert result == DiscoveredModelLimits()


@pytest.mark.parametrize(
    "aggregate,primary,output,expected_context",
    [
        (131072, 65536, 4096, 65536),
        (65536, 131072, 4096, 65536),
        (131072, None, 8192, 131072),
        (None, 65536, 4096, 65536),
        (None, None, 4096, None),
        (131072, 65536, None, 65536),
    ],
)
def test_openrouter_preserves_partial_limits_and_the_smaller_context_bound(
    config, aggregate, primary, output, expected_context
) -> None:
    result = _discover(
        config,
        _catalog(
            context_length=aggregate,
            top_provider={"context_length": primary, "max_completion_tokens": output},
        ),
    )
    assert result == DiscoveredModelLimits(max_context_tokens=expected_context, max_output_tokens=output)


@pytest.mark.parametrize(
    "metadata",
    [
        {"max_model_len": None},
        {"context_length": None, "top_provider": None},
        {"top_provider": {"context_length": None, "max_completion_tokens": None}},
    ],
)
def test_null_metadata_means_unknown(config, metadata) -> None:
    assert _discover(config, _catalog(**metadata)) == DiscoveredModelLimits()


def test_exact_model_match_ignores_aliases_and_unrelated_limit_fields(config) -> None:
    document = {
        "data": [
            {"id": "Configured-Model", "max_model_len": 8},
            {"id": "provider/configured-model", "max_model_len": 16},
            {"id": "configured-model:latest", "max_model_len": "unrelated-malformed-value"},
            {"id": "configured-model", "max_model_len": 32768},
        ]
    }
    assert _discover(config, document) == DiscoveredModelLimits(max_context_tokens=32768)


@pytest.mark.parametrize("identifier", ["Configured-Model", "provider/configured-model", "other"])
def test_missing_exact_model_is_explicit_instead_of_substituting(config, identifier) -> None:
    with pytest.raises(CapabilityError) as caught:
        _discover(config, {"data": [{"id": identifier, "max_model_len": 32768}]})
    assert caught.value.code == "model_discovery_model_not_found"


def test_empty_catalog_does_not_claim_the_configured_model_is_supported(config) -> None:
    with pytest.raises(CapabilityError) as caught:
        _discover(config, {"data": []})
    assert caught.value.code == "model_discovery_model_not_found"


def test_duplicate_matching_model_ids_are_ambiguous(config) -> None:
    with pytest.raises(ProviderError) as caught:
        _discover(config, {"data": [{"id": config.model_name}, {"id": config.model_name}]})
    assert caught.value.code == "invalid_model_metadata"


@pytest.mark.parametrize(
    "body",
    [
        b"private-invalid-json-body",
        b"\xff",
        b'{"data":[],"data":[]}',
        b'{"data":[{"id":"configured-model","id":"configured-model"}]}',
        b'{"data":[{"id":"configured-model","top_provider":'
        b'{"max_completion_tokens":1,"max_completion_tokens":2}}]}',
        b'{"data":[{"id":"configured-model","max_model_len":NaN}]}',
        b'{"data":[{"id":"configured-model","max_model_len":Infinity}]}',
        b'{"data":[{"id":"configured-model","max_model_len":-Infinity}]}',
        b'{"data":[{"id":"configured-model","max_model_len":1e999}]}',
        b"[" * 1100 + b"]" * 1100,
    ],
)
def test_invalid_wire_json_is_rejected_without_exposing_raw_content(config, body) -> None:
    with pytest.raises(ProviderError) as caught:
        asyncio.run(_discover_response(config, httpx.Response(200, content=body)))
    assert caught.value.code == "invalid_model_metadata"
    _assert_safe_failure(caught.value, "private-invalid-json-body", "discovery-test-credential")


@pytest.mark.parametrize("document", [None, [], {}, {"data": None}, {"data": {}}, {"data": [1]}])
def test_malformed_catalog_shapes_fail_explicitly(config, document) -> None:
    with pytest.raises(ProviderError) as caught:
        _discover(config, document)
    assert caught.value.code == "invalid_model_metadata"


@pytest.mark.parametrize("metadata", [False, [], "private-provider-metadata", 4096])
def test_top_provider_must_be_an_object_when_present(config, metadata) -> None:
    with pytest.raises(ProviderError) as caught:
        _discover(config, _catalog(top_provider=metadata))
    assert caught.value.code == "invalid_model_metadata"
    _assert_safe_failure(caught.value, "private-provider-metadata")


@pytest.mark.parametrize(
    "field", ["max_model_len", "context_length", "top_context_length", "max_completion_tokens"]
)
@pytest.mark.parametrize("value", [True, False, 0, -1, 4096.0, "4096", [], {}])
def test_reported_limits_must_be_positive_integers(config, field, value) -> None:
    if field == "top_context_length":
        metadata = {"top_provider": {"context_length": value}}
    elif field == "max_completion_tokens":
        metadata = {"top_provider": {field: value}}
    else:
        metadata = {field: value}
    with pytest.raises(ProviderError) as caught:
        _discover(config, _catalog(**metadata))
    assert caught.value.code == "invalid_model_metadata"


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize("status", [404, 405, 501])
def test_unsupported_catalog_returns_unknown_without_reading_error_body(config, status) -> None:
    stream = _Chunks(b"private-error-body" * 10000)
    result = asyncio.run(_discover_response(config, httpx.Response(status, stream=stream)))
    assert result == DiscoveredModelLimits()
    assert stream.reads == 0
    assert stream.closed


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_are_refused_even_when_injected_client_enables_them(config, status) -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, headers={"Location": "https://other.invalid/private"})

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle), follow_redirects=True
        ) as client:
            with pytest.raises(ProviderError) as caught:
                await discover_model_limits(config, client)
            assert caught.value.code == "model_discovery_http_error"
            assert not caught.value.info.retryable
            _assert_safe_failure(caught.value, "other.invalid", "discovery-test-credential")

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0].url.host == "model.example.invalid"


@pytest.mark.parametrize(
    "status,retryable", [(400, False), (401, False), (403, False), (408, True), (429, True), (503, True)]
)
def test_http_failures_are_explicit_safe_and_do_not_read_the_body(config, status, retryable) -> None:
    stream = _Chunks(b"private-response-body discovery-test-credential")
    with pytest.raises(ProviderError) as caught:
        asyncio.run(_discover_response(config, httpx.Response(status, stream=stream)))
    assert caught.value.code == "model_discovery_http_error"
    assert caught.value.info.retryable is retryable
    assert caught.value.info.details == {"status_code": status}
    _assert_safe_failure(caught.value, "private-response-body", "discovery-test-credential")
    assert stream.reads == 0
    assert stream.closed


def test_response_size_limit_accepts_the_exact_boundary_and_rejects_one_byte_more(config) -> None:
    content = json.dumps(_catalog(max_model_len=8192)).encode()
    exact = replace(config, max_response_bytes=len(content))
    assert asyncio.run(_discover_response(exact, httpx.Response(200, content=content))) == (
        DiscoveredModelLimits(max_context_tokens=8192)
    )
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            _discover_response(
                replace(exact, max_response_bytes=len(content) - 1),
                httpx.Response(200, content=content),
            )
        )
    assert caught.value.code == "model_discovery_response_too_large"


def test_oversized_stream_is_closed_without_consuming_the_remaining_catalog(config) -> None:
    stream = _Chunks(b" " * 65536, b" " * 65536, b"unread-private-metadata")
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            _discover_response(
                replace(config, max_response_bytes=1024), httpx.Response(200, stream=stream)
            )
        )
    assert caught.value.code == "model_discovery_response_too_large"
    assert stream.closed
    assert stream.reads == 1


def test_response_size_limit_applies_to_decompressed_bytes(config) -> None:
    content = json.dumps(_catalog(description="x" * 10000)).encode()
    compressed = gzip.compress(content)
    assert len(compressed) < 1024 < len(content)
    stream = _Chunks(compressed)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            _discover_response(
                replace(config, max_response_bytes=1024),
                httpx.Response(200, stream=stream, headers={"Content-Encoding": "gzip"}),
            )
        )
    assert caught.value.code == "model_discovery_response_too_large"
    assert stream.closed


@pytest.mark.parametrize(
    "exception,code",
    [
        (httpx.ConnectError, "model_discovery_transport_error"),
        (httpx.ReadError, "model_discovery_transport_error"),
        (httpx.ReadTimeout, "model_discovery_timeout"),
    ],
)
def test_transport_errors_are_sanitized_without_leaking_exception_context(config, exception, code):
    def handle(request: httpx.Request) -> httpx.Response:
        raise exception("private-response-body discovery-test-credential", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with pytest.raises(ProviderError) as caught:
                await discover_model_limits(config, client)
            assert caught.value.code == code
            assert caught.value.info.retryable
            _assert_safe_failure(caught.value, "private-response-body", "discovery-test-credential")
            assert not client.is_closed

    asyncio.run(run())


def test_invalid_idna_endpoint_is_a_safe_typed_failure_before_dispatch(config):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=_catalog())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with pytest.raises(ProviderError) as caught:
                await discover_model_limits(
                    replace(config, base_url="https://☃.private-host.invalid/v1"), client
                )
            assert caught.value.code == "invalid_discovery_endpoint"
            assert not caught.value.info.retryable
            _assert_safe_failure(caught.value, "private-host", "discovery-test-credential")

    asyncio.run(run())
    assert requests == []


@pytest.mark.parametrize("suffix", ["?", "#"])
def test_empty_query_and_fragment_delimiters_are_rejected_before_path_appending(config, suffix):
    with pytest.raises(ValidationError):
        replace(config, base_url=config.base_url + suffix)


class _BlockedResponse(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        self.started.set()
        await asyncio.Event().wait()
        yield b""

    async def aclose(self) -> None:
        self.closed = True


def test_total_deadline_cancels_and_closes_the_response(config) -> None:
    async def run():
        stream = _BlockedResponse()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        ) as client:
            with pytest.raises(ProviderError) as caught:
                await discover_model_limits(replace(config, timeout_seconds=0.01), client)
            assert caught.value.code == "model_discovery_timeout"
            assert caught.value.info.retryable
            assert stream.closed
            assert not client.is_closed

    asyncio.run(run())


def test_external_cancellation_propagates_and_closes_only_the_response(config) -> None:
    async def run():
        stream = _BlockedResponse()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        ) as client:
            task = asyncio.create_task(discover_model_limits(config, client))
            await asyncio.wait_for(stream.started.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.closed
            assert not client.is_closed

    asyncio.run(run())


@pytest.mark.parametrize("status", [200, 401])
def test_owned_client_is_closed_on_success_and_failure_and_ignores_environment_proxy(
    config, monkeypatch, status
) -> None:
    original_client = httpx.AsyncClient
    clients = []
    client_options = []

    def create_client(**options):
        client_options.append(options)
        client = original_client(
            transport=httpx.MockTransport(lambda _: httpx.Response(status, json=_catalog())),
            **options,
        )
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    if status == 200:
        assert asyncio.run(discover_model_limits(config)) == DiscoveredModelLimits()
    else:
        with pytest.raises(ProviderError):
            asyncio.run(discover_model_limits(config))
    assert len(clients) == 1
    assert clients[0].is_closed
    assert client_options[0]["trust_env"] is False
    assert client_options[0]["follow_redirects"] is False


@pytest.mark.parametrize("credential", [None, "", "contains space", "contains\nnewline", "α", "bad\x7f"])
def test_unavailable_or_invalid_credentials_fail_before_dispatch(config, monkeypatch, credential):
    if credential is None:
        monkeypatch.delenv(config.api_key_env_var)
    else:
        monkeypatch.setenv(config.api_key_env_var, credential)

    def handle(_: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid credentials must not cause HTTP requests")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with pytest.raises(ProviderError) as caught:
                await discover_model_limits(config, client)
            assert caught.value.code == "credential_unavailable"
            _assert_safe_failure(caught.value, config.api_key_env_var, "discovery-test-credential")

    asyncio.run(run())


def test_credentials_and_catalog_are_resolved_again_for_each_discovery(config, monkeypatch) -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_catalog(max_model_len=len(requests) * 4096))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            first = await discover_model_limits(config, client)
            monkeypatch.setenv(config.api_key_env_var, "rotated-test-credential")
            second = await discover_model_limits(config, client)
        assert first.max_context_tokens == 4096
        assert second.max_context_tokens == 8192

    asyncio.run(run())
    assert [request.headers["Authorization"] for request in requests] == [
        "Bearer discovery-test-credential",
        "Bearer rotated-test-credential",
    ]


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/model",
        "/v1",
        "https:///v1",
        "https://model.invalid/v1?key=private-secret",
        "https://model.invalid/v1#private-secret",
        "https://model.invalid:0/v1",
        "https://model.invalid:99999/v1",
        "https://model.invalid:notaport/v1",
        "https://model.invalid/private path",
        " https://model.invalid/v1",
        "https://model.invalid/v1\n",
        "https://model.invalid/\tpath",
    ],
)
def test_invalid_endpoint_urls_are_rejected_without_echoing_them(config, url) -> None:
    with pytest.raises(ValidationError) as caught:
        replace(config, base_url=url)
    assert caught.value.code == "invalid_discovery_config"
    assert "private-secret" not in str(caught.value)


def test_endpoint_userinfo_is_rejected_without_echoing_credentials(config) -> None:
    # Synthetic credentials exist only for this test's execution.
    password = uuid4().hex
    url = f"https://user:{password}@model.invalid/v1"
    with pytest.raises(ValidationError) as error:
        replace(config, base_url=url)
    assert error.value.code == "invalid_discovery_config"
    rendered = str(error.value) + repr(error.value.info.to_dict())
    assert password not in rendered
    assert url not in rendered


def test_plain_http_requires_explicit_opt_in(config) -> None:
    with pytest.raises(ValidationError) as caught:
        replace(config, base_url="http://127.0.0.1:8000/v1")
    assert caught.value.code == "insecure_provider_endpoint"
    assert replace(config, base_url="http://127.0.0.1:8000/v1", allow_http=True).allow_http


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", ""),
        ("model_name", "  "),
        ("model_name", 123),
        ("api_key_env_var", ""),
        ("api_key_env_var", "literal-secret-with-dashes"),
        ("api_key_env_var", "1INVALID"),
        ("timeout_seconds", 0),
        ("timeout_seconds", -1),
        ("timeout_seconds", True),
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", float("inf")),
        ("max_response_bytes", 0),
        ("max_response_bytes", -1),
        ("max_response_bytes", 1024.0),
        ("max_response_bytes", False),
        ("allow_http", "yes"),
    ],
)
def test_invalid_configuration_fails_before_dispatch(config, field, value) -> None:
    with pytest.raises(ValidationError) as caught:
        replace(config, **{field: value})
    assert caught.value.code == "invalid_discovery_config"
    assert "literal-secret-with-dashes" not in str(caught.value)


def test_discovery_rejects_unvalidated_configuration() -> None:
    with pytest.raises(ValidationError) as caught:
        asyncio.run(discover_model_limits({}))
    assert caught.value.code == "invalid_discovery_config"


@pytest.mark.parametrize("field", ["max_context_tokens", "max_output_tokens"])
@pytest.mark.parametrize("value", [True, 0, -1, 1.0, "4096"])
def test_discovered_limits_value_object_preserves_the_positive_integer_contract(field, value) -> None:
    with pytest.raises(ValidationError) as caught:
        DiscoveredModelLimits(**{field: value})
    assert caught.value.code == "invalid_model_metadata"


# The check of a VLM model a plan's request chooses (``check_responses_model``).

RESPONSE = {"object": "response", "status": "completed", "output": []}


def _vlm_endpoint(requests, catalog=(200, _catalog()), answer=(200, RESPONSE)):
    """An endpoint whose ``GET /models`` answers ``catalog`` and ``POST /responses`` ``answer``
    (``(status, JSON body)`` each), recording every request."""

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status, body = catalog if request.url.path.endswith("/models") else answer
        return httpx.Response(status, json=body)

    return handle


def _check(config: ModelDiscoveryConfig, handle) -> None:
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await check_responses_model(config, client)
            assert not client.is_closed

    asyncio.run(run())


def _check_failure(config: ModelDiscoveryConfig, handle) -> KhaiError:
    with pytest.raises(KhaiError) as caught:
        _check(config, handle)
    _assert_safe_failure(caught.value, "discovery-test-credential")
    return caught.value


def test_the_vlm_check_finds_the_model_listed_then_sends_it_the_gap_analysis_request(config) -> None:
    requests = []
    _check(replace(config, base_url=config.base_url + "/"), _vlm_endpoint(requests))

    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", "https://model.example.invalid/v1/models"),
        ("POST", "https://model.example.invalid/v1/responses"),
    ]
    assert all(request.headers["Authorization"] == "Bearer discovery-test-credential" for request in requests)
    body = json.loads(requests[1].content)
    # The Astra gap analysis' request, cut to its shape: one user message with a text and an image.
    assert (body["model"], body["max_output_tokens"]) == ("configured-model", PROBE_OUTPUT_TOKENS)
    (message,) = body["input"]
    assert message["role"] == "user"
    assert [part["type"] for part in message["content"]] == ["input_text", "input_image"]
    assert message["content"][1]["image_url"] == PROBE_IMAGE
    # The API reference requires the image's detail, and a vLLM build refuses an image without it.
    assert message["content"][1]["detail"] == "auto"


def test_a_model_the_catalog_does_not_list_is_refused_with_close_matches_and_never_asked(config) -> None:
    names = ["gcp/google/gemini-3.5-flash", "gcp/google/gemini-3.5-flash-lite", "azure/openai/gpt-6-astra"]
    requests = []
    catalog = (200, {"data": [{"id": name} for name in names]})
    failure = _check_failure(replace(config, model_name="gemini-3.5-flash"), _vlm_endpoint(requests, catalog))

    assert failure.code == "vlm_model_not_found"
    assert failure.detail["close_matches"][0] == "gcp/google/gemini-3.5-flash"  # named without its prefix
    assert "azure/openai/gpt-6-astra" not in failure.detail["close_matches"]
    assert "serves no model 'gemini-3.5-flash'; close matches: gcp/google/gemini-3.5-flash" in failure.message
    assert [request.method for request in requests] == ["GET"]


@pytest.mark.parametrize("status", [404, 405, 501])
def test_an_endpoint_without_a_catalog_is_checked_by_the_models_answer_alone(config, status) -> None:
    requests = []
    _check(config, _vlm_endpoint(requests, catalog=(status, {})))
    assert [request.method for request in requests] == ["GET", "POST"]


@pytest.mark.parametrize(
    ("catalog", "answer", "code", "retryable"),
    [
        ((401, {}), (200, RESPONSE), "vlm_credential_refused", False),
        ((200, _catalog()), (403, {}), "vlm_credential_refused", False),
        ((200, _catalog()), (404, {}), "vlm_responses_unavailable", False),
        ((200, _catalog()), (307, {}), "vlm_responses_unavailable", False),  # redirects are not followed
        ((302, {}), (200, RESPONSE), "vlm_responses_unavailable", False),
        ((200, _catalog()), (400, {}), "vlm_request_refused", False),
        ((200, _catalog()), (422, {}), "vlm_request_refused", False),
        ((200, _catalog()), (429, {}), "vlm_check_unavailable", True),
        ((200, _catalog()), (503, {}), "vlm_check_unavailable", True),
        ((500, {}), (200, RESPONSE), "vlm_check_unavailable", True),
        ((400, {}), (200, RESPONSE), "vlm_check_unavailable", False),
        ((200, {"data": "not a list"}), (200, RESPONSE), "vlm_check_unavailable", False),
    ],
)
def test_each_failure_of_the_vlm_check_says_why_without_the_key(config, catalog, answer, code, retryable):
    failure = _check_failure(config, _vlm_endpoint([], catalog, answer))
    assert (failure.code, failure.info.retryable) == (code, retryable)
    assert "https://model.example.invalid/v1" in failure.message


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ({"choices": []}, "vlm_responses_unavailable"),  # a Chat Completions answer
        ({"object": "response", "status": "failed", "output": []}, "vlm_request_refused"),
        ({"object": "response", "output": [], "error": {"code": "server_error"}}, "vlm_request_refused"),
    ],
)
def test_an_answer_that_is_not_a_responses_api_answer_fails_the_check(config, answer, code) -> None:
    assert _check_failure(config, _vlm_endpoint([], answer=(200, answer))).code == code


def test_an_incomplete_answer_passes_the_check(config) -> None:
    """A reasoning model may spend the probe's few output tokens before it answers: it still answered."""
    incomplete = {"object": "response", "status": "incomplete", "output": []}
    _check(config, _vlm_endpoint([], answer=(200, incomplete)))


def test_the_responses_error_body_is_never_read(config) -> None:
    stream = _Chunks(b"private-response-body discovery-test-credential")

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=_catalog())
        return httpx.Response(400, stream=stream)

    failure = _check_failure(config, handle)
    assert failure.code == "vlm_request_refused"
    _assert_safe_failure(failure, "private-response-body")
    assert (stream.reads, stream.closed) == (0, True)


@pytest.mark.parametrize("exception", [httpx.ConnectError, httpx.ReadError, httpx.ReadTimeout])
def test_vlm_check_transport_failures_are_retryable_and_sanitized(config, exception) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise exception("private-response-body discovery-test-credential", request=request)

    failure = _check_failure(config, handle)
    assert (failure.code, failure.info.retryable) == ("vlm_check_unavailable", True)
    _assert_safe_failure(failure, "private-response-body")


def test_the_vlm_check_needs_the_key_before_it_sends_anything(config, monkeypatch) -> None:
    monkeypatch.delenv("KHAI_TEST_DISCOVERY_KEY")
    requests = []
    assert _check_failure(config, _vlm_endpoint(requests)).code == "credential_unavailable"
    assert requests == []


def test_an_endpoint_that_needs_no_key_is_checked_without_one(config, monkeypatch) -> None:
    """No credential reference: neither request carries an Authorization header, and a refusal says
    that no key was sent."""
    monkeypatch.delenv("KHAI_TEST_DISCOVERY_KEY")
    local = "http://vlm.example.invalid:8000/v1"
    keyless = replace(config, api_key_env_var=None, base_url=local, allow_http=True)
    requests = []
    _check(keyless, _vlm_endpoint(requests))
    assert [request.method for request in requests] == ["GET", "POST"]
    assert all("Authorization" not in request.headers for request in requests)

    refused = _check_failure(keyless, _vlm_endpoint([], catalog=(401, {})))
    assert refused.code == "vlm_credential_refused"
    assert "refused a request without a key" in refused.message


@pytest.mark.parametrize("name", ["", "1BAD", "has space", 3])
def test_a_credential_reference_names_an_environment_variable_or_is_none(config, name) -> None:
    with pytest.raises(ValidationError) as refused:
        replace(config, api_key_env_var=name)
    assert refused.value.code == "invalid_discovery_config"
