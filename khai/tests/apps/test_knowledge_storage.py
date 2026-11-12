# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage Controller composition for RAG source acquisition; no external service."""

import asyncio
import hashlib
import io
import json
from unittest.mock import AsyncMock, patch

import pytest
from khai.core.contracts.storage_objects import StorageObject
from khai.core.errors import (
    CapabilityError,
    NotFoundError,
    ProviderError,
    ValidationError,
)

from khai.apps.bootstrap.knowledge_sources import (
    read_local_sources,
    read_storage_sources,
)
from khai.apps.cli.main import main
from test_knowledge import Embeddings, environment

PAYLOAD = b"# Detection\n\nUse representative labelled images.\n"


class SourceStorage:
    async def download(self, key, destination):
        destination.write_bytes(PAYLOAD)
        return StorageObject(
            key=key, size_bytes=len(PAYLOAD), etag="not-a-content-hash"
        )

    async def upload(self, source, key):
        raise AssertionError("source acquisition must not upload")

    async def list(self, query):
        raise AssertionError("source acquisition must not enumerate unrequested data")


def settings():
    return {
        "KHAI_RAG_STORAGE_ENDPOINT": "https://storage.example.invalid",
        "KHAI_RAG_STORAGE_BUCKET": "reviewed-docs",
        "KHAI_RAG_STORAGE_SOURCE_NAMESPACE": "docs/production",
        "KHAI_RAG_STORAGE_ACCESS_KEY_ENV_VAR": "RAG_TEST_ACCESS",
        "KHAI_RAG_STORAGE_SECRET_KEY_ENV_VAR": "RAG_TEST_SECRET",
        "RAG_TEST_ACCESS": "test-access",
        "RAG_TEST_SECRET": "test-secret",
    }


def per_call_settings():
    return {
        "endpoint_url": "https://per-call.example.invalid",
        "bucket": "per-call-docs",
        "access_key_id": "per-call-access",
        "secret_access_key": "per-call-secret",
        "region": "us-west-2",
        "addressing_style": "virtual",
    }


def per_call_flags():
    return [
        "--s3-endpoint",
        "https://per-call.example.invalid",
        "--s3-bucket",
        "per-call-docs",
        "--s3-access-key-id",
        "per-call-access",
        "--s3-secret-access-key",
        "per-call-secret",
        "--s3-region",
        "us-west-2",
        "--s3-addressing-style",
        "virtual",
        "--source-namespace",
        "docs/per-call",
    ]


def test_storage_source_build_uses_controller_then_the_same_snapshot_workflow(tmp_path):
    controller = AsyncMock()
    controller.create_storage.return_value = SourceStorage()
    out, err = io.StringIO(), io.StringIO()
    with (
        patch(
            "khai.integrations.storage.s3.S3StorageController", return_value=controller
        ),
        patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(return_value=Embeddings()),
        ),
    ):
        code = main(
            [
                "knowledge",
                "build",
                "--storage-key",
                "guides/detection.md",
                "--expected-sha256",
                hashlib.sha256(PAYLOAD).hexdigest(),
                "--collection",
                "cv-docs",
                "--snapshot",
                "s1",
                "--approved-by",
                "reviewer",
            ],
            environment={**environment(tmp_path), **settings()},
            stdout=out,
            stderr=err,
        )
    assert code == 0, err.getvalue()
    assert json.loads(out.getvalue())["record_count"] > 0
    config = controller.create_storage.await_args.args[0]
    assert (
        config.bucket == "reviewed-docs" and config.max_object_bytes == 20 * 1024 * 1024
    )
    assert "test-secret" not in repr(config)
    controller.close.assert_awaited_once()


def test_cli_accepts_complete_per_call_storage_without_environment_credentials(
    tmp_path,
):
    controller = AsyncMock()
    controller.create_storage.return_value = SourceStorage()
    out, err = io.StringIO(), io.StringIO()
    with (
        patch(
            "khai.integrations.storage.s3.S3StorageController", return_value=controller
        ),
        patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(return_value=Embeddings()),
        ),
    ):
        code = main(
            [
                "knowledge",
                "build",
                "--storage-key",
                "guide.md",
                "--collection",
                "cv-docs",
                "--snapshot",
                "s1",
                "--approved-by",
                "reviewer",
                *per_call_flags(),
            ],
            environment=environment(tmp_path),
            stdout=out,
            stderr=err,
        )
    assert code == 0, err.getvalue()
    assert json.loads(out.getvalue())["record_count"] > 0
    config = controller.create_storage.await_args.args[0]
    assert config.bucket == "per-call-docs"
    assert config.region == "us-west-2" and config.addressing_style == "virtual"
    assert config.max_object_bytes == 20 * 1024 * 1024
    assert "per-call-secret" not in out.getvalue() + err.getvalue() + repr(config)
    controller.close.assert_awaited_once()


def test_per_call_storage_overrides_environment_as_a_complete_configuration():
    async def exercise():
        controller = AsyncMock()
        controller.create_storage.return_value = SourceStorage()
        with patch(
            "khai.integrations.storage.s3.S3StorageController", return_value=controller
        ):
            sources = await read_storage_sources(
                ("guide.md",),
                settings(),
                storage_values=per_call_settings(),
                source_namespace="docs/per-call/",
                expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            )
        config = controller.create_storage.await_args.args[0]
        assert config.endpoint_url == "https://per-call.example.invalid"
        assert config.bucket == "per-call-docs" and config.region == "us-west-2"
        assert sources[0].source_id == "docs/per-call/guide.md"
        assert sources[0].source_version == hashlib.sha256(PAYLOAD).hexdigest()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("source_args", "storage_args", "expected_code"),
    [
        (
            ["--storage-key", "guide.md"],
            ["--s3-secret-access-key", "private-value"],
            "missing_rag_storage_setting",
        ),
        (
            ["--storage-key", "guide.md"],
            ["--s3-allow-http"],
            "missing_rag_storage_setting",
        ),
        (["--source", "guide.md"], per_call_flags(), "unused_storage_settings"),
    ],
)
def test_incomplete_or_unused_per_call_settings_fail_before_opening_providers(
    tmp_path, source_args, storage_args, expected_code
):
    err = io.StringIO()
    with (
        patch("khai.integrations.storage.s3.S3StorageController") as controller,
        patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(),
        ) as embeddings,
    ):
        code = main(
            [
                "knowledge",
                "build",
                *source_args,
                "--collection",
                "cv-docs",
                "--snapshot",
                "s1",
                "--approved-by",
                "reviewer",
                *storage_args,
            ],
            environment={**environment(tmp_path), **settings()},
            stderr=err,
        )
    assert code != 0 and expected_code in err.getvalue()
    assert "private-value" not in err.getvalue()
    controller.assert_not_called()
    embeddings.assert_not_awaited()


def test_per_call_http_requires_its_own_opt_in_even_when_environment_allows_http():
    async def exercise():
        controller = AsyncMock()
        controller.create_storage.return_value = SourceStorage()
        values = {
            **per_call_settings(),
            "endpoint_url": "http://per-call.example.invalid",
        }
        with patch(
            "khai.integrations.storage.s3.S3StorageController", return_value=controller
        ) as factory:
            with pytest.raises(ValidationError, match="HTTP storage"):
                await read_storage_sources(
                    ("guide.md",),
                    {**settings(), "KHAI_RAG_STORAGE_ALLOW_HTTP": "true"},
                    storage_values=values,
                    source_namespace="docs/per-call",
                )
            factory.assert_not_called()
            sources = await read_storage_sources(
                ("guide.md",),
                {},
                storage_values=values,
                source_namespace="docs/per-call",
                allow_http=True,
            )
        assert sources[0].data == PAYLOAD
        controller.close.assert_awaited_once()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "field,value", [("bucket", "private-bad-bucket?"), ("region", "private region")]
)
def test_per_call_config_uses_shared_safe_validation(field, value):
    async def exercise():
        with patch("khai.integrations.storage.s3.S3StorageController") as factory:
            with pytest.raises(ValidationError) as caught:
                await read_storage_sources(
                    ("guide.md",),
                    {},
                    storage_values={**per_call_settings(), field: value},
                    source_namespace="docs/per-call",
                )
            assert caught.value.code == "invalid_storage_config"
            assert f"Invalid S3 {field}" in str(caught.value)
            assert value not in str(caught.value)
            factory.assert_not_called()

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["unavailable", "download", "cancelled"])
def test_storage_controller_is_closed_after_all_failed_acquisition_outcomes(failure):
    async def exercise():
        storage = SourceStorage()
        expected = ProviderError
        if failure == "download":
            storage.download = AsyncMock(
                side_effect=NotFoundError("missing", "Missing source")
            )
            expected = NotFoundError
        elif failure == "cancelled":
            storage.download = AsyncMock(side_effect=asyncio.CancelledError)
            expected = asyncio.CancelledError
        controller = AsyncMock()
        controller.create_storage.return_value = (
            None if failure == "unavailable" else storage
        )
        with (
            patch(
                "khai.integrations.storage.s3.S3StorageController",
                return_value=controller,
            ),
            pytest.raises(expected),
        ):
            await read_storage_sources(("guide.md",), settings())
        controller.close.assert_awaited_once()

    asyncio.run(exercise())


def test_missing_storage_configuration_fails_before_creating_controller():
    async def exercise():
        with patch("khai.integrations.storage.s3.S3StorageController") as factory:
            with pytest.raises(ValidationError):
                await read_storage_sources(("guide.md",), {})
            factory.assert_not_called()

    asyncio.run(exercise())


def test_http_storage_requires_explicit_opt_in():
    async def exercise():
        config = {
            **settings(),
            "KHAI_RAG_STORAGE_ENDPOINT": "http://storage.example.invalid",
        }
        with patch("khai.integrations.storage.s3.S3StorageController") as factory:
            with pytest.raises(ValidationError, match="HTTP storage"):
                await read_storage_sources(("guide.md",), config)
            factory.assert_not_called()

    asyncio.run(exercise())


def test_malformed_endpoint_is_a_safe_typed_cli_error_and_does_not_open_controller(
    tmp_path,
):
    environment_values = {
        **environment(tmp_path),
        **settings(),
        "KHAI_RAG_STORAGE_ENDPOINT": "https://[bad-secret-host",
    }
    error = io.StringIO()
    with (
        patch("khai.integrations.storage.s3.S3StorageController") as controller,
        patch(
            "khai.integrations.knowledge.embeddings.LocalCPUEmbeddingProvider.open",
            new=AsyncMock(return_value=Embeddings()),
        ),
    ):
        code = main(
            [
                "knowledge",
                "build",
                "--storage-key",
                "guide.md",
                "--collection",
                "cv-docs",
                "--snapshot",
                "s1",
                "--approved-by",
                "reviewer",
            ],
            environment=environment_values,
            stderr=error,
        )
    assert code != 0 and "invalid_storage_config" in error.getvalue()
    assert (
        "bad-secret-host" not in error.getvalue()
        and "Traceback" not in error.getvalue()
    )
    controller.assert_not_called()


def test_storage_source_identity_is_explicit_and_version_is_actual_download_digest():
    async def exercise():
        controller = AsyncMock()
        controller.create_storage.return_value = SourceStorage()
        with patch(
            "khai.integrations.storage.s3.S3StorageController", return_value=controller
        ):
            result = await read_storage_sources(("guide.md",), settings())
        assert result[0].source_id == "docs/production/guide.md"
        assert result[0].source_version == hashlib.sha256(PAYLOAD).hexdigest()

    asyncio.run(exercise())


def test_source_count_is_rejected_before_any_read(tmp_path):
    async def exercise():
        with (
            patch("khai.integrations.knowledge.workflow.MAX_BUILD_SOURCES", 1),
            patch(
                "khai.integrations.knowledge.sources.read_local_source", new=AsyncMock()
            ) as reader,
            pytest.raises(CapabilityError, match="source count"),
        ):
            await read_local_sources((tmp_path / "one.md", tmp_path / "two.md"))
        reader.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("remote", [False, True])
def test_incremental_source_byte_limit_stops_before_reading_remaining_inputs(
    tmp_path, remote
):
    from khai.integrations.knowledge.sources import SourceInput

    async def exercise():
        source = SourceInput(
            source_id="source", source_version="1", name="guide.md", data=b"12345678"
        )
        reader = AsyncMock(return_value=source)
        controller = AsyncMock()
        controller.create_storage.return_value = SourceStorage()
        with (
            patch("khai.integrations.knowledge.workflow.MAX_BUILD_SOURCE_BYTES", 10),
            patch("khai.integrations.knowledge.sources.read_local_source", new=reader),
            patch(
                "khai.integrations.knowledge.storage_sources.StorageSourceReader.read",
                new=reader,
            ),
            patch(
                "khai.integrations.storage.s3.S3StorageController",
                return_value=controller,
            ),
            pytest.raises(CapabilityError, match="byte total"),
        ):
            if remote:
                await read_storage_sources(("one.md", "two.md", "three.md"), settings())
            else:
                await read_local_sources(
                    tuple(tmp_path / f"{name}.md" for name in ("one", "two", "three"))
                )
        assert reader.await_count == 2
        if remote:
            controller.close.assert_awaited_once()

    asyncio.run(exercise())


def test_local_source_home_expansion_applies_to_both_read_and_citation(
    monkeypatch, tmp_path
):
    from pathlib import Path

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "guide.md").write_bytes(PAYLOAD)
    sources = asyncio.run(read_local_sources((Path("~/guide.md"),)))
    assert sources[0].data == PAYLOAD
    assert sources[0].source_id == (tmp_path / "guide.md").as_uri()
