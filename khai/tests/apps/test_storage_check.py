# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`khai storage check`: S3 settings from flags, the round-trip check and the CLI command."""

import asyncio
import io
import unittest
from pathlib import Path
from unittest import mock

from khai.core.contracts.storage_objects import StorageObject
from khai.core.errors import ProviderError, ValidationError

from khai.apps.cli.main import main
from khai.apps.config.storage import s3_config
from khai.apps.host.storage_check import CHECK_PREFIX, run_storage_check
from apps_support import TemporaryDirectoryMixin

SETTINGS = {
    "endpoint_url": "http://storage-host.invalid:9000",
    "bucket": "check-bucket",
    "access_key_id": "check-key-id",
    "secret_access_key": "check-secret-value",
}
FLAGS = [
    "--s3-endpoint",
    "http://storage-host.invalid:9000",
    "--s3-bucket",
    "check-bucket",
    "--s3-access-key-id",
    "check-key-id",
    "--s3-secret-access-key",
    "check-secret-value",
]


class MemoryStorage:
    def __init__(self, corrupt: bool = False) -> None:
        self.objects: dict[str, bytes] = {}
        self.corrupt = corrupt

    async def upload(self, source: Path, key: str) -> StorageObject:
        self.objects[key] = source.read_bytes()
        return StorageObject(key=key, size_bytes=len(self.objects[key]))

    async def download(self, key: str, destination: Path) -> StorageObject:
        data = self.objects[key]
        destination.write_bytes(data + b"!" if self.corrupt else data)
        return StorageObject(key=key, size_bytes=len(data))


class FakeController:
    def __init__(self, storage: MemoryStorage | None) -> None:
        self.storage = storage
        self.configs: list[object] = []
        self.closed = 0

    async def create_storage(self, config: object) -> MemoryStorage | None:
        self.configs.append(config)
        return self.storage

    async def close(self) -> None:
        self.closed += 1


class S3SettingsTests(unittest.TestCase):
    def test_required_settings_build_a_config_with_defaults(self):
        config = s3_config({**SETTINGS, "region": None, "addressing_style": None})

        self.assertEqual(config.bucket, "check-bucket")
        self.assertEqual(
            (config.region, config.addressing_style), ("us-east-1", "path")
        )
        self.assertEqual(config.secret_access_key.reveal(), "check-secret-value")

    def test_optional_settings_are_applied(self):
        config = s3_config({**SETTINGS, "region": "eu-west-1", "addressing_style": "virtual"})

        self.assertEqual(
            (config.region, config.addressing_style), ("eu-west-1", "virtual")
        )

    def test_invalid_settings_name_the_field_and_rule_without_echoing_values(self):
        for field, value, rule in (
            ("bucket", "khai_bucket", "lowercase letters, digits, dots and hyphens"),
            ("endpoint_url", "ftp://storage.invalid", "http:// or https:// URL"),
            ("region", "EU_WEST", "lowercase letters, digits and hyphens"),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError) as caught:
                s3_config({**SETTINGS, field: value})
            self.assertEqual(caught.exception.code, "invalid_storage_config")
            self.assertEqual(caught.exception.info.details, {"field": field})
            self.assertIn(f"Invalid S3 {field}: use", caught.exception.info.message)
            self.assertIn(rule, caught.exception.info.message)
            self.assertNotIn(value, str(caught.exception))
            self.assertNotIn("check-secret-value", str(caught.exception))


class StorageCheckTests(unittest.TestCase):
    def test_round_trip_uploads_downloads_and_closes(self):
        storage = MemoryStorage()
        controller = FakeController(storage)
        config = s3_config(SETTINGS)

        result = asyncio.run(run_storage_check(controller, config))

        self.assertTrue(result.key.startswith(CHECK_PREFIX))
        self.assertEqual(list(storage.objects), [result.key])
        self.assertEqual(result.size_bytes, len(storage.objects[result.key]))
        self.assertEqual((controller.configs, controller.closed), ([config], 1))

    def test_no_storage_is_a_provider_error(self):
        controller = FakeController(None)

        with self.assertRaises(ProviderError) as caught:
            asyncio.run(
                run_storage_check(controller, s3_config(SETTINGS))
            )

        self.assertEqual(caught.exception.code, "storage_unavailable_for_check")
        self.assertEqual(controller.closed, 0)

    def test_differing_download_is_reported_and_the_controller_closed(self):
        controller = FakeController(MemoryStorage(corrupt=True))

        with self.assertRaises(ProviderError) as caught:
            asyncio.run(
                run_storage_check(controller, s3_config(SETTINGS))
            )

        self.assertEqual(caught.exception.code, "storage_check_mismatch")
        self.assertEqual(controller.closed, 1)


class StorageCheckCommandTests(TemporaryDirectoryMixin, unittest.TestCase):
    def run_command(self, arguments, controller):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("khai.apps.cli.main._storage_controller", return_value=controller):
            code = main(["storage", "check", *arguments], environment={}, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def test_settings_come_from_the_flags_and_secrets_are_not_printed(self):
        controller = FakeController(MemoryStorage())

        code, out, err = self.run_command([*FLAGS, "--s3-region", "eu-west-1"], controller)

        self.assertEqual(code, 0)
        self.assertIn("ok: uploaded and downloaded", out)
        self.assertEqual((controller.configs[0].bucket, controller.configs[0].region), ("check-bucket", "eu-west-1"))
        self.assertNotIn("check-secret-value", out + err)
        self.assertNotIn("check-key-id", out + err)

    def test_the_environment_and_env_file_are_not_read(self):
        env_file = self.directory / ".env"
        env_file.write_text("KHAI_S3_BUCKET=from-env-file\n", encoding="utf-8")
        controller = FakeController(MemoryStorage())
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("khai.apps.cli.main._storage_controller", return_value=controller):
            main(
                ["storage", "check", *FLAGS],
                environment={"KHAI_ENV_FILE": str(env_file), "KHAI_S3_BUCKET": "from-environment"},
                stdout=out,
                stderr=err,
            )
        self.assertEqual(controller.configs[0].bucket, "check-bucket")

    def test_a_missing_flag_is_a_usage_error(self):
        with mock.patch("sys.stderr", io.StringIO()) as usage, self.assertRaises(SystemExit) as caught:
            main(["storage", "check", *FLAGS[:-2]], environment={})
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--s3-secret-access-key", usage.getvalue())

    def test_an_invalid_bucket_is_named_on_the_command_line(self):
        flags = [*FLAGS[:2], "--s3-bucket", "khai_bucket", *FLAGS[4:]]
        code, _, err = self.run_command(flags, FakeController(MemoryStorage()))

        self.assertEqual(code, 1)
        self.assertIn("error [invalid_storage_config]: Invalid S3 bucket: use 3-63 lowercase letters", err)

    def test_unavailable_storage_exits_with_the_error_code(self):
        code, _, err = self.run_command(FLAGS, FakeController(None))

        self.assertEqual(code, 1)
        self.assertIn("error [storage_unavailable_for_check]", err)


if __name__ == "__main__":
    unittest.main()
