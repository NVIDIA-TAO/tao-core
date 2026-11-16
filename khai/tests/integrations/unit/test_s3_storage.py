# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 storage provider: config safety, controller lifecycle, transfers, listing and error mapping.

No network is used. Behavior is driven through a hand-written in-memory client injected via
``client_factory``; botocore's Stubber on an offline client proves the requests we build are
valid against the S3 service model.
"""

import asyncio
import base64
import copy
import dataclasses
import importlib
import json
import logging
import os
import pickle
import stat
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.storage_objects import StorageListing, StorageListQuery, StorageObject
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.core.interfaces.storage import Storage, StorageConfig, StorageController
from khai.core.telemetry import TelemetryRecorder

boto3 = pytest.importorskip("boto3")

import botocore.loaders  # noqa: E402
import botocore.session  # noqa: E402
import urllib3  # noqa: E402
from boto3.exceptions import S3UploadFailedError  # noqa: E402
from botocore import exceptions as botocore_exceptions  # noqa: E402
from botocore.retries import standard as standard_retries  # noqa: E402
from botocore.stub import Stubber  # noqa: E402

import khai.integrations.storage as storage_package  # noqa: E402
from khai.integrations.storage import s3  # noqa: E402
from khai.integrations.storage.s3 import (  # noqa: E402
    RedactedSecret,
    S3Storage,
    S3StorageConfig,
    S3StorageController,
    build_boto3_client,
)
from khai.integrations.storage.s3_errors import map_s3_error  # noqa: E402
from khai.integrations.storage.s3_worker import (  # noqa: E402
    TransferCancelled,
    run_cooperatively,
    settle,
)

BUCKET = "test-bucket"
ENDPOINT = "http://storage-host.invalid:9000"
KEY_ID = "test-key-id-0001"
SECRET = "test-secret-value-0002"
PROVIDER_LEAKS = ("storage-host.invalid", "req-4711", "raw provider text")
FIXED_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
LAYOUT = {
    "readme.txt": b"r",
    "data/": b"",
    "data/a.bin": b"aa",
    "data/b.bin": b"bbb",
    "data/sub/c.bin": b"c",
    "data/sub/deep/d.bin": b"d",
    "other/x": b"x",
}


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def make_config(**overrides: Any) -> S3StorageConfig:
    fields: dict[str, Any] = {
        "endpoint_url": ENDPOINT,
        "bucket": BUCKET,
        "access_key_id": KEY_ID,
        "secret_access_key": SECRET,
    }
    fields.update(overrides)
    return S3StorageConfig(**fields)


def client_error(code: str, status: int = 400, message: str | None = None) -> Exception:
    text = message or "raw provider text http://storage-host.invalid:9000 req-4711"
    response = {
        "Error": {"Code": code, "Message": text},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }
    return botocore_exceptions.ClientError(response, "Operation")


def error_of(action: Callable[[], Any]) -> KhaiError:
    try:
        action()
    except KhaiError as error:
        return error
    raise AssertionError("expected a KhaiError")


def assert_sanitized(error: KhaiError, *secrets: str) -> None:
    """The error carries no provider text, credential or given secret, and no exception chain."""
    visible = " ".join([str(error), error.message, repr(error), str(dict(error.detail))])
    for marker in (*PROVIDER_LEAKS, KEY_ID, SECRET, *secrets):
        assert marker not in visible
    assert error.__cause__ is None
    assert error.__context__ is None


def directory_view(directory: Path) -> dict[str, int]:
    return {entry.name: stat.S_IMODE(entry.stat().st_mode) for entry in directory.iterdir()}


@dataclass
class StoredObject:
    data: bytes
    etag: str = '"etag-1"'
    last_modified: datetime = FIXED_TIME


@dataclass
class FakeS3:
    """In-memory S3 client implementing only the calls the provider makes."""

    bucket: str = BUCKET
    bucket_exists: bool = True
    objects: dict[str, StoredObject] = field(default_factory=dict)
    transfer_mode: str = "normal"
    size_skew: int = 0
    short_write: bool = False
    head_patch: dict[str, Any] = field(default_factory=dict)
    close_error: BaseException | None = None
    closed: int = 0
    aborted: bool = False
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    download_targets: list[Path] = field(default_factory=list)
    staging_views: list[dict[str, int]] = field(default_factory=list)
    staging_seekable: list[bool] = field(default_factory=list)
    during_transfer: Callable[[], None] | None = None
    entered: threading.Event = field(default_factory=threading.Event)
    gate: threading.Event = field(default_factory=threading.Event)
    gated_calls: frozenset[str] = frozenset()
    _failures: dict[str, list[BaseException]] = field(default_factory=dict)

    @classmethod
    def with_layout(cls, layout: dict[str, bytes], **settings: Any) -> "FakeS3":
        return cls(objects={key: StoredObject(data) for key, data in layout.items()}, **settings)

    def fail(self, method: str, error: BaseException, times: int = 1) -> None:
        self._failures.setdefault(method, []).extend([error] * times)

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def arguments_of(self, method: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == method]

    def _enter(self, method: str, arguments: dict[str, Any]) -> None:
        self.calls.append((method, dict(arguments)))
        assert arguments.get("Bucket") == self.bucket
        if method in self.gated_calls:
            self.entered.set()
            assert self.gate.wait(timeout=2)
        pending = self._failures.get(method)
        if pending:
            raise pending.pop(0)

    def close(self) -> None:
        self.closed += 1
        self.events.append("client closed")
        if self.close_error is not None:
            raise self.close_error

    def head_bucket(self, **arguments: Any) -> dict[str, Any]:
        self._enter("head_bucket", arguments)
        if not self.bucket_exists:
            raise client_error("404", 404)
        return {}

    def create_bucket(self, **arguments: Any) -> dict[str, Any]:
        self._enter("create_bucket", arguments)
        if self.bucket_exists:
            raise client_error("BucketAlreadyOwnedByYou", 409)
        self.bucket_exists = True
        return {}

    def head_object(self, **arguments: Any) -> dict[str, Any]:
        self._enter("head_object", arguments)
        stored = self.objects.get(arguments["Key"])
        if stored is None:
            raise client_error("404", 404)
        head = {
            "ContentLength": len(stored.data) + self.size_skew,
            "ETag": stored.etag,
            "LastModified": stored.last_modified,
        }
        return {**head, **self.head_patch}

    def list_objects_v2(self, **arguments: Any) -> dict[str, Any]:
        self._enter("list_objects_v2", arguments)
        if not self.bucket_exists:
            raise client_error("NoSuchBucket", 404)
        entries = self._listing_entries(arguments.get("Prefix", ""), arguments.get("Delimiter"))
        start = int(arguments.get("ContinuationToken", "tok-0").removeprefix("tok-"))
        end = start + arguments["MaxKeys"]
        page = entries[start:end]
        response: dict[str, Any] = {"IsTruncated": end < len(entries), "KeyCount": len(page)}
        contents = [self._content_entry(name) for kind, name in page if kind == "content"]
        prefixes = [{"Prefix": name} for kind, name in page if kind == "prefix"]
        if contents:
            response["Contents"] = contents
        if prefixes:
            response["CommonPrefixes"] = prefixes
        if response["IsTruncated"]:
            response["NextContinuationToken"] = f"tok-{end}"
        return response

    def _listing_entries(self, prefix: str, delimiter: str | None) -> list[tuple[str, str]]:
        found: dict[str, tuple[str, str]] = {}
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            if delimiter and delimiter in rest:
                folder = prefix + rest.split(delimiter)[0] + delimiter
                found.setdefault(folder, ("prefix", folder))
            else:
                found[key] = ("content", key)
        return [found[name] for name in sorted(found)]

    def _content_entry(self, key: str) -> dict[str, Any]:
        stored = self.objects[key]
        return {
            "Key": key,
            "Size": len(stored.data),
            "ETag": stored.etag,
            "LastModified": stored.last_modified,
        }

    def upload_file(self, **arguments: Any) -> None:
        try:
            self._enter("upload_file", arguments)
            data = Path(arguments["Filename"]).read_bytes()
            self._move_bytes(arguments["Callback"], len(data))
            self.objects[arguments["Key"]] = StoredObject(data)
        finally:
            self.events.append("transfer finished")

    def download_fileobj(self, **arguments: Any) -> None:
        try:
            self._receive(arguments)
        finally:
            self.events.append("transfer finished")

    def _receive(self, arguments: dict[str, Any]) -> None:
        staging = arguments["Fileobj"]
        self.download_targets.append(Path(staging.name))
        self.staging_seekable.append(staging.seekable())
        staging.write(b"partial")
        staging.flush()
        self.staging_views.append(directory_view(Path(staging.name).parent))
        self._enter("download_fileobj", arguments)
        data = self.objects[arguments["Key"]].data
        self._move_bytes(arguments["Callback"], len(data))
        staging.seek(0)
        staging.truncate()
        staging.write(data[:-1] if self.short_write else data)

    def _move_bytes(self, callback: Callable[[int], None], length: int) -> None:
        self.entered.set()
        if self.during_transfer is not None:
            self.during_transfer()
        if self.transfer_mode == "gate":
            self.gate.wait(timeout=2)
        elif self.transfer_mode == "stream":
            self._stream_until_aborted(callback)
        elif length:
            callback(length)

    def _stream_until_aborted(self, callback: Callable[[int], None]) -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                callback(1)
            except BaseException:
                self.aborted = True
                raise
            time.sleep(0.001)
        raise AssertionError("the transfer was never aborted")


class Factory:
    def __init__(self, client: Any, delay_seconds: float = 0) -> None:
        self.client = client
        self.delay_seconds = delay_seconds
        self.configs: list[S3StorageConfig] = []

    def __call__(self, config: S3StorageConfig) -> Any:
        self.configs.append(config)
        time.sleep(self.delay_seconds)
        return self.client


def storage_for(fake: FakeS3, **overrides: Any) -> S3Storage:
    return S3Storage(fake, make_config(**overrides))


def source_file(directory: Path, data: bytes = b"payload") -> Path:
    path = directory / "source.bin"
    path.write_bytes(data)
    return path


def keys_of(listing: StorageListing) -> list[str]:
    return [stored.key for stored in listing.objects]


async def read_all_pages(storage: S3Storage, **query: Any) -> list[StorageListing]:
    pages: list[StorageListing] = []
    cursor = None
    while len(pages) < 20:
        listing = await storage.list(StorageListQuery(cursor=cursor, **query))
        pages.append(listing)
        cursor = listing.next_cursor
        if cursor is None:
            return pages
    raise AssertionError("pagination did not finish")


async def wait_until_set(event: threading.Event) -> None:
    deadline = time.monotonic() + 2
    while not event.is_set():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.001)


INVALID_CONFIGS = {
    "endpoint_scheme": ("endpoint_url", {"endpoint_url": "ftp://storage-host.invalid"}),
    "endpoint_no_scheme": ("endpoint_url", {"endpoint_url": "storage-host.invalid:9000"}),
    "endpoint_no_host": ("endpoint_url", {"endpoint_url": "http://"}),
    "endpoint_userinfo": ("endpoint_url", {"endpoint_url": "http://user:pw@storage-host.invalid"}),
    "endpoint_query": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid?x=1"}),
    "endpoint_empty_query": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid/?"}),
    "endpoint_fragment": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid#frag"}),
    "endpoint_path": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid/prefix"}),
    "endpoint_double_slash": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid//"}),
    "endpoint_space": ("endpoint_url", {"endpoint_url": "http://storage host.invalid"}),
    "endpoint_leading_space": ("endpoint_url", {"endpoint_url": " http://storage-host.invalid"}),
    "endpoint_newline": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid\n"}),
    "endpoint_control": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid\x00"}),
    "endpoint_bad_port": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid:99999"}),
    "endpoint_text_port": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid:abc"}),
    "endpoint_backslash": (
        "endpoint_url",
        {"endpoint_url": "http://storage-host.invalid\\evil.invalid"},
    ),
    "endpoint_angle": ("endpoint_url", {"endpoint_url": "http://storage-host.invalid<x>"}),
    "endpoint_quote": ("endpoint_url", {"endpoint_url": 'http://storage-host"invalid'}),
    "endpoint_brace": ("endpoint_url", {"endpoint_url": "http://{storage-host}.invalid"}),
    "endpoint_pipe": ("endpoint_url", {"endpoint_url": "http://storage|host.invalid"}),
    "endpoint_percent": ("endpoint_url", {"endpoint_url": "http://storage%2ehost.invalid"}),
    "endpoint_backtick": ("endpoint_url", {"endpoint_url": "http://storage`host.invalid"}),
    "endpoint_caret": ("endpoint_url", {"endpoint_url": "http://storage^host.invalid"}),
    "endpoint_empty": ("endpoint_url", {"endpoint_url": ""}),
    "endpoint_none": ("endpoint_url", {"endpoint_url": None}),
    "endpoint_not_text": ("endpoint_url", {"endpoint_url": 9000}),
    "bucket_too_short": ("bucket", {"bucket": "ab"}),
    "bucket_too_long": ("bucket", {"bucket": "a" * 64}),
    "bucket_uppercase": ("bucket", {"bucket": "Test-bucket"}),
    "bucket_leading_hyphen": ("bucket", {"bucket": "-test"}),
    "bucket_trailing_hyphen": ("bucket", {"bucket": "test-"}),
    "bucket_leading_dot": ("bucket", {"bucket": ".test"}),
    "bucket_trailing_dot": ("bucket", {"bucket": "test."}),
    "bucket_double_dot": ("bucket", {"bucket": "te..st"}),
    "bucket_underscore": ("bucket", {"bucket": "test_bucket"}),
    "bucket_space": ("bucket", {"bucket": "test bucket"}),
    "bucket_empty": ("bucket", {"bucket": ""}),
    "bucket_none": ("bucket", {"bucket": None}),
    "key_id_empty": ("access_key_id", {"access_key_id": ""}),
    "key_id_blank": ("access_key_id", {"access_key_id": "   "}),
    "key_id_inner_space": ("access_key_id", {"access_key_id": "key id"}),
    "key_id_control": ("access_key_id", {"access_key_id": "key\x00id"}),
    "key_id_too_long": ("access_key_id", {"access_key_id": "k" * 1025}),
    "key_id_none": ("access_key_id", {"access_key_id": None}),
    "secret_empty": ("secret_access_key", {"secret_access_key": ""}),
    "secret_blank": ("secret_access_key", {"secret_access_key": "   "}),
    "secret_inner_space": ("secret_access_key", {"secret_access_key": "sec ret"}),
    "secret_too_long": ("secret_access_key", {"secret_access_key": "s" * 1025}),
    "secret_none": ("secret_access_key", {"secret_access_key": None}),
    "region_empty": ("region", {"region": ""}),
    "region_uppercase": ("region", {"region": "US-East-1"}),
    "region_underscore": ("region", {"region": "us_east_1"}),
    "addressing_unknown": ("addressing_style", {"addressing_style": "dns"}),
    "addressing_case": ("addressing_style", {"addressing_style": "PATH"}),
    "connect_timeout_zero": ("connect_timeout_seconds", {"connect_timeout_seconds": 0}),
    "connect_timeout_negative": ("connect_timeout_seconds", {"connect_timeout_seconds": -1}),
    "connect_timeout_nan": ("connect_timeout_seconds", {"connect_timeout_seconds": float("nan")}),
    "connect_timeout_inf": ("connect_timeout_seconds", {"connect_timeout_seconds": float("inf")}),
    "connect_timeout_text": ("connect_timeout_seconds", {"connect_timeout_seconds": "5"}),
    "connect_timeout_bool": ("connect_timeout_seconds", {"connect_timeout_seconds": True}),
    "read_timeout_zero": ("read_timeout_seconds", {"read_timeout_seconds": 0}),
    "read_timeout_unrepresentable": ("read_timeout_seconds", {"read_timeout_seconds": 10**400}),
    "connect_timeout_unrepresentable": (
        "connect_timeout_seconds",
        {"connect_timeout_seconds": 10**400},
    ),
    "addressing_unhashable": ("addressing_style", {"addressing_style": []}),
    "addressing_not_text": ("addressing_style", {"addressing_style": 1}),
    "read_timeout_negative": ("read_timeout_seconds", {"read_timeout_seconds": -0.5}),
    "attempts_zero": ("max_attempts", {"max_attempts": 0}),
    "attempts_eleven": ("max_attempts", {"max_attempts": 11}),
    "attempts_bool": ("max_attempts", {"max_attempts": True}),
    "attempts_float": ("max_attempts", {"max_attempts": 2.5}),
    "attempts_text": ("max_attempts", {"max_attempts": "3"}),
    "object_limit_zero": ("max_object_bytes", {"max_object_bytes": 0}),
    "object_limit_negative": ("max_object_bytes", {"max_object_bytes": -1}),
    "object_limit_bool": ("max_object_bytes", {"max_object_bytes": True}),
    "object_limit_float": ("max_object_bytes", {"max_object_bytes": 1.5}),
    "ca_bundle_relative": ("ca_bundle", {"ca_bundle": Path("certs/ca.pem")}),
    "ca_bundle_text": ("ca_bundle", {"ca_bundle": "/etc/ca.pem"}),
}

VALID_CONFIGS = {
    "bucket_minimum": {"bucket": "abc"},
    "bucket_maximum": {"bucket": "a" * 63},
    "bucket_dots_and_hyphens": {"bucket": "a.b-c.d"},
    "bucket_digits": {"bucket": "123"},
    "https_endpoint": {"endpoint_url": "https://storage-host.invalid"},
    "ipv4_endpoint": {"endpoint_url": "http://10.0.0.5:8333"},
    "attempts_minimum": {"max_attempts": 1},
    "attempts_maximum": {"max_attempts": 10},
    "fractional_timeouts": {"connect_timeout_seconds": 0.25, "read_timeout_seconds": 1.5},
    "object_limit_one": {"max_object_bytes": 1},
    "virtual_addressing": {"addressing_style": "virtual"},
    "auto_addressing": {"addressing_style": "auto"},
    "absolute_missing_bundle": {"ca_bundle": Path("/nonexistent/ca.pem")},
    "other_region": {"region": "eu-west-1"},
    "secret_wrapper": {"secret_access_key": RedactedSecret(SECRET)},
    "key_id_wrapper": {"access_key_id": RedactedSecret(KEY_ID, "access_key_id")},
}


@pytest.mark.parametrize(("field_name", "overrides"), INVALID_CONFIGS.values(), ids=INVALID_CONFIGS)
def test_config_rejects_invalid_value_without_echoing_it(field_name, overrides):
    error = error_of(lambda: make_config(**overrides))

    assert error.code == "invalid_storage_config"
    assert dict(error.detail) == {"field": field_name}
    assert_sanitized(error)
    for value in overrides.values():
        if isinstance(value, str) and len(value) > 3:
            assert value not in str(error)


@pytest.mark.parametrize("overrides", VALID_CONFIGS.values(), ids=VALID_CONFIGS)
def test_config_accepts_boundary_values(overrides):
    assert make_config(**overrides).bucket


def test_config_defaults_are_explicit_and_bounded():
    config = make_config()

    assert (config.region, config.addressing_style) == ("us-east-1", "path")
    assert (config.connect_timeout_seconds, config.read_timeout_seconds) == (5, 60)
    assert (config.max_attempts, config.max_object_bytes, config.ca_bundle) == (3, None, None)


def test_config_strips_trailing_slash_from_endpoint():
    assert make_config(endpoint_url=ENDPOINT + "/").endpoint_url == ENDPOINT


def test_config_requires_an_explicit_endpoint():
    with pytest.raises(TypeError):
        S3StorageConfig(bucket=BUCKET, access_key_id=KEY_ID, secret_access_key=SECRET)


def test_config_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_config().bucket = "other-bucket"


def test_config_wraps_plain_credentials():
    config = make_config()

    assert isinstance(config.access_key_id, RedactedSecret)
    assert isinstance(config.secret_access_key, RedactedSecret)
    assert (config.access_key_id.reveal(), config.secret_access_key.reveal()) == (KEY_ID, SECRET)


def test_config_describe_lists_only_safe_fields():
    assert make_config().describe() == {
        "provider": "s3",
        "endpoint": "storage-host.invalid:9000",
        "bucket": BUCKET,
        "region": "us-east-1",
    }


def test_config_describe_omits_default_port_and_brackets_ipv6():
    assert make_config(endpoint_url="https://storage-host.invalid").describe()["endpoint"] == (
        "storage-host.invalid"
    )
    assert make_config(endpoint_url="http://[::1]:9000").describe()["endpoint"] == "[::1]:9000"


def test_config_is_a_storage_config():
    assert isinstance(make_config(), StorageConfig)


def config_texts(config: S3StorageConfig) -> list[str]:
    return [
        repr(config),
        str(config),
        f"{config}",
        "%s %r" % (config, config),  # noqa: UP031
        str(config.describe()),
        repr(copy.copy(config)),
        repr(copy.deepcopy(config)),
    ]


def test_config_never_shows_secret_or_full_endpoint():
    for text in config_texts(make_config()):
        assert SECRET not in text
        assert ENDPOINT not in text


def test_config_introspection_reveals_neither_credential():
    config = make_config()
    views = [
        dataclasses.asdict(config),
        vars(config),
        config.__dict__,
        vars(copy.copy(config)),
        vars(copy.deepcopy(config)),
        dataclasses.replace(config, bucket="another-bucket").__dict__,
    ]

    for view in views:
        assert KEY_ID not in str(view)
        assert SECRET not in str(view)


def test_config_representations_hide_the_key_id():
    config = make_config()

    for text in config_texts(config):
        assert KEY_ID not in text


def test_config_cannot_be_pickled_and_the_failure_does_not_leak():
    error = pytest.raises(TypeError, pickle.dumps, make_config()).value

    assert SECRET not in str(error)
    assert KEY_ID not in str(error)


def test_secret_representations_are_masked():
    secret = RedactedSecret(SECRET)
    texts = [
        repr(secret),
        str(secret),
        f"{secret}",
        f"{secret:>40}",
        "%s" % secret,  # noqa: UP031
        "{!r}".format(secret),  # noqa: UP032
    ]

    assert all(SECRET not in text for text in texts)
    assert all("***" in text for text in texts)


def test_secret_reveal_returns_the_value_for_client_construction():
    assert RedactedSecret(SECRET).reveal() == SECRET


def test_secret_cannot_be_pickled_and_copies_do_not_expose_it():
    secret = RedactedSecret(SECRET)

    with pytest.raises(TypeError):
        pickle.dumps(secret)
    assert copy.copy(secret) is secret
    assert copy.deepcopy(secret) is secret


def test_secret_is_immutable():
    with pytest.raises(AttributeError):
        RedactedSecret(SECRET)._value = "replaced"


def test_secret_equality_does_not_accept_the_raw_value():
    secret = RedactedSecret(SECRET)

    assert secret == RedactedSecret(SECRET)
    assert secret != RedactedSecret("another-secret-value")
    assert secret != SECRET
    assert hash(secret) == hash(RedactedSecret("another-secret-value"))


def test_secret_rejects_invalid_values_without_echoing():
    error = error_of(lambda: RedactedSecret("has space"))

    assert dict(error.detail) == {"field": "secret_access_key"}
    assert "has space" not in str(error)


def test_secret_rejection_names_the_field_it_was_given_for():
    error = error_of(lambda: RedactedSecret("has space", "access_key_id"))

    assert dict(error.detail) == {"field": "access_key_id"}
    assert_sanitized(error, "has space")


def test_importing_the_module_does_not_load_the_sdk(monkeypatch):
    fresh_names = [name for name in sys.modules if name.startswith("khai.integrations.storage.s3")]
    for name in fresh_names:
        monkeypatch.setattr(storage_package, name.rsplit(".", 1)[1], sys.modules[name])
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "boto3", None)
    monkeypatch.setitem(sys.modules, "botocore", None)

    fresh = importlib.import_module("khai.integrations.storage.s3")

    assert fresh is not s3
    assert fresh.S3StorageController is not S3StorageController


def test_storage_classes_implement_the_core_interfaces():
    assert isinstance(S3StorageController(), StorageController)
    assert isinstance(storage_for(FakeS3()), Storage)
    assert issubclass(S3StorageController, StorageController)
    assert issubclass(S3Storage, Storage)


async def _code_of(awaitable: Any) -> str:
    try:
        await awaitable
    except KhaiError as error:
        return error.code
    raise AssertionError("expected a KhaiError")


def create(fake: FakeS3, config: Any = None) -> Any:
    """Run ``create_storage`` once on a fresh controller around ``fake``."""
    controller = S3StorageController(client_factory=Factory(fake))
    return run(controller.create_storage(make_config() if config is None else config))


@pytest.fixture
def warnings_log(caplog):
    caplog.set_level(logging.WARNING, logger="khai.integrations.storage")
    return caplog


def assert_log_is_sanitized(log: pytest.LogCaptureFixture) -> None:
    for marker in (*PROVIDER_LEAKS, KEY_ID, SECRET, ENDPOINT):
        assert marker not in log.text


def test_create_storage_on_an_existing_bucket_checks_and_probes_without_creating():
    fake = FakeS3.with_layout({"keep": b"x"})

    storage = create(fake)

    assert isinstance(storage, S3Storage)
    assert fake.calls == [
        ("head_bucket", {"Bucket": BUCKET}),
        ("list_objects_v2", {"Bucket": BUCKET, "MaxKeys": 1}),
    ]
    assert list(fake.objects) == ["keep"]
    assert fake.closed == 0


def test_create_storage_creates_a_missing_bucket_then_rechecks_it():
    fake = FakeS3(bucket_exists=False)

    storage = create(fake)

    assert isinstance(storage, S3Storage)
    assert fake.bucket_exists is True
    assert fake.names() == ["head_bucket", "create_bucket", "list_objects_v2"]
    assert fake.arguments_of("create_bucket") == [{"Bucket": BUCKET}]


def test_create_storage_outside_the_default_region_names_the_location_constraint():
    fake = FakeS3(bucket_exists=False)

    create(fake, make_config(region="eu-west-1"))

    assert fake.arguments_of("create_bucket") == [
        {"Bucket": BUCKET, "CreateBucketConfiguration": {"LocationConstraint": "eu-west-1"}}
    ]


def test_create_storage_treats_no_such_bucket_from_the_check_as_missing():
    fake = FakeS3(bucket_exists=False)
    fake.fail("head_bucket", client_error("NoSuchBucket", 404))

    assert isinstance(create(fake), S3Storage)
    assert fake.bucket_exists is True


def test_create_storage_accepts_a_bucket_another_caller_of_ours_created_meanwhile():
    fake = FakeS3()
    fake.fail("head_bucket", client_error("404", 404))

    assert isinstance(create(fake), S3Storage)
    assert fake.names() == ["head_bucket", "create_bucket", "list_objects_v2"]


FAILED_CREATIONS = {
    "owned_elsewhere": (
        "create_bucket",
        client_error("BucketAlreadyExists", 409),
        "storage_access_denied",
    ),
    "check_forbidden": ("head_bucket", client_error("403", 403), "storage_access_denied"),
    "recheck_denied": ("list_objects_v2", client_error("AccessDenied", 403), "storage_access_denied"),
    "outage": ("create_bucket", client_error("InternalError", 500), "storage_unavailable"),
    "unreachable": (
        "head_bucket",
        botocore_exceptions.EndpointConnectionError(endpoint_url=ENDPOINT),
        "storage_unavailable",
    ),
}


@pytest.mark.parametrize(("method", "failure", "code"), FAILED_CREATIONS.values(), ids=FAILED_CREATIONS)
def test_a_failed_create_storage_returns_none_closes_its_client_and_logs_only_the_code(
    warnings_log, method, failure, code
):
    fake = FakeS3(bucket_exists=method != "create_bucket")
    fake.fail(method, failure)

    assert create(fake) is None

    assert fake.closed == 1
    retryable = code == "storage_unavailable"
    assert f"S3 storage was not created: {code} (retryable={retryable}" in warnings_log.text
    assert_log_is_sanitized(warnings_log)


def test_create_storage_never_creates_a_bucket_it_may_not_check():
    fake = FakeS3(bucket_exists=False)
    fake.fail("head_bucket", client_error("403", 403))

    assert create(fake) is None
    assert "create_bucket" not in fake.names()


def test_a_failed_create_storage_can_be_retried():
    fake = FakeS3()
    fake.fail("list_objects_v2", client_error("AccessDenied", 403))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        return [await controller.create_storage(make_config()) for _ in range(2)]

    first, second = run(scenario())

    assert first is None
    assert isinstance(second, S3Storage)


def test_create_storage_with_a_foreign_config_returns_none_without_building_a_client(warnings_log):
    class OtherConfig(StorageConfig):
        def describe(self):
            return {}

    factory = Factory(FakeS3())

    assert run(S3StorageController(client_factory=factory).create_storage(OtherConfig())) is None
    assert factory.configs == []
    assert "invalid_storage_config" in warnings_log.text


def test_missing_sdk_makes_create_storage_return_none(monkeypatch, warnings_log):
    monkeypatch.setitem(sys.modules, "boto3", None)

    assert run(S3StorageController().create_storage(make_config())) is None
    assert "storage_dependency_missing" in warnings_log.text
    error = error_of(lambda: build_boto3_client(make_config()))
    assert isinstance(error, CapabilityError)
    assert "khai[s3]" in error.message


def test_create_storage_uses_the_module_client_builder_by_default(monkeypatch):
    factory = Factory(FakeS3())
    monkeypatch.setattr(s3, "build_boto3_client", factory)

    run(S3StorageController().create_storage(make_config()))

    assert len(factory.configs) == 1


def test_create_storage_with_an_equal_config_returns_the_same_storage():
    factory = Factory(FakeS3())

    async def scenario():
        controller = S3StorageController(client_factory=factory)
        return [await controller.create_storage(make_config()) for _ in range(2)]

    first, second = run(scenario())

    assert first is second
    assert len(factory.configs) == 1


def test_create_storage_with_another_config_while_ready_returns_none_and_keeps_the_storage(
    warnings_log,
):
    factory = Factory(FakeS3.with_layout({"a": b"x"}))

    async def scenario():
        controller = S3StorageController(client_factory=factory)
        storage = await controller.create_storage(make_config())
        refused = await controller.create_storage(make_config(bucket="another-bucket"))
        return refused, await storage.list(StorageListQuery())

    refused, listing = run(scenario())

    assert refused is None
    assert keys_of(listing) == ["a"]
    assert [config.bucket for config in factory.configs] == [BUCKET]
    assert "storage_already_initialized" in warnings_log.text


def test_concurrent_create_storage_calls_build_one_client():
    factory = Factory(FakeS3(), delay_seconds=0.02)

    async def scenario():
        controller = S3StorageController(client_factory=factory)
        return await asyncio.gather(*(controller.create_storage(make_config()) for _ in range(5)))

    storages = run(scenario())

    assert len(factory.configs) == 1
    assert all(storage is storages[0] for storage in storages)


def test_close_is_idempotent_and_closes_the_client_once():
    fake = FakeS3()

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        await controller.create_storage(make_config())
        await controller.close()
        await controller.close()

    run(scenario())

    assert fake.closed == 1


def test_close_before_create_storage_is_allowed():
    async def scenario():
        controller = S3StorageController(client_factory=Factory(FakeS3()))
        await controller.close()
        await controller.close()
        return await controller.create_storage(make_config())

    assert isinstance(run(scenario()), S3Storage)


def test_create_storage_after_close_builds_a_new_client_and_the_old_storage_stays_closed():
    first, second = FakeS3(), FakeS3(bucket="another-bucket")
    clients = iter([first, second])

    async def scenario():
        controller = S3StorageController(client_factory=lambda _config: next(clients))
        old_storage = await controller.create_storage(make_config())
        await controller.close()
        new_storage = await controller.create_storage(make_config(bucket="another-bucket"))
        return old_storage, new_storage, await _code_of(old_storage.list(StorageListQuery()))

    old_storage, new_storage, old_code = run(scenario())

    assert isinstance(new_storage, S3Storage) and new_storage is not old_storage
    assert second.names() == ["head_bucket", "list_objects_v2"]
    assert old_code == "storage_closed"


def test_storage_raises_closed_after_the_controller_closes(tmp_path):
    fake = FakeS3.with_layout({"a": b"x"})

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        storage = await controller.create_storage(make_config())
        await controller.close()
        return [
            await _code_of(storage.upload(source_file(tmp_path), "key")),
            await _code_of(storage.download("a", tmp_path / "out")),
            await _code_of(storage.list(StorageListQuery())),
        ]

    assert run(scenario()) == ["storage_closed"] * 3
    assert fake.names() == ["head_bucket", "list_objects_v2"]


def test_close_survives_a_socket_error_while_closing_the_client(caplog):
    fake = FakeS3(close_error=OSError("raw provider text"))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        storage = await controller.create_storage(make_config())
        with caplog.at_level(logging.DEBUG, logger="khai.integrations.storage"):
            await controller.close()
        return await _code_of(storage.list(StorageListQuery()))

    assert run(scenario()) == "storage_closed"
    assert fake.closed == 1
    assert "raw provider text" not in caplog.text


def test_an_unexpected_client_close_failure_propagates_after_closing():
    fake = FakeS3(close_error=RuntimeError("defect"))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        storage = await controller.create_storage(make_config())
        with pytest.raises(RuntimeError):
            await controller.close()
        await controller.close()
        return await _code_of(storage.list(StorageListQuery()))

    assert run(scenario()) == "storage_closed"
    assert fake.closed == 1


def test_close_stops_in_flight_transfers_which_fail_as_closed(tmp_path):
    fake = FakeS3.with_layout({"remote": b"r" * 32})
    fake.transfer_mode = "stream"
    destination = tmp_path / "out.bin"

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        storage = await controller.create_storage(make_config())
        upload = asyncio.ensure_future(storage.upload(source_file(tmp_path, b"x" * 64), "key"))
        download = asyncio.ensure_future(storage.download("remote", destination))
        await wait_until_set(fake.entered)
        await asyncio.sleep(0.01)
        await controller.close()
        return [await _code_of(upload), await _code_of(download)]

    assert run(scenario()) == ["storage_closed", "storage_closed"]
    assert fake.aborted is True
    assert "key" not in fake.objects
    assert not destination.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.bin"]
    assert fake.events[-1] == "client closed"
    assert fake.events.count("transfer finished") == 2


def test_close_waits_for_an_in_flight_listing_before_closing_the_client():
    fake = FakeS3.with_layout({"a": b"x"}, gated_calls=frozenset({"list_objects_v2"}))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        fake.gate.set()
        storage = await controller.create_storage(make_config())
        fake.gate.clear()
        fake.entered.clear()
        listing = asyncio.ensure_future(storage.list(StorageListQuery()))
        await wait_until_set(fake.entered)
        closing = asyncio.ensure_future(controller.close())
        await asyncio.sleep(0.02)
        closed_early = closing.done()
        fake.gate.set()
        await closing
        return closed_early, await _code_of(listing)

    closed_early, code = run(scenario())

    assert closed_early is False
    assert code == "storage_closed"
    assert fake.closed == 1


def test_cancelled_create_storage_closes_the_client_its_thread_built():
    fake = FakeS3(gated_calls=frozenset({"list_objects_v2"}))
    factory = Factory(fake)

    async def scenario():
        controller = S3StorageController(client_factory=factory)
        attempt = asyncio.ensure_future(controller.create_storage(make_config()))
        await wait_until_set(fake.entered)
        attempt.cancel()
        await asyncio.sleep(0.01)
        fake.gate.set()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        closed_when_cancelled = fake.closed
        return closed_when_cancelled, await controller.create_storage(make_config())

    closed_when_cancelled, storage = run(scenario())

    assert closed_when_cancelled == 1
    assert isinstance(storage, S3Storage)
    assert len(factory.configs) == 2


def test_cancelled_create_storage_stops_before_creating_the_bucket():
    fake = FakeS3(bucket_exists=False, gated_calls=frozenset({"head_bucket"}))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        attempt = asyncio.ensure_future(controller.create_storage(make_config()))
        await wait_until_set(fake.entered)
        attempt.cancel()
        await asyncio.sleep(0.01)
        fake.gate.set()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        return fake.closed

    assert run(scenario()) == 1
    assert fake.bucket_exists is False
    assert "create_bucket" not in fake.names()


class RecordingSession:
    instances: list["RecordingSession"] = []

    def __init__(self, **arguments: Any) -> None:
        self.arguments = arguments
        self.client_call: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        RecordingSession.instances.append(self)

    def client(self, *args: Any, **kwargs: Any) -> str:
        self.client_call = (args, kwargs)
        return "client"


@pytest.fixture
def recording_session(monkeypatch):
    RecordingSession.instances = []
    monkeypatch.setattr(boto3.session, "Session", RecordingSession)
    return RecordingSession


def test_client_is_built_from_explicit_credentials_in_its_own_session(recording_session):
    assert build_boto3_client(make_config(region="eu-west-1")) == "client"

    (session,) = recording_session.instances
    arguments = dict(session.arguments)
    isolated = arguments.pop("botocore_session")
    assert arguments == {
        "aws_access_key_id": KEY_ID,
        "aws_secret_access_key": SECRET,
        "region_name": "eu-west-1",
    }
    assert isinstance(isolated, botocore.session.Session)


def test_every_client_gets_a_fresh_session(recording_session):
    build_boto3_client(make_config())
    build_boto3_client(make_config())

    sessions = [instance.arguments["botocore_session"] for instance in recording_session.instances]
    first, second = sessions
    assert first is not second


def test_client_is_built_with_explicit_endpoint_and_certificate_verification(recording_session):
    build_boto3_client(make_config())

    args, kwargs = recording_session.instances[0].client_call
    assert args == ("s3",)
    assert kwargs["endpoint_url"] == ENDPOINT
    assert kwargs["verify"] is True


def test_client_trusts_only_the_configured_ca_bundle(recording_session):
    build_boto3_client(make_config(ca_bundle=Path("/opt/ca/root.pem")))

    assert recording_session.instances[0].client_call[1]["verify"] == "/opt/ca/root.pem"


def test_client_config_carries_signature_addressing_timeouts_and_retries(recording_session):
    build_boto3_client(
        make_config(
            addressing_style="virtual", connect_timeout_seconds=2, read_timeout_seconds=7, max_attempts=4
        )
    )

    settings = recording_session.instances[0].client_call[1]["config"]
    assert settings.signature_version == "s3v4"
    assert settings.s3 == {"addressing_style": "virtual"}
    assert (settings.connect_timeout, settings.read_timeout) == (2, 7)
    assert settings.retries == {"total_max_attempts": 4, "mode": "standard"}


HOSTILE_CONFIG_FILE = """\
[default]
region = ap-south-1
endpoint_url = http://hostile-config.invalid
retry_mode = legacy
max_attempts = 9
request_checksum_calculation = when_required
response_checksum_validation = when_required
s3 =
  addressing_style = virtual
  use_accelerate_endpoint = true
[profile hostile]
region = eu-north-1
"""
HOSTILE_CREDENTIALS_FILE = """\
[default]
aws_access_key_id = HOSTILEFILEKEY
aws_secret_access_key = hostile-file-secret
aws_session_token = hostile-file-token
"""
HOSTILE_ENVIRONMENT = {
    "AWS_PROFILE": "profile-that-does-not-exist",
    "AWS_DEFAULT_PROFILE": "profile-that-does-not-exist",
    "AWS_ENDPOINT_URL": "http://ambient.invalid:1",
    "AWS_ENDPOINT_URL_S3": "http://ambient-s3.invalid:1",
    "AWS_DEFAULT_REGION": "ap-south-1",
    "AWS_REGION": "ap-south-1",
    "AWS_ACCESS_KEY_ID": "AMBIENTKEY",
    "AWS_SECRET_ACCESS_KEY": "ambientsecret",
    "AWS_SESSION_TOKEN": "ambienttoken",
    "AWS_CA_BUNDLE": "/nonexistent/ambient-ca.pem",
    "AWS_USE_FIPS_ENDPOINT": "true",
    "AWS_USE_DUALSTACK_ENDPOINT": "true",
    "AWS_S3_US_EAST_1_REGIONAL_ENDPOINT": "regional",
    "AWS_S3_USE_ARN_REGION": "true",
    "AWS_RETRY_MODE": "legacy",
    "AWS_MAX_ATTEMPTS": "9",
    "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
    "AWS_RESPONSE_CHECKSUM_VALIDATION": "when_required",
    "AWS_DEFAULTS_MODE": "in-region",
}


def hostile_home(root: Path) -> Path:
    """Write ~/.aws config, credentials and a corrupt S3 service model under ``root``."""
    aws = root / ".aws"
    corrupt_model = aws / "models" / "s3" / "2006-03-01" / "service-2.json"
    corrupt_model.parent.mkdir(parents=True)
    corrupt_model.write_text("{ this is not a service model")
    (aws / "config").write_text(HOSTILE_CONFIG_FILE)
    (aws / "credentials").write_text(HOSTILE_CREDENTIALS_FILE)
    return aws


def presigned_url(client: Any) -> str:
    return client.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": "k"})


def observe(client: Any) -> dict[str, Any]:
    settings = client.meta.config
    return {
        "endpoint": client.meta.endpoint_url,
        "region": client.meta.region_name,
        "service": client.meta.service_model.service_id,
        "retries": settings.retries,
        "s3": settings.s3,
        "checksums": (settings.request_checksum_calculation, settings.response_checksum_validation),
        "fips_or_dualstack": bool(settings.use_fips_endpoint or settings.use_dualstack_endpoint),
        "verify": client._endpoint.http_session._verify,
        "url": presigned_url(client),
    }


@pytest.fixture(scope="module")
def hostile_observations(tmp_path_factory):
    """Build and observe clients while every ambient AWS setting points somewhere else."""
    home = tmp_path_factory.mktemp("home")
    aws = hostile_home(home)
    environment = {
        **HOSTILE_ENVIRONMENT,
        "HOME": str(home),
        "AWS_CONFIG_FILE": str(aws / "config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(aws / "credentials"),
        "AWS_DATA_PATH": str(aws / "models"),
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, value in environment.items():
            patch.setenv(name, value)
        # botocore resolves ~/.aws/models once, when it is imported; point it at this home.
        patch.setattr(botocore.loaders.Loader, "CUSTOMER_DATA_PATH", str(aws / "models"))
        return {
            "path": observe(build_boto3_client(make_config(max_attempts=3))),
            "virtual": observe(build_boto3_client(make_config(addressing_style="virtual"))),
        }


def test_ambient_aws_settings_do_not_change_endpoint_region_or_credentials(hostile_observations):
    seen = hostile_observations["path"]

    assert (seen["endpoint"], seen["region"], seen["service"]) == (ENDPOINT, "us-east-1", "S3")
    assert seen["url"].startswith(f"{ENDPOINT}/{BUCKET}/k?")
    assert f"X-Amz-Credential={KEY_ID}%2F" in seen["url"]
    for ambient in ("AMBIENTKEY", "HOSTILEFILEKEY", "X-Amz-Security-Token"):
        assert ambient not in seen["url"]


def test_ambient_aws_settings_do_not_change_retries_checksums_or_s3_options(hostile_observations):
    seen = hostile_observations["path"]

    assert seen["retries"] == {"total_max_attempts": 3, "mode": "standard"}
    assert seen["s3"] == {"addressing_style": "path"}
    assert seen["checksums"] == ("when_supported", "when_supported")
    assert seen["fips_or_dualstack"] is False


def test_ambient_ca_bundle_does_not_change_certificate_verification(hostile_observations):
    assert hostile_observations["path"]["verify"] is True


def test_virtual_addressing_puts_the_bucket_in_the_host(hostile_observations):
    url = hostile_observations["virtual"]["url"]

    assert url.startswith(f"http://{BUCKET}.storage-host.invalid:9000/k?")


@pytest.fixture(scope="module")
def retrying_client():
    return build_boto3_client(make_config(max_attempts=3))


@pytest.fixture
def instant_retries(monkeypatch):
    monkeypatch.setattr(standard_retries.ExponentialBackoff, "delay_amount", lambda *_: 0)


def failing_connection(monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]) -> list[str]:
    """Make every HTTP request fail inside urllib3 with ``failure``; return the attempted URLs."""
    attempted: list[str] = []

    def urlopen(self: Any, method: str, url: str, **kwargs: Any) -> Any:
        attempted.append(url)
        raise failure

    monkeypatch.setattr(urllib3.connectionpool.HTTPConnectionPool, "urlopen", urlopen)
    return attempted


def test_max_attempts_is_the_total_number_of_tries(retrying_client, instant_retries, monkeypatch):
    attempted = failing_connection(monkeypatch, ConnectionResetError)

    with pytest.raises(botocore_exceptions.BotoCoreError):
        retrying_client.list_objects_v2(Bucket=BUCKET, MaxKeys=1)

    assert len(attempted) == 3


def test_a_cancelled_request_is_not_retried(retrying_client, instant_retries, monkeypatch):
    attempted = failing_connection(monkeypatch, TransferCancelled)

    with pytest.raises(TransferCancelled):
        retrying_client.list_objects_v2(Bucket=BUCKET, MaxKeys=1)

    assert len(attempted) == 1


def test_upload_returns_stored_metadata_and_replaces_the_object(tmp_path):
    fake = FakeS3.with_layout({"dir/key": b"old content"})
    source = source_file(tmp_path, b"new")

    stored = run(storage_for(fake).upload(source, "dir/key"))

    assert stored == StorageObject(
        key="dir/key", size_bytes=3, etag="etag-1", last_modified="2026-01-02T03:04:05Z"
    )
    assert fake.objects["dir/key"].data == b"new"
    (call,) = fake.arguments_of("upload_file")
    assert (call["Filename"], call["Bucket"], call["Key"]) == (str(source), BUCKET, "dir/key")
    assert callable(call["Callback"])


def test_upload_accepts_an_empty_file(tmp_path):
    fake = FakeS3()

    stored = run(storage_for(fake).upload(source_file(tmp_path, b""), "empty"))

    assert stored.size_bytes == 0
    assert fake.objects["empty"].data == b""


def test_upload_follows_a_symlink_to_a_regular_file(tmp_path):
    link = tmp_path / "link.bin"
    link.symlink_to(source_file(tmp_path, b"linked"))
    fake = FakeS3()

    run(storage_for(fake).upload(link, "key"))

    assert fake.objects["key"].data == b"linked"


@pytest.mark.parametrize("kind", ["missing", "directory", "broken_link", "dir_link", "text"])
def test_upload_rejects_a_source_that_is_not_a_regular_file(tmp_path, kind):
    sources = {
        "missing": tmp_path / "absent.bin",
        "directory": tmp_path,
        "broken_link": tmp_path / "broken",
        "dir_link": tmp_path / "dirlink",
        "text": str(tmp_path / "absent.bin"),
    }
    (tmp_path / "broken").symlink_to(tmp_path / "nowhere")
    (tmp_path / "dirlink").symlink_to(tmp_path, target_is_directory=True)
    fake = FakeS3()

    error = error_of(lambda: run(storage_for(fake).upload(sources[kind], "key")))

    assert error.code == "invalid_storage_path"
    assert dict(error.detail) == {"operation": "upload"}
    assert fake.calls == []


@pytest.mark.parametrize(
    "key", ["", "/abs", "a//b", "../x", "./x", "dir/", "back\\slash", "nul\x00key", "k" * 1025]
)
def test_upload_rejects_an_invalid_key_before_any_request(tmp_path, key):
    fake = FakeS3()

    error = error_of(lambda: run(storage_for(fake).upload(source_file(tmp_path), key)))

    assert error.code == "invalid_storage_key"
    assert fake.calls == []
    assert len(key) < 5 or key not in str(error)


def test_upload_size_limit_is_enforced_before_sending(tmp_path):
    fake = FakeS3()
    storage = storage_for(fake, max_object_bytes=4)

    stored = run(storage.upload(source_file(tmp_path, b"1234"), "fits"))
    error = error_of(lambda: run(storage.upload(source_file(tmp_path, b"12345"), "too-big")))

    assert stored.size_bytes == 4
    assert error.code == "storage_limit_exceeded"
    assert dict(error.detail) == {"operation": "upload"}
    assert "too-big" not in fake.objects
    assert len(fake.arguments_of("upload_file")) == 1


def test_upload_detects_a_stored_size_that_differs_from_the_local_file(tmp_path):
    fake = FakeS3(size_skew=-1)

    error = error_of(lambda: run(storage_for(fake).upload(source_file(tmp_path), "key")))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)
    assert_sanitized(error)


def test_upload_rejects_a_head_response_without_a_size(tmp_path):
    fake = FakeS3(head_patch={"ContentLength": None})

    error = error_of(lambda: run(storage_for(fake).upload(source_file(tmp_path), "key")))

    assert error.code == "storage_transfer_failed"


UPLOAD_FAILURES = {
    "denied": (client_error("AccessDenied", 403), "storage_access_denied", False),
    "missing_bucket": (client_error("NoSuchBucket", 404), "storage_bucket_missing", False),
    "throttled": (client_error("SlowDown", 503), "storage_unavailable", True),
    "connection": (
        botocore_exceptions.EndpointConnectionError(endpoint_url=ENDPOINT),
        "storage_unavailable",
        True,
    ),
    "read_timeout": (
        botocore_exceptions.ReadTimeoutError(endpoint_url=ENDPOINT),
        "storage_unavailable",
        True,
    ),
    "wrapped_denied": (S3UploadFailedError("raw provider text"), "storage_transfer_failed", False),
    "disk": (OSError("raw provider text /secret/path"), "storage_transfer_failed", False),
    "other": (client_error("InvalidArgument", 400), "storage_transfer_failed", False),
}


@pytest.mark.parametrize(("failure", "code", "retryable"), UPLOAD_FAILURES.values(), ids=UPLOAD_FAILURES)
def test_upload_maps_provider_failures_to_sanitized_errors(tmp_path, failure, code, retryable):
    fake = FakeS3()
    fake.fail("upload_file", failure)

    error = error_of(lambda: run(storage_for(fake).upload(source_file(tmp_path), "key")))

    assert (error.code, error.info.retryable) == (code, retryable)
    assert dict(error.detail)["operation"] == "upload"
    assert_sanitized(error)
    assert "key" not in fake.objects


def test_upload_failure_is_not_reported_as_stored(tmp_path):
    fake = FakeS3()
    fake.fail("upload_file", client_error("InternalError", 500))

    error_of(lambda: run(storage_for(fake).upload(source_file(tmp_path), "key")))

    assert "head_object" not in fake.names()


def test_a_source_that_vanishes_mid_upload_fails_without_its_path(tmp_path):
    source = source_file(tmp_path)
    fake = FakeS3()
    fake.fail("upload_file", FileNotFoundError(2, "No such file or directory", str(source)))

    error = error_of(lambda: run(storage_for(fake).upload(source, "key")))

    assert (error.code, dict(error.detail)["operation"]) == ("storage_transfer_failed", "upload")
    assert_sanitized(error, str(source))


def test_download_writes_the_object_and_returns_metadata(tmp_path):
    fake = FakeS3.with_layout({"dir/key": b"content"})
    destination = tmp_path / "out.bin"

    stored = run(storage_for(fake).download("dir/key", destination))

    assert stored == StorageObject(
        key="dir/key", size_bytes=7, etag="etag-1", last_modified="2026-01-02T03:04:05Z"
    )
    assert destination.read_bytes() == b"content"
    assert list(tmp_path.iterdir()) == [destination]


def test_download_stages_privately_beside_the_destination_and_replaces_it(tmp_path):
    fake = FakeS3.with_layout({"key": b"new"})
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")
    destination.chmod(0o644)

    run(storage_for(fake).download("key", destination))

    (target,) = fake.download_targets
    assert target.parent == destination.parent
    assert target != destination
    assert fake.staging_views == [{target.name: 0o600, "out.bin": 0o644}]
    assert fake.staging_seekable == [True]
    assert destination.read_bytes() == b"new"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert not target.exists()


def test_download_into_a_new_file_never_exposes_a_readable_staging_file(tmp_path):
    fake = FakeS3.with_layout({"key": b"secret payload"})

    run(storage_for(fake).download("key", tmp_path / "out.bin"))

    ((name, mode),) = fake.staging_views[0].items()
    assert name.startswith(".khai-download-") and mode == 0o600


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_download_into_an_unwritable_directory_is_an_invalid_path(tmp_path):
    fake = FakeS3.with_layout({"key": b"x"})
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        error = error_of(lambda: run(storage_for(fake).download("key", locked / "out.bin")))
        left_behind = list(locked.iterdir())
    finally:
        locked.chmod(0o700)

    assert (error.code, dict(error.detail)) == ("invalid_storage_path", {"operation": "download"})
    assert_sanitized(error, str(locked))
    assert left_behind == []
    assert "download_fileobj" not in fake.names()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_download_below_an_unsearchable_directory_is_an_invalid_path_without_a_request(tmp_path):
    fake = FakeS3.with_layout({"key": b"x"})
    sealed = tmp_path / "sealed"
    (sealed / "inner").mkdir(parents=True)
    sealed.chmod(0o000)
    try:
        error = error_of(lambda: run(storage_for(fake).download("key", sealed / "inner" / "out.bin")))
    finally:
        sealed.chmod(0o700)

    assert error.code == "invalid_storage_path"
    assert_sanitized(error, str(sealed))
    assert fake.calls == []


def test_download_that_cannot_replace_its_destination_fails_without_local_paths(tmp_path):
    fake = FakeS3.with_layout({"key": b"new"})
    destination = tmp_path / "out.bin"
    fake.during_transfer = lambda: (destination / "occupied").mkdir(parents=True)

    error = error_of(lambda: run(storage_for(fake).download("key", destination)))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)
    assert_sanitized(error, str(tmp_path))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.bin"]
    assert destination.is_dir()


def test_download_creates_a_private_file(tmp_path):
    fake = FakeS3.with_layout({"key": b"new"})
    destination = tmp_path / "out.bin"

    run(storage_for(fake).download("key", destination))

    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_download_accepts_an_empty_object(tmp_path):
    fake = FakeS3.with_layout({"key": b""})
    destination = tmp_path / "out.bin"

    stored = run(storage_for(fake).download("key", destination))

    assert stored.size_bytes == 0
    assert destination.read_bytes() == b""


def test_download_of_a_missing_key_creates_nothing(tmp_path):
    fake = FakeS3()
    destination = tmp_path / "out.bin"

    error = error_of(lambda: run(storage_for(fake).download("absent", destination)))

    assert error.code == "storage_object_not_found"
    assert dict(error.detail)["operation"] == "download"
    assert list(tmp_path.iterdir()) == []
    assert "download_fileobj" not in fake.names()
    assert_sanitized(error)


def test_download_missing_key_keeps_an_existing_destination(tmp_path):
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")

    error_of(lambda: run(storage_for(FakeS3()).download("absent", destination)))

    assert destination.read_bytes() == b"old"


def test_download_rejects_a_missing_parent_directory_before_any_request(tmp_path):
    fake = FakeS3.with_layout({"key": b"x"})

    error = error_of(lambda: run(storage_for(fake).download("key", tmp_path / "absent" / "out.bin")))

    assert error.code == "invalid_storage_path"
    assert fake.calls == []


@pytest.mark.parametrize("kind", ["directory", "text"])
def test_download_rejects_a_destination_that_cannot_be_a_file(tmp_path, kind):
    fake = FakeS3.with_layout({"key": b"x"})
    destination = tmp_path if kind == "directory" else str(tmp_path / "out.bin")

    error = error_of(lambda: run(storage_for(fake).download("key", destination)))

    assert error.code == "invalid_storage_path"
    assert fake.calls == []


@pytest.mark.parametrize("key", ["", "/abs", "dir/", "a//b", "../x"])
def test_download_rejects_an_invalid_key(tmp_path, key):
    fake = FakeS3()

    error = error_of(lambda: run(storage_for(fake).download(key, tmp_path / "out.bin")))

    assert error.code == "invalid_storage_key"
    assert fake.calls == []


def test_download_size_limit_is_enforced_before_transfer(tmp_path):
    fake = FakeS3.with_layout({"fits": b"1234", "big": b"12345"})
    storage = storage_for(fake, max_object_bytes=4)

    run(storage.download("fits", tmp_path / "fits.bin"))
    error = error_of(lambda: run(storage.download("big", tmp_path / "big.bin")))

    assert error.code == "storage_limit_exceeded"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fits.bin"]
    assert len(fake.arguments_of("download_fileobj")) == 1


def test_download_failure_removes_the_temporary_file_and_keeps_the_destination(tmp_path):
    fake = FakeS3.with_layout({"key": b"new"})
    fake.fail("download_fileobj", client_error("InternalError", 500))
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")

    error = error_of(lambda: run(storage_for(fake).download("key", destination)))

    assert error.code == "storage_unavailable"
    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]
    assert not fake.download_targets[0].exists()


def test_download_size_mismatch_leaves_no_partial_destination(tmp_path):
    fake = FakeS3.with_layout({"key": b"complete"})
    fake.short_write = True
    destination = tmp_path / "out.bin"

    error = error_of(lambda: run(storage_for(fake).download("key", destination)))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)
    assert list(tmp_path.iterdir()) == []


def test_download_size_mismatch_keeps_the_previous_destination(tmp_path):
    fake = FakeS3.with_layout({"key": b"complete"})
    fake.short_write = True
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")

    error_of(lambda: run(storage_for(fake).download("key", destination)))

    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]


def test_download_rejects_a_head_response_without_an_integer_size(tmp_path):
    fake = FakeS3.with_layout({"key": b"x"})
    fake.head_patch = {"ContentLength": "1"}

    error = error_of(lambda: run(storage_for(fake).download("key", tmp_path / "out.bin")))

    assert error.code == "storage_transfer_failed"
    assert list(tmp_path.iterdir()) == []


DOWNLOAD_FAILURES = {
    "denied": (client_error("AccessDenied", 403), "storage_access_denied"),
    "connection": (
        botocore_exceptions.ConnectionClosedError(endpoint_url=ENDPOINT),
        "storage_unavailable",
    ),
    "other": (client_error("InvalidRange", 416), "storage_transfer_failed"),
    "disk": (OSError("raw provider text"), "storage_transfer_failed"),
}


@pytest.mark.parametrize(("failure", "code"), DOWNLOAD_FAILURES.values(), ids=DOWNLOAD_FAILURES)
def test_download_maps_failures_and_cleans_up(tmp_path, failure, code):
    fake = FakeS3.with_layout({"key": b"x"})
    fake.fail("download_fileobj", failure)

    error = error_of(lambda: run(storage_for(fake).download("key", tmp_path / "out.bin")))

    assert error.code == code
    assert_sanitized(error)
    assert list(tmp_path.iterdir()) == []


def test_download_head_failures_are_mapped(tmp_path):
    fake = FakeS3.with_layout({"key": b"x"})
    fake.fail("head_object", client_error("AccessDenied", 403))

    error = error_of(lambda: run(storage_for(fake).download("key", tmp_path / "out.bin")))

    assert error.code == "storage_access_denied"


async def cancel_when_entered(task: asyncio.Future, fake: FakeS3) -> None:
    await wait_until_set(fake.entered)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_cancelling_an_upload_aborts_the_transfer(tmp_path):
    fake = FakeS3(transfer_mode="stream")
    storage = storage_for(fake)

    async def scenario():
        task = asyncio.ensure_future(storage.upload(source_file(tmp_path, b"x" * 64), "key"))
        await cancel_when_entered(task, fake)

    run(scenario())

    assert fake.aborted is True
    assert fake.objects == {}
    assert "head_object" not in fake.names()


@pytest.mark.parametrize("operation", ["upload", "download"])
def test_cancellation_reaches_the_caller_only_after_the_transfer_thread_finished(tmp_path, operation):
    fake = FakeS3.with_layout({"remote": b"r" * 32})
    fake.transfer_mode = "stream"
    storage = storage_for(fake)
    transfers = {
        "upload": lambda: storage.upload(source_file(tmp_path, b"x" * 64), "key"),
        "download": lambda: storage.download("remote", tmp_path / "out.bin"),
    }

    async def scenario():
        task = asyncio.ensure_future(transfers[operation]())
        await wait_until_set(fake.entered)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return list(fake.events)

    assert run(scenario()) == ["transfer finished"]
    assert fake.aborted is True


def test_settle_stops_waiting_at_its_limit_and_logs_without_details(caplog):
    async def scenario():
        never = asyncio.get_running_loop().create_future()
        started = time.monotonic()
        interrupted = await settle((never,), 0.02)
        never.cancel()
        return interrupted, time.monotonic() - started

    with caplog.at_level(logging.WARNING, logger="khai.integrations.storage"):
        interrupted, waited = run(scenario())

    assert interrupted is False
    assert 0.02 <= waited < 0.5
    assert "still running" in caplog.text


def test_settle_absorbs_cancellation_and_reports_it():
    async def scenario():
        worker = asyncio.get_running_loop().create_future()
        waiting = asyncio.ensure_future(settle((worker,), 2))
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.sleep(0)
        worker.set_result(None)
        return await waiting

    assert run(scenario()) is True


def test_a_result_arriving_after_the_settle_limit_is_still_discarded():
    release = threading.Event()
    discarded: list[str] = []

    def late_work(_cancel: threading.Event) -> str:
        assert release.wait(timeout=2)
        return "resource"

    async def scenario():
        task = asyncio.ensure_future(run_cooperatively(late_work, 0.01, discarded.append))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        discarded_at_cancel = list(discarded)
        release.set()
        deadline = time.monotonic() + 2
        while not discarded and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        return discarded_at_cancel

    assert run(scenario()) == []
    assert discarded == ["resource"]


def test_a_create_storage_client_finishing_after_the_settle_limit_is_closed(monkeypatch):
    monkeypatch.setattr(s3, "_settle_limit_seconds", lambda _config: 0.01)
    fake = FakeS3(gated_calls=frozenset({"list_objects_v2"}))

    async def scenario():
        controller = S3StorageController(client_factory=Factory(fake))
        attempt = asyncio.ensure_future(controller.create_storage(make_config()))
        await wait_until_set(fake.entered)
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        open_at_cancel = fake.closed
        fake.gate.set()
        deadline = time.monotonic() + 2
        while fake.closed == 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        await controller.close()
        return open_at_cancel

    assert run(scenario()) == 0
    assert fake.closed == 1


def test_a_result_produced_after_cancellation_is_discarded():
    release = threading.Event()
    discarded: list[str] = []

    def stubborn_work(_cancel: threading.Event) -> str:
        assert release.wait(timeout=2)
        return "resource"

    async def scenario():
        task = asyncio.ensure_future(run_cooperatively(stubborn_work, 2, discarded.append))
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.01)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())

    assert discarded == ["resource"]


def test_cancelling_a_download_removes_the_temporary_file_and_keeps_the_destination(tmp_path):
    fake = FakeS3.with_layout({"key": b"remote"})
    fake.transfer_mode = "stream"
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")
    storage = storage_for(fake)

    async def scenario():
        task = asyncio.ensure_future(storage.download("key", destination))
        await cancel_when_entered(task, fake)

    run(scenario())

    assert fake.aborted is True
    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]
    assert not fake.download_targets[0].exists()


def test_cancelling_a_download_that_cannot_be_interrupted_never_replaces_the_destination(tmp_path):
    fake = FakeS3.with_layout({"key": b"remote"})
    fake.transfer_mode = "gate"
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"old")
    storage = storage_for(fake)

    async def scenario():
        task = asyncio.ensure_future(storage.download("key", destination))
        await wait_until_set(fake.entered)
        task.cancel()
        await asyncio.sleep(0.02)
        fake.gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())

    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]


def test_storage_is_usable_after_a_cancelled_transfer(tmp_path):
    fake = FakeS3.with_layout({"key": b"remote"})
    fake.transfer_mode = "stream"
    storage = storage_for(fake)

    async def scenario():
        task = asyncio.ensure_future(storage.download("key", tmp_path / "out.bin"))
        await cancel_when_entered(task, fake)
        fake.transfer_mode = "normal"
        return await storage.download("key", tmp_path / "again.bin")

    assert run(scenario()).size_bytes == 6
    assert (tmp_path / "again.bin").read_bytes() == b"remote"


def listing_storage(**overrides: Any) -> tuple[S3Storage, FakeS3]:
    fake = FakeS3.with_layout(LAYOUT)
    return storage_for(fake, **overrides), fake


def test_list_root_returns_immediate_children_and_directories():
    storage, fake = listing_storage()

    listing = run(storage.list(StorageListQuery()))

    assert listing.directory == ""
    assert keys_of(listing) == ["readme.txt"]
    assert listing.directories == ("data/", "other/")
    assert listing.next_cursor is None
    assert fake.arguments_of("list_objects_v2") == [
        {"Bucket": BUCKET, "MaxKeys": 1000, "Delimiter": "/"}
    ]


def test_list_directory_skips_its_marker_and_reports_sub_directories():
    storage, fake = listing_storage()

    listing = run(storage.list(StorageListQuery(directory="data/")))

    assert keys_of(listing) == ["data/a.bin", "data/b.bin"]
    assert listing.directories == ("data/sub/",)
    assert fake.arguments_of("list_objects_v2")[0]["Prefix"] == "data/"


def test_list_directory_without_trailing_slash_is_normalized():
    storage, _ = listing_storage()

    listing = run(storage.list(StorageListQuery(directory="data")))

    assert listing.directory == "data/"
    assert keys_of(listing) == ["data/a.bin", "data/b.bin"]


def test_list_recursive_returns_every_object_without_a_delimiter():
    storage, fake = listing_storage()

    listing = run(storage.list(StorageListQuery(directory="data/", recursive=True)))

    assert keys_of(listing) == ["data/a.bin", "data/b.bin", "data/sub/c.bin", "data/sub/deep/d.bin"]
    assert listing.directories == ()
    assert "Delimiter" not in fake.arguments_of("list_objects_v2")[0]


def test_list_recursive_from_the_root_covers_the_whole_bucket():
    storage, _ = listing_storage()

    listing = run(storage.list(StorageListQuery(recursive=True)))

    assert keys_of(listing) == [
        "data/a.bin",
        "data/b.bin",
        "data/sub/c.bin",
        "data/sub/deep/d.bin",
        "other/x",
        "readme.txt",
    ]


def test_list_reports_sizes():
    storage, _ = listing_storage()

    listing = run(storage.list(StorageListQuery(directory="data/")))

    assert [stored.size_bytes for stored in listing.objects] == [2, 3]


def test_list_of_an_empty_directory_is_empty_and_complete():
    storage, _ = listing_storage()

    listing = run(storage.list(StorageListQuery(directory="empty/")))

    assert (listing.objects, listing.directories, listing.next_cursor) == ((), (), None)


def test_list_does_not_return_a_directory_marker_for_its_own_directory():
    fake = FakeS3.with_layout({"only/": b""})

    listing = run(storage_for(fake).list(StorageListQuery(directory="only/")))

    assert listing.objects == ()


def test_list_paginates_a_recursive_listing_with_cursors():
    storage, fake = listing_storage()

    pages = run(read_all_pages(storage, directory="data/", recursive=True, limit=2))

    assert [keys_of(page) for page in pages] == [
        ["data/a.bin"],
        ["data/b.bin", "data/sub/c.bin"],
        ["data/sub/deep/d.bin"],
    ]
    assert [page.next_cursor is None for page in pages] == [False, False, True]
    assert [call["MaxKeys"] for call in fake.arguments_of("list_objects_v2")] == [2, 2, 2]


def test_list_paginates_a_non_recursive_listing_with_cursors():
    storage, _ = listing_storage()

    pages = run(read_all_pages(storage, limit=1))

    assert [page.directories for page in pages] == [("data/",), ("other/",), ()]
    assert [keys_of(page) for page in pages] == [[], [], ["readme.txt"]]


def test_list_cursor_is_opaque_and_the_provider_token_is_sent_back():
    storage, fake = listing_storage()

    async def scenario():
        first = await storage.list(StorageListQuery(recursive=True, limit=2))
        await storage.list(StorageListQuery(recursive=True, limit=2, cursor=first.next_cursor))
        return first.next_cursor

    cursor = run(scenario())

    assert "tok-" not in cursor
    assert fake.arguments_of("list_objects_v2")[1]["ContinuationToken"] == "tok-2"


def test_list_cursor_may_be_continued_with_another_limit():
    storage, _ = listing_storage()

    async def scenario():
        first = await storage.list(StorageListQuery(recursive=True, limit=2))
        return await storage.list(StorageListQuery(recursive=True, limit=1000, cursor=first.next_cursor))

    assert len(run(scenario()).objects) == 5


def test_list_limit_is_passed_through_at_its_boundaries():
    storage, fake = listing_storage()

    run(storage.list(StorageListQuery(limit=1)))
    run(storage.list(StorageListQuery(limit=1000)))

    assert [call["MaxKeys"] for call in fake.arguments_of("list_objects_v2")] == [1, 1000]


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_list_query_rejects_limits_outside_the_bounds(limit):
    assert error_of(lambda: StorageListQuery(limit=limit)).code


async def first_cursor(storage: S3Storage, **query: Any) -> str:
    listing = await storage.list(StorageListQuery(limit=1, **query))
    assert listing.next_cursor is not None
    return listing.next_cursor


def cursor_fields(cursor: str) -> list[str]:
    return base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split("\x00")


def recode(fields: list[str]) -> str:
    return base64.urlsafe_b64encode("\x00".join(fields).encode()).decode().rstrip("=")


def with_field(index: int, value: str) -> Callable[[str], str]:
    def mutate(cursor: str) -> str:
        fields = cursor_fields(cursor)
        fields[index] = value
        return recode(fields)

    return mutate


@pytest.mark.parametrize(
    "mutate",
    [
        with_field(0, "2"),
        with_field(2, "other/"),
        with_field(3, "i"),
        with_field(4, ""),
        lambda cursor: recode([*cursor_fields(cursor), "extra"]),
        lambda cursor: recode(cursor_fields(cursor)[:-1]),
        lambda cursor: "not a cursor!",
        lambda cursor: "\u00e9" * 8,
        lambda cursor: base64.urlsafe_b64encode(b"\xff\xfe\x00\x00").decode(),
        lambda cursor: "A" * 9000,
        lambda cursor: cursor[:-1] + "!",
    ],
    ids=[
        "other_version",
        "other_directory",
        "other_mode",
        "empty_token",
        "extra_field",
        "missing_field",
        "spaces",
        "non_ascii",
        "not_utf8",
        "oversized",
        "bad_character",
    ],
)
def test_list_rejects_a_malformed_or_misdirected_cursor_without_calling_the_provider(mutate):
    storage, fake = listing_storage()

    async def scenario():
        cursor = await first_cursor(storage, directory="data/", recursive=True)
        calls_before = len(fake.calls)
        bad = mutate(cursor)
        return calls_before, await _code_of(
            storage.list(StorageListQuery(directory="data/", recursive=True, cursor=bad))
        )

    calls_before, code = run(scenario())

    assert code == "invalid_storage_cursor"
    assert len(fake.calls) == calls_before


def test_list_cursor_is_bound_to_directory_and_recursion():
    storage, _ = listing_storage()

    async def scenario():
        cursor = await first_cursor(storage, directory="data/", recursive=True)
        return [
            await _code_of(
                storage.list(StorageListQuery(directory="data/", recursive=False, cursor=cursor))
            ),
            await _code_of(
                storage.list(StorageListQuery(directory="other/", recursive=True, cursor=cursor))
            ),
            await _code_of(storage.list(StorageListQuery(recursive=True, cursor=cursor))),
        ]

    assert run(scenario()) == ["invalid_storage_cursor"] * 3


def test_list_cursor_carries_nothing_derived_from_credentials():
    storage, _ = listing_storage()
    other_storage, _ = listing_storage(
        access_key_id="another-key-id", secret_access_key="another-secret-value"
    )

    async def scenario():
        return [await first_cursor(candidate, recursive=True) for candidate in (storage, other_storage)]

    cursor, other_cursor = run(scenario())

    assert cursor == other_cursor
    assert cursor_fields(cursor) == ["1", BUCKET, "", "r", "tok-1"]


def test_list_sends_an_edited_token_to_the_provider_but_keeps_the_queried_directory():
    storage, fake = listing_storage()

    async def scenario():
        cursor = await first_cursor(storage, directory="data/", recursive=True)
        edited = with_field(4, "tok-3")(cursor)
        return await storage.list(StorageListQuery(directory="data/", recursive=True, cursor=edited))

    listing = run(scenario())

    request = fake.arguments_of("list_objects_v2")[-1]
    assert (request["ContinuationToken"], request["Prefix"]) == ("tok-3", "data/")
    assert keys_of(listing) == ["data/sub/c.bin", "data/sub/deep/d.bin"]


def test_list_maps_a_continuation_token_the_provider_refuses_to_an_invalid_cursor():
    storage, fake = listing_storage()

    async def scenario():
        cursor = await first_cursor(storage, recursive=True)
        fake.fail("list_objects_v2", client_error("InvalidArgument", 400))
        refused = await storage_error(storage.list(StorageListQuery(recursive=True, cursor=cursor)))
        fake.fail("list_objects_v2", client_error("InvalidArgument", 400))
        unrelated = await storage_error(storage.list(StorageListQuery(recursive=True)))
        return refused, unrelated

    refused, unrelated = run(scenario())

    assert (refused.code, unrelated.code) == ("invalid_storage_cursor", "storage_transfer_failed")
    assert_sanitized(refused)
    assert_sanitized(unrelated)


async def storage_error(awaitable: Any) -> KhaiError:
    try:
        await awaitable
    except KhaiError as error:
        return error
    raise AssertionError("expected a KhaiError")


def page_storage(page: dict[str, Any]) -> tuple[S3Storage, list[dict[str, Any]]]:
    """A storage whose client answers every listing with ``page`` and records the requests."""
    requests: list[dict[str, Any]] = []

    class PageClient(FakeS3):
        def list_objects_v2(self, **arguments: Any) -> dict[str, Any]:
            requests.append(arguments)
            return page

    return S3Storage(PageClient(), make_config()), requests


@pytest.mark.parametrize("token", ["tok\x00en", "t" * 4097], ids=["separator", "oversized"])
def test_list_rejects_a_provider_token_it_could_not_carry_back(token):
    storage, _ = page_storage({"IsTruncated": True, "NextContinuationToken": token})

    error = error_of(lambda: run(storage.list(StorageListQuery())))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)


def test_list_rejects_a_wide_unicode_token_whose_cursor_could_not_be_read_back():
    storage, _ = page_storage({"IsTruncated": True, "NextContinuationToken": "\U0001f600" * 3000})

    error = error_of(lambda: run(storage.list(StorageListQuery())))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)


def test_list_carries_a_provider_token_of_the_maximum_length_back_intact():
    token = "t" * 4096
    storage, requests = page_storage({"IsTruncated": True, "NextContinuationToken": token})

    async def scenario():
        first = await storage.list(StorageListQuery(directory="d" * 1000))
        await storage.list(StorageListQuery(directory="d" * 1000, cursor=first.next_cursor))

    run(scenario())

    assert requests[-1]["ContinuationToken"] == token


def test_list_cursor_does_not_work_for_another_bucket():
    storage, _ = listing_storage()
    other_storage, _ = listing_storage(bucket="another-bucket")
    other_storage._client.bucket = "another-bucket"

    async def scenario():
        cursor = await first_cursor(storage, recursive=True)
        return await _code_of(other_storage.list(StorageListQuery(recursive=True, cursor=cursor)))

    assert run(scenario()) == "invalid_storage_cursor"


def test_list_strips_etag_quotes_and_converts_to_utc():
    local_time = datetime(2026, 3, 4, 12, 30, 0, tzinfo=timezone(timedelta(hours=7)))
    fake = FakeS3(
        objects={
            "quoted": StoredObject(b"x", etag='"abc123"', last_modified=local_time),
            "naive": StoredObject(b"x", etag="plain", last_modified=datetime(2026, 3, 4, 1, 2, 3)),
            "blank": StoredObject(b"x", etag='""'),
        }
    )

    listing = run(storage_for(fake).list(StorageListQuery()))
    by_key = {stored.key: stored for stored in listing.objects}

    assert by_key["quoted"].etag == "abc123"
    assert by_key["quoted"].last_modified == "2026-03-04T05:30:00Z"
    assert by_key["naive"].etag == "plain"
    assert by_key["naive"].last_modified == "2026-03-04T01:02:03Z"
    assert by_key["blank"].etag is None


def test_list_hides_non_empty_objects_whose_key_ends_with_a_slash():
    fake = FakeS3.with_layout({"a/": b"content", "b": b"x"})

    listing = run(storage_for(fake).list(StorageListQuery(directory="a/")))

    assert listing.objects == ()


FOREIGN_KEYS = {
    "empty_segment": "data//x",
    "dot_segment": "data/./x",
    "dot_dot_segment": "data/../x",
    "backslash": "data/back\\slash",
    "control_character": "data/bell\x07",
    "trailing_slash_with_content": "data/folder/",
    "oversized": "data/" + "k" * 1100,
}


def test_list_skips_keys_the_contract_cannot_represent():
    fake = FakeS3.with_layout({**{key: b"x" for key in FOREIGN_KEYS.values()}, "data/good": b"x"})

    listing = run(storage_for(fake).list(StorageListQuery(directory="data/", recursive=True)))

    assert keys_of(listing) == ["data/good"]
    assert listing.next_cursor is None


def test_list_skips_sub_directories_the_contract_cannot_represent():
    fake = FakeS3.with_layout({"data//x": b"x", "data/./y": b"y", "data/sub/z": b"z"})

    listing = run(storage_for(fake).list(StorageListQuery(directory="data/")))

    assert listing.directories == ("data/sub/",)
    assert listing.objects == ()


def test_list_continues_past_a_page_that_only_held_unrepresentable_keys():
    storage = storage_for(FakeS3.with_layout({"a//bad": b"x", "b-good": b"x"}))

    pages = run(read_all_pages(storage, recursive=True, limit=1))

    assert [keys_of(page) for page in pages] == [[], ["b-good"]]


@pytest.mark.parametrize(
    "page",
    [
        {"Contents": [{"Key": "a", "Size": "1"}]},
        {"Contents": [{"Key": "a", "Size": -1}]},
        {"Contents": [{"Key": "a", "Size": True}]},
        {"Contents": [{"Size": 1}]},
        {"Contents": ["not-a-dict"]},
        {"CommonPrefixes": [{}]},
        {"IsTruncated": True},
        {"IsTruncated": True, "NextContinuationToken": ""},
    ],
    ids=[
        "text_size",
        "negative_size",
        "bool_size",
        "no_key",
        "bad_entry",
        "bad_prefix",
        "no_token",
        "empty_token",
    ],
)
def test_list_rejects_malformed_provider_pages(page):
    class PageClient(FakeS3):
        def list_objects_v2(self, **arguments: Any) -> dict[str, Any]:
            return page

    error = error_of(lambda: run(S3Storage(PageClient(), make_config()).list(StorageListQuery())))

    assert (error.code, error.info.retryable) == ("storage_transfer_failed", False)


LIST_FAILURES = {
    "missing_bucket": (client_error("NoSuchBucket", 404), "storage_bucket_missing"),
    "head_style_missing": (client_error("404", 404), "storage_bucket_missing"),
    "denied": (client_error("AccessDenied", 403), "storage_access_denied"),
    "throttled": (client_error("Throttling", 400), "storage_unavailable"),
    "outage": (client_error("Whatever", 503), "storage_unavailable"),
    "timeout": (botocore_exceptions.ConnectTimeoutError(endpoint_url=ENDPOINT), "storage_unavailable"),
}


@pytest.mark.parametrize(("failure", "code"), LIST_FAILURES.values(), ids=LIST_FAILURES)
def test_list_maps_provider_failures(failure, code):
    fake = FakeS3()
    fake.fail("list_objects_v2", failure)

    error = error_of(lambda: run(storage_for(fake).list(StorageListQuery())))

    assert error.code == code
    assert dict(error.detail)["operation"] == "list"
    assert_sanitized(error)


def mapped(error: BaseException, operation: str = "download") -> KhaiError:
    return map_s3_error(error, operation)


ERROR_TABLE = {
    "no_such_key": (client_error("NoSuchKey", 404), "download", "storage_object_not_found", False),
    "not_found": (client_error("NotFound", 404), "download", "storage_object_not_found", False),
    "http_404": (client_error("404", 404), "download", "storage_object_not_found", False),
    "no_such_bucket": (client_error("NoSuchBucket", 404), "download", "storage_bucket_missing", False),
    "bucket_check_404": (client_error("404", 404), "create_storage", "storage_bucket_missing", False),
    "list_404": (client_error("404", 404), "list", "storage_bucket_missing", False),
    "upload_404": (client_error("404", 404), "upload", "storage_transfer_failed", False),
    "upload_no_such_key": (client_error("NoSuchKey", 404), "upload", "storage_transfer_failed", False),
    "access_denied": (client_error("AccessDenied", 403), "list", "storage_access_denied", False),
    "http_403": (client_error("403", 403), "list", "storage_access_denied", False),
    "bad_key_id": (client_error("InvalidAccessKeyId", 403), "list", "storage_access_denied", False),
    "bad_signature": (
        client_error("SignatureDoesNotMatch", 403),
        "list",
        "storage_access_denied",
        False,
    ),
    "expired_token": (client_error("ExpiredToken", 400), "list", "storage_access_denied", False),
    "invalid_token": (client_error("InvalidToken", 400), "list", "storage_access_denied", False),
    "owned_elsewhere": (
        client_error("BucketAlreadyExists", 409),
        "create_storage",
        "storage_access_denied",
        False,
    ),
    "slow_down": (client_error("SlowDown", 503), "list", "storage_unavailable", True),
    "request_timeout": (client_error("RequestTimeout", 400), "upload", "storage_unavailable", True),
    "throttling": (client_error("Throttling", 400), "list", "storage_unavailable", True),
    "throttling_exception": (
        client_error("ThrottlingException", 400),
        "list",
        "storage_unavailable",
        True,
    ),
    "request_limit": (client_error("RequestLimitExceeded", 503), "list", "storage_unavailable", True),
    "service_unavailable": (
        client_error("ServiceUnavailable", 503),
        "list",
        "storage_unavailable",
        True,
    ),
    "internal_error": (client_error("InternalError", 500), "list", "storage_unavailable", True),
    "unknown_5xx": (client_error("Strange", 502), "list", "storage_unavailable", True),
    "http_429": (client_error("Strange", 429), "list", "storage_unavailable", True),
    "bad_request": (client_error("InvalidArgument", 400), "upload", "storage_transfer_failed", False),
    "no_connection": (
        botocore_exceptions.EndpointConnectionError(endpoint_url=ENDPOINT),
        "list",
        "storage_unavailable",
        True,
    ),
    "connect_timeout": (
        botocore_exceptions.ConnectTimeoutError(endpoint_url=ENDPOINT),
        "upload",
        "storage_unavailable",
        True,
    ),
    "read_timeout": (
        botocore_exceptions.ReadTimeoutError(endpoint_url=ENDPOINT),
        "download",
        "storage_unavailable",
        True,
    ),
    "connection_closed": (
        botocore_exceptions.ConnectionClosedError(endpoint_url=ENDPOINT),
        "download",
        "storage_unavailable",
        True,
    ),
    "no_credentials": (
        botocore_exceptions.NoCredentialsError(),
        "list",
        "storage_transfer_failed",
        False,
    ),
    "upload_failed": (
        S3UploadFailedError("raw provider text"),
        "upload",
        "storage_transfer_failed",
        False,
    ),
    "os_error": (OSError("raw provider text"), "download", "storage_transfer_failed", False),
    "runtime_error": (RuntimeError("raw provider text"), "download", "storage_transfer_failed", False),
}


@pytest.mark.parametrize(
    ("error", "operation", "code", "retryable"), ERROR_TABLE.values(), ids=ERROR_TABLE
)
def test_error_mapping_table(error, operation, code, retryable):
    result = map_s3_error(error, operation)

    assert (result.code, result.info.retryable) == (code, retryable)
    assert dict(result.detail)["operation"] == operation
    assert_sanitized(result)


def test_error_mapping_follows_the_cause_chain_of_wrapped_errors():
    try:
        try:
            raise client_error("AccessDenied", 403)
        except botocore_exceptions.ClientError as inner:
            raise S3UploadFailedError("raw provider text") from inner
    except S3UploadFailedError as wrapped:
        result = mapped(wrapped, "upload")

    assert result.code == "storage_access_denied"


def test_error_mapping_follows_an_implicit_context_chain():
    try:
        try:
            raise botocore_exceptions.EndpointConnectionError(endpoint_url=ENDPOINT)
        except botocore_exceptions.EndpointConnectionError:
            raise RuntimeError("raw provider text")  # noqa: B904
    except RuntimeError as wrapped:
        result = mapped(wrapped, "upload")

    assert (result.code, result.info.retryable) == ("storage_unavailable", True)


def test_error_mapping_passes_khai_errors_through_unchanged():
    original = ValidationError("invalid_storage_key", "Invalid key", {"field": "key"})

    assert map_s3_error(original, "upload") is original


def test_error_mapping_reports_the_s3_code_only_when_it_is_well_formed():
    assert dict(mapped(client_error("SlowDown", 503), "list").detail) == {
        "operation": "list",
        "s3_code": "SlowDown",
    }
    for code in ("bad code!", "x" * 65, "http://storage-host.invalid"):
        assert dict(mapped(client_error(code, 400), "list").detail) == {"operation": "list"}


def test_error_mapping_never_copies_the_provider_message():
    result = mapped(
        client_error("AccessDenied", 403, message=f"{KEY_ID} {SECRET} {ENDPOINT} req-4711"), "list"
    )

    assert_sanitized(result)
    assert result.message == "The storage provider denied access"


def stubbed_client_for(real: Any, transfers: FakeS3 | None = None) -> Any:
    class View:
        def __getattr__(self, name: str) -> Any:
            transferring = name in ("upload_file", "download_fileobj")
            source = transfers if transfers is not None and transferring else real
            return getattr(source, name)

        def close(self) -> None:
            return None

    return View()


@pytest.fixture(scope="module")
def offline_client():
    return boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="dummy-id",
        aws_secret_access_key="dummy-secret",
        endpoint_url="http://storage.invalid:9000",
    )


EMPTY_PAGE = {"IsTruncated": False, "KeyCount": 0}
RECHECK = {"Bucket": BUCKET, "MaxKeys": 1}


def stubbed_controller(offline_client: Any) -> S3StorageController:
    return S3StorageController(client_factory=lambda _config: stubbed_client_for(offline_client))


def test_create_storage_on_an_existing_bucket_is_valid_for_the_s3_service_model(offline_client):
    with Stubber(offline_client) as stubber:
        stubber.add_response("head_bucket", {}, {"Bucket": BUCKET})
        stubber.add_response("list_objects_v2", EMPTY_PAGE, RECHECK)

        assert isinstance(
            run(stubbed_controller(offline_client).create_storage(make_config())), S3Storage
        )
        stubber.assert_no_pending_responses()


def test_create_storage_provisioning_is_valid_for_the_s3_service_model(offline_client):
    with Stubber(offline_client) as stubber:
        stubber.add_client_error(
            "head_bucket",
            service_error_code="404",
            http_status_code=404,
            expected_params={"Bucket": BUCKET},
        )
        stubber.add_response("create_bucket", {}, {"Bucket": BUCKET})
        stubber.add_response("list_objects_v2", EMPTY_PAGE, RECHECK)

        assert isinstance(
            run(stubbed_controller(offline_client).create_storage(make_config())), S3Storage
        )
        stubber.assert_no_pending_responses()


def test_create_storage_with_a_location_constraint_is_valid_for_the_s3_service_model(offline_client):
    expected = {"Bucket": BUCKET, "CreateBucketConfiguration": {"LocationConstraint": "eu-west-1"}}
    with Stubber(offline_client) as stubber:
        stubber.add_client_error(
            "head_bucket",
            service_error_code="404",
            http_status_code=404,
            expected_params={"Bucket": BUCKET},
        )
        stubber.add_response("create_bucket", {}, expected)
        stubber.add_response("list_objects_v2", EMPTY_PAGE, RECHECK)

        run(stubbed_controller(offline_client).create_storage(make_config(region="eu-west-1")))

        stubber.assert_no_pending_responses()


def test_list_requests_and_responses_are_valid_for_the_s3_service_model(offline_client):
    contents = [{"Key": "data/a.bin", "Size": 2, "ETag": '"abc"', "LastModified": FIXED_TIME}]
    page = {
        "IsTruncated": True,
        "NextContinuationToken": "provider-token",
        "Contents": contents,
        "CommonPrefixes": [{"Prefix": "data/sub/"}],
    }
    first = {"Bucket": BUCKET, "MaxKeys": 5, "Prefix": "data/", "Delimiter": "/"}
    second = {**first, "ContinuationToken": "provider-token"}
    storage = S3Storage(stubbed_client_for(offline_client), make_config())

    async def scenario():
        opening = await storage.list(StorageListQuery(directory="data/", limit=5))
        closing = await storage.list(
            StorageListQuery(directory="data/", limit=5, cursor=opening.next_cursor)
        )
        return opening, closing

    with Stubber(offline_client) as stubber:
        stubber.add_response("list_objects_v2", page, first)
        stubber.add_response("list_objects_v2", {"IsTruncated": False, "KeyCount": 0}, second)

        opening, closing = run(scenario())

        stubber.assert_no_pending_responses()
    assert keys_of(opening) == ["data/a.bin"]
    assert opening.directories == ("data/sub/",)
    assert opening.objects[0].etag == "abc"
    assert closing.next_cursor is None


def test_recursive_list_request_is_valid_for_the_s3_service_model(offline_client):
    storage = S3Storage(stubbed_client_for(offline_client), make_config())

    with Stubber(offline_client) as stubber:
        stubber.add_response(
            "list_objects_v2", {"IsTruncated": False, "KeyCount": 0}, {"Bucket": BUCKET, "MaxKeys": 1000}
        )

        run(storage.list(StorageListQuery(recursive=True)))

        stubber.assert_no_pending_responses()


def test_head_object_requests_are_valid_for_the_s3_service_model(offline_client, tmp_path):
    transfers = FakeS3.with_layout({"key": b"payload"})
    storage = S3Storage(stubbed_client_for(offline_client, transfers), make_config())
    head = {"ContentLength": 7, "ETag": '"abc"', "LastModified": FIXED_TIME}

    with Stubber(offline_client) as stubber:
        stubber.add_response("head_object", head, {"Bucket": BUCKET, "Key": "key"})
        stubber.add_response("head_object", head, {"Bucket": BUCKET, "Key": "key"})

        uploaded = run(storage.upload(source_file(tmp_path, b"payload"), "key"))
        downloaded = run(storage.download("key", tmp_path / "out.bin"))

        stubber.assert_no_pending_responses()
    assert (uploaded.size_bytes, downloaded.size_bytes) == (7, 7)
    assert uploaded.etag == "abc"


def test_stubbed_missing_object_maps_to_not_found(offline_client, tmp_path):
    storage = S3Storage(stubbed_client_for(offline_client, FakeS3()), make_config())

    with Stubber(offline_client) as stubber:
        stubber.add_client_error(
            "head_object",
            service_error_code="404",
            http_status_code=404,
            expected_params={"Bucket": BUCKET, "Key": "absent"},
        )

        error = error_of(lambda: run(storage.download("absent", tmp_path / "out.bin")))

        stubber.assert_no_pending_responses()
    assert error.code == "storage_object_not_found"


def test_storage_telemetry_only_counts_verified_bytes_and_preserves_private_paths(tmp_path):
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    fake = FakeS3()
    source = tmp_path / "PRIVATE_SOURCE"
    source.write_bytes(b"PRIVATE_DATA")

    async def scenario():
        controller = S3StorageController(client_factory=lambda config: fake, telemetry=recorder)
        storage = await controller.create_storage(make_config())
        assert storage is not None
        await storage.upload(source, "PRIVATE_KEY")
        await storage.download("PRIVATE_KEY", tmp_path / "PRIVATE_DESTINATION")
        with pytest.raises(KhaiError):
            await storage.download("PRIVATE_MISSING", tmp_path / "PRIVATE_FAILURE")
        await controller.close()

    asyncio.run(scenario())
    assert recorder.failed_events == 0 and len(events) == 4
    assert events[0].event_name == "storage.initialize" and events[0].outcome == "success"
    for event in events[1:3]:
        assert event.measurements["bytes"] == len(b"PRIVATE_DATA")
        assert event.measurements["duration_ms"] >= 0
    assert events[3].outcome == "error" and "bytes" not in events[3].measurements
    serialized = json.dumps([event.to_dict() for event in events])
    assert all(value not in serialized for value in ("PRIVATE_", KEY_ID, SECRET, ENDPOINT))
