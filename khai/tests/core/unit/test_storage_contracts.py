# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object-storage keys, listing records and the Storage/StorageController protocols."""

import asyncio
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path

import pytest

from khai.core.contracts.storage_objects import (
    MAX_LIST_LIMIT,
    MAX_STORAGE_KEY_BYTES,
    StorageListing,
    StorageListQuery,
    StorageObject,
    normalize_storage_directory,
    validate_storage_key,
)
from khai.core.errors import NotFoundError, SchemaVersionError, ValidationError
from khai.core.interfaces.storage import Storage, StorageConfig, StorageController

SECRET_LOOKING_VALUE = "probe/../value-that-must-not-leak\x00"
LAST_MODIFIED = "2026-10-15T12:30:00Z"


def _error_code(call, *args) -> str:
    with pytest.raises(ValidationError) as captured:
        call(*args)
    assert "value-that-must-not-leak" not in str(captured.value)
    assert "value-that-must-not-leak" not in repr(captured.value.detail)
    return captured.value.code


@pytest.mark.parametrize(
    "key",
    [
        "a",
        "dir/file.txt",
        "a/b/c/d.bin",
        "with space/and-dash_and.dot",
        "...",
        ".hidden",
        "a./.b",
        "unicode/é中文.txt",
        "x" * MAX_STORAGE_KEY_BYTES,
        "é" * (MAX_STORAGE_KEY_BYTES // 2),
    ],
)
def test_valid_keys_are_returned_unchanged(key):
    assert validate_storage_key(key) == key


@pytest.mark.parametrize(
    "key",
    [
        "",
        "/leading",
        "trailing/",
        "a//b",
        "/",
        ".",
        "..",
        "a/./b",
        "a/../b",
        "../a",
        "a/..",
        "back\\slash",
        "nul\x00byte",
        "tab\there",
        "new\nline",
        "bell\x07",
        "delete\x7f",
        "x" * (MAX_STORAGE_KEY_BYTES + 1),
        "é" * (MAX_STORAGE_KEY_BYTES // 2 + 1),
        "lone\ud800surrogate",
    ],
)
def test_invalid_keys_raise_invalid_storage_key(key):
    assert _error_code(validate_storage_key, key) == "invalid_storage_key"


@pytest.mark.parametrize("value", [None, 1, True, 1.5, b"key", ["key"], ("key",)])
def test_non_string_keys_are_rejected(value):
    assert _error_code(validate_storage_key, value) == "invalid_storage_key"


def test_key_errors_name_the_field_but_never_the_value():
    with pytest.raises(ValidationError) as captured:
        validate_storage_key(SECRET_LOOKING_VALUE)
    assert dict(captured.value.detail) == {"field": "key"}
    assert "probe" not in captured.value.message


@pytest.mark.parametrize(
    ("directory", "expected"),
    [
        ("", ""),
        ("a", "a/"),
        ("a/", "a/"),
        ("a/b", "a/b/"),
        ("a/b/", "a/b/"),
        ("unicode/é", "unicode/é/"),
        ("x" * (MAX_STORAGE_KEY_BYTES - 1), "x" * (MAX_STORAGE_KEY_BYTES - 1) + "/"),
    ],
)
def test_directories_normalize_to_one_trailing_separator(directory, expected):
    assert normalize_storage_directory(directory) == expected


@pytest.mark.parametrize(
    "directory",
    [
        "/",
        "//",
        "/a",
        "a//",
        "a//b",
        "a/../b",
        "./a",
        "a/.",
        "a\\b",
        "nul\x00",
        "x" * MAX_STORAGE_KEY_BYTES,
        "lone\ud800",
        None,
        1,
        b"a",
        False,
    ],
)
def test_invalid_directories_raise_invalid_storage_key(directory):
    assert _error_code(normalize_storage_directory, directory) == "invalid_storage_key"


def test_directory_error_names_the_directory_field_only():
    with pytest.raises(ValidationError) as captured:
        normalize_storage_directory(SECRET_LOOKING_VALUE)
    assert dict(captured.value.detail) == {"field": "directory"}


def make_object(**changes) -> StorageObject:
    values = {"key": "data/a.bin", "size_bytes": 3, "etag": "abc", "last_modified": LAST_MODIFIED}
    return StorageObject(**{**values, **changes})


def test_storage_object_round_trips_and_defaults_optional_metadata():
    stored = make_object()
    assert StorageObject.from_dict(stored.to_dict()) == stored
    assert stored.to_dict() == {
        "schema_version": 1,
        "key": "data/a.bin",
        "size_bytes": 3,
        "etag": "abc",
        "last_modified": LAST_MODIFIED,
    }
    bare = StorageObject(key="a", size_bytes=0)
    assert (bare.etag, bare.last_modified) == (None, None)
    assert StorageObject.from_dict(bare.to_dict()) == bare


@pytest.mark.parametrize(
    "changes",
    [
        {"key": "dir/"},
        {"key": ""},
        {"key": "../x"},
        {"key": 5},
        {"size_bytes": -1},
        {"size_bytes": True},
        {"size_bytes": 1.0},
        {"size_bytes": "3"},
        {"etag": ""},
        {"etag": "  "},
        {"etag": 7},
        {"last_modified": "2026-10-15"},
        {"last_modified": "2026-10-15T12:30:00"},
        {"last_modified": "2026-10-15T12:30:00+02:00"},
        {"last_modified": "yesterday"},
        {"last_modified": 1},
    ],
)
def test_storage_object_rejects_invalid_fields(changes):
    with pytest.raises(ValidationError):
        make_object(**changes)


def test_storage_object_accepts_zero_and_explicit_utc_offset():
    assert make_object(size_bytes=0, last_modified="2026-10-15T12:30:00+00:00").size_bytes == 0


def test_records_are_immutable():
    stored = make_object()
    with pytest.raises(FrozenInstanceError):
        stored.key = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        StorageListQuery().limit = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        make_listing().directory = "other/"  # type: ignore[misc]


def test_records_are_keyword_only():
    with pytest.raises(TypeError):
        StorageObject("a", 1)  # type: ignore[misc]
    with pytest.raises(TypeError):
        StorageListQuery("a")  # type: ignore[misc]


def test_query_defaults_and_normalized_prefix():
    query = StorageListQuery()
    assert (query.directory, query.recursive, query.limit, query.cursor) == ("", False, MAX_LIST_LIMIT, None)
    assert query.prefix == ""
    assert StorageListQuery(directory="a/b").prefix == "a/b/"
    assert StorageListQuery(directory="a/b/").prefix == "a/b/"


def test_query_round_trips():
    query = StorageListQuery(directory="a/b", recursive=True, limit=10, cursor="opaque")
    assert StorageListQuery.from_dict(query.to_dict()) == query


@pytest.mark.parametrize("changes", [{"directory": "/a"}, {"directory": "a/../b"}, {"directory": 1}])
def test_query_rejects_invalid_directory(changes):
    with pytest.raises(ValidationError) as captured:
        StorageListQuery(**changes)
    assert captured.value.code in {"invalid_storage_key", "invalid_field"}


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, "10", None])
def test_query_rejects_invalid_limit(limit):
    with pytest.raises(ValidationError):
        StorageListQuery(limit=limit)


def test_query_limit_boundaries():
    assert StorageListQuery(limit=1).limit == 1
    assert StorageListQuery(limit=MAX_LIST_LIMIT).limit == MAX_LIST_LIMIT
    with pytest.raises(ValidationError) as captured:
        StorageListQuery(limit=MAX_LIST_LIMIT + 1)
    assert captured.value.code == "storage_limit_exceeded"


@pytest.mark.parametrize("cursor", ["", "  ", 5, b"x"])
def test_query_rejects_invalid_cursor(cursor):
    with pytest.raises(ValidationError):
        StorageListQuery(cursor=cursor)


def test_query_rejects_non_bool_recursive_flag():
    with pytest.raises(ValidationError):
        StorageListQuery(recursive=1)


def make_listing(**changes) -> StorageListing:
    values = {
        "directory": "data/",
        "objects": (make_object(key="data/a.bin"), make_object(key="data/b.bin")),
        "directories": ("data/sub/",),
        "next_cursor": "next",
    }
    return StorageListing(**{**values, **changes})


def test_listing_round_trips_and_exposes_tuples():
    listing = make_listing()
    assert StorageListing.from_dict(listing.to_dict()) == listing
    assert isinstance(listing.objects, tuple) and isinstance(listing.directories, tuple)
    assert listing.to_dict()["objects"][0]["key"] == "data/a.bin"


def test_listing_defaults_describe_a_complete_page():
    listing = StorageListing(directory="", objects=())
    assert listing.directories == () and listing.next_cursor is None
    assert StorageListing.from_dict(listing.to_dict()) == listing


def test_listing_accepts_recursive_descendants_under_the_directory():
    nested = make_object(key="data/deep/er/file.bin")
    assert make_listing(objects=(nested,), directories=()).objects == (nested,)


def test_root_listing_accepts_any_valid_entries():
    listing = StorageListing(directory="", objects=(make_object(key="top.bin"),), directories=("dir/",))
    assert listing.directories == ("dir/",)


@pytest.mark.parametrize(
    "changes",
    [
        {"directory": "data"},
        {"directory": "/data/"},
        {"directory": "a//"},
        {"objects": (make_object(key="other/a.bin"),)},
        {"objects": (make_object(key="data"),)},
        {"objects": (make_object(key="data/a.bin"), make_object(key="data/a.bin", size_bytes=9))},
        {"directories": ("data/",)},
        {"directories": ("data/sub",)},
        {"directories": ("other/sub/",)},
        {"directories": ("data/sub/", "data/sub/")},
        {"directories": ("data//sub/",)},
        {"directories": ("data/../x/",)},
        {"directories": ("",)},
        {"next_cursor": ""},
        {"next_cursor": " "},
    ],
)
def test_listing_rejects_inconsistent_entries(changes):
    with pytest.raises(ValidationError):
        make_listing(**changes)


def test_listing_error_never_echoes_entry_values():
    with pytest.raises(ValidationError) as captured:
        make_listing(directories=("data/value-that-must-not-leak/../",))
    assert "value-that-must-not-leak" not in str(captured.value) + repr(captured.value.detail)


@pytest.mark.parametrize("record", [make_object(), StorageListQuery(), make_listing()])
def test_records_reject_unknown_fields_and_newer_schema(record):
    encoded = record.to_dict()
    with pytest.raises(ValidationError) as unknown:
        type(record).from_dict({**encoded, "surprise": 1})
    assert unknown.value.code == "unknown_field"
    with pytest.raises(SchemaVersionError):
        type(record).from_dict({**encoded, "schema_version": 2})
    with pytest.raises(SchemaVersionError):
        type(record).from_dict({**encoded, "schema_version": True})


def test_from_dict_rejects_missing_required_fields_and_bad_nested_records():
    with pytest.raises(ValidationError) as captured:
        StorageObject.from_dict({"schema_version": 1, "key": "a"})
    assert captured.value.code == "missing_field"
    encoded = make_listing().to_dict()
    encoded["objects"][0]["key"] = "../escape"
    with pytest.raises(ValidationError):
        StorageListing.from_dict(encoded)


def test_replace_revalidates_records():
    with pytest.raises(ValidationError):
        replace(make_object(), key="a/")
    with pytest.raises(ValidationError):
        replace(StorageListQuery(), limit=0)


class MemoryStorage:
    """Minimal in-memory Storage proving the protocol is satisfiable."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    async def upload(self, source: Path, key: str) -> StorageObject:
        validate_storage_key(key)
        data = source.read_bytes()
        self.blobs[key] = data
        return StorageObject(key=key, size_bytes=len(data))

    async def download(self, key: str, destination: Path) -> StorageObject:
        validate_storage_key(key)
        if key not in self.blobs:
            raise NotFoundError("storage_object_not_found", "Storage object not found")
        destination.write_bytes(self.blobs[key])
        return StorageObject(key=key, size_bytes=len(self.blobs[key]))

    async def list(self, query: StorageListQuery) -> StorageListing:
        keys = sorted(key for key in self.blobs if key.startswith(query.prefix))
        objects, directories = [], set()
        for key in keys:
            rest = key[len(query.prefix) :]
            if "/" in rest and not query.recursive:
                directories.add(query.prefix + rest.split("/", 1)[0] + "/")
            else:
                objects.append(StorageObject(key=key, size_bytes=len(self.blobs[key])))
        return StorageListing(
            directory=query.prefix, objects=tuple(objects), directories=tuple(sorted(directories))
        )


@dataclass(frozen=True)
class FakeConfig(StorageConfig):
    name: str = "memory"

    def describe(self):
        return {"provider": "memory"}


class MemoryController:
    """Minimal controller following the documented create/close rules."""

    def __init__(self) -> None:
        self.config: StorageConfig | None = None
        self.storage: Storage | None = None
        self.provisioned: set[str] = set()

    async def create_storage(self, config: StorageConfig) -> Storage | None:
        if not isinstance(config, FakeConfig):
            return None
        if self.storage is not None:
            return self.storage if config == self.config else None
        self.provisioned.add(config.name)
        self.config, self.storage = config, MemoryStorage()
        return self.storage

    async def close(self) -> None:
        self.config, self.storage = None, None


class NotAStorage:
    async def upload(self, source: Path, key: str) -> StorageObject: ...

    async def download(self, key: str, destination: Path) -> StorageObject: ...


class CannotClose:
    async def create_storage(self, config: StorageConfig) -> Storage | None: ...


class SeparateLifecycleSteps:
    async def configure(self, config: StorageConfig) -> None: ...

    async def setup(self) -> None: ...

    async def initialize(self) -> Storage: ...

    async def close(self) -> None: ...


def test_protocols_are_runtime_checkable_and_detect_missing_methods():
    assert isinstance(MemoryStorage(), Storage)
    assert isinstance(MemoryController(), StorageController)
    assert not isinstance(NotAStorage(), Storage)
    assert not isinstance(CannotClose(), StorageController)
    assert not isinstance(SeparateLifecycleSteps(), StorageController)
    assert not isinstance(object(), Storage)
    assert not isinstance(MemoryStorage(), StorageController)
    assert not isinstance(MemoryController(), Storage)


def test_storage_config_is_abstract_and_concrete_configs_describe_safely():
    with pytest.raises(TypeError):
        StorageConfig()  # type: ignore[abstract]

    class Incomplete(StorageConfig):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]
    assert FakeConfig().describe() == {"provider": "memory"}


def test_fake_controller_and_storage_support_the_documented_flow(tmp_path):
    async def scenario():
        controller = MemoryController()
        assert await controller.create_storage(object()) is None
        storage = await controller.create_storage(FakeConfig())
        assert storage is not None
        assert controller.provisioned == {"memory"}
        assert await controller.create_storage(FakeConfig()) is storage
        assert await controller.create_storage(FakeConfig(name="other")) is None

        source = tmp_path / "in.bin"
        source.write_bytes(b"abc")
        stored = await storage.upload(source, "data/in.bin")
        await storage.upload(source, "data/sub/deep.bin")
        assert stored.size_bytes == 3

        shallow = await storage.list(StorageListQuery(directory="data"))
        assert [item.key for item in shallow.objects] == ["data/in.bin"]
        assert shallow.directories == ("data/sub/",)
        deep = await storage.list(StorageListQuery(directory="data", recursive=True))
        assert [item.key for item in deep.objects] == ["data/in.bin", "data/sub/deep.bin"]

        target = tmp_path / "out.bin"
        assert (await storage.download("data/in.bin", target)).size_bytes == 3
        assert target.read_bytes() == b"abc"
        with pytest.raises(NotFoundError):
            await storage.download("missing", target)
        await controller.close()
        await controller.close()
        replacement = await controller.create_storage(FakeConfig(name="other"))
        assert replacement is not None and replacement is not storage

    asyncio.run(scenario())
