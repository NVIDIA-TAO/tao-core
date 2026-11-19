# Object-storage contracts

Passive async protocols and schema-one records for key/prefix object storage. Core owns no client, credential handling or I/O; concrete providers (for example S3-like storage) live in khai.integrations and are injected by the application. Modules: `contracts/storage_objects.py` (records and key rules) and `interfaces/storage.py` (`StorageConfig`, `Storage`, `StorageController`). `contracts/storage.py` (RunMutation) is unrelated.

## Lifecycle

`create_storage(config)` -> use the returned `Storage` -> `close()`.

- `create_storage` validates a provider `StorageConfig`, provisions the backing resource if it is absent (for S3: the bucket), then rechecks readiness (reachable, authorized, resource present and usable for the Storage operations) before returning the `Storage`. Provisioning never alters an existing resource's contents or settings, and a resource owned by someone else is a failure.
- A failure returns `None` instead of raising, and the provider logs its stable code (see [Error codes](#error-codes)). The controller then holds nothing and a later call may succeed. Cancellation is never reported as `None`.
- While a `Storage` exists, `create_storage` with an equal configuration returns that same `Storage`; a different configuration returns `None` (logged as `storage_already_initialized`) until `close`.
- `close` is idempotent and releases provider clients; a `Storage` obtained earlier then raises `storage_closed`, and `create_storage` may be called again.

Because provisioning is part of `create_storage`, a misspelled resource name provisions a new, empty resource instead of failing.

`StorageConfig` is an abstract base with `describe()` returning a secret-free summary. It is not a wire record: concrete configs may hold credentials, and core never serializes or logs them.

## Keys and directories

A key is a UTF-8 string of at most 1024 bytes of "/"-separated segments. Rejected: empty keys, a leading or trailing "/", empty, "." or ".." segments, backslashes, ASCII control characters (including NUL and DEL), non-strings and text that cannot be encoded as UTF-8. Violations raise `invalid_storage_key` with `{"field": ...}` and never echo the value.

There are no directory objects. A directory is a key prefix: `""` is the root, otherwise the path with exactly one trailing "/". `normalize_storage_directory` accepts `"a/b"` or `"a/b/"` and returns `"a/b/"`.

## Records

- `StorageObject`: `key`, `size_bytes` (>= 0), optional `etag` and `last_modified`. The `etag` is an opaque provider version tag, not a content checksum. `last_modified` is a provider-supplied explicit UTC timestamp; core never generates one.
- `StorageListQuery`: `directory`, `recursive`, `limit` (1..1000, default 1000) and an opaque `cursor`. `prefix` returns the normalized directory. A limit above the maximum raises `storage_limit_exceeded`.
- `StorageListing`: normalized `directory`, `objects`, `directories` and `next_cursor`. Every object key lies under the directory; every directory entry is a valid prefix ending in "/" and strictly below it; neither list has duplicates. An entry outside the directory, a duplicate, or a directory entry that does not end in "/" or is not strictly below the directory raises `invalid_storage_listing`. A `directory` that is not normalized, or a directory entry that breaks the key rules (for example an empty or "." segment), raises `invalid_storage_key`. Both carry only `{"field": ...}`. Whether entries are immediate children or descendants is decided by the query's `recursive` flag and checked by the provider's tests, not by the record.

Record-level invalid numbers or timestamps use the shared `invalid_field`/`invalid_time` codes of the wire layer.

## Operations

- `upload(source, key)` stores a regular local file, replacing any existing object (no overwrite flag), and returns the stored object's metadata.
- `download(key, destination)` writes atomically: a temporary file in the destination directory, then replace. Failure or cancellation leaves no partial destination. The destination's parent must exist. No overwrite flag: an existing destination file is replaced.
- `list(query)` returns one bounded page. Non-recursive lists immediate child objects plus sub-directory prefixes; recursive lists every object under the prefix. Continue with `listing.next_cursor`; `None` means complete. A malformed cursor or one reused with another directory/recursion mode raises `invalid_storage_cursor`. An edited cursor never returns entries outside the queried directory; whether other edits are detected is provider-defined. Ordering and consistency are the provider's; core promises none, and a provider documents any eventual consistency.

Transfers are file based so that providers stream data rather than hold whole objects in memory.

## Cancellation and timeouts

Every method is a coroutine and must propagate `asyncio.CancelledError`. Providers bound network waits with explicit timeouts and keep blocking I/O off the event loop. Cancellation stops a transfer cooperatively where the provider can, but a request already in flight may still complete remotely; cancellation does not prove nothing was stored. After an uncertain upload, list or inspect the key before retrying.

## Error codes

Messages are fixed sanitized text; details carry only safe scalars such as `{"operation": "upload"}`. Provider messages, request ids, endpoints and credentials are never included. `Storage` operations raise these errors; `create_storage` returns `None` instead and providers log the code.

| Code | Type | Meaning |
| --- | --- | --- |
| `invalid_storage_config` | ValidationError | Configuration rejected by the provider. |
| `invalid_storage_key` | ValidationError | Key or directory violates the key rules. |
| `invalid_storage_path` | ValidationError | Local file missing or not regular, or destination directory missing or unusable. |
| `invalid_storage_cursor` | ValidationError | Cursor is blank, malformed or from another scope. |
| `storage_limit_exceeded` | ValidationError | Page limit or configured transfer size limit exceeded. |
| `invalid_storage_listing` | ValidationError | Listing entries inconsistent with the directory (record validation). |
| `storage_already_initialized` | ConflictError | `create_storage` with a different configuration while a Storage exists (logged; `None` returned). |
| `storage_closed` | ConflictError | Operation after `close`. |
| `storage_object_not_found` | NotFoundError | No object at the key. |
| `storage_bucket_missing` | NotFoundError | Backing resource absent, for example removed after the Storage was created; remedy is `close()` then `create_storage()`. |
| `storage_access_denied` | ProviderError (not retryable) | Credentials rejected or not permitted. |
| `storage_unavailable` | ProviderError (retryable) | Connect/read timeout, server error or throttling. |
| `storage_transfer_failed` | ProviderError (not retryable) | Transfer failed for another provider or I/O reason. |
| `storage_dependency_missing` | CapabilityError | Optional provider SDK is not installed. |

## Deliberately not in this contract

- Checksums and `ArtifactRef` publication: integrity evidence and immutable references belong to a layer above storage.
- Object versioning, deletion, copy/move, metadata or tag updates and signed URLs.
- Credential resolution, retry policy and endpoint configuration: provider concerns.
