# S3-compatible object storage

`storage/s3.py` implements the core object-storage ports
(`khai.core.interfaces.storage`) for any S3-compatible endpoint (AWS S3, SeaweedFS,
MinIO and similar) by wrapping the real boto3 SDK. Install the optional dependency
with `pip install -e '.[s3]'`. Importing the modules performs no I/O and does not
import boto3; boto3 is imported only when the default client is built, and a missing
SDK raises `storage_dependency_missing`.

This is the object-store transport only. It does not publish artifacts: there is no
SHA-256 digest, no `ArtifactRef` and no Execution Controller wiring here (see
[Not implemented](#not-implemented)). It is also unrelated to the `compute/storage.py`
StoragePlugin scaffold in the [component map](components.md), which is about
execution-target locations.

The storage contracts it implements are in khai.core, which is in the same source
tree and `khai` distribution as this package (see [Tests](#tests)).

## Modules

| Module | Contents |
| --- | --- |
| `storage/s3.py` | `S3StorageController`, `S3Storage`. Re-exports `S3StorageConfig`, `RedactedSecret` and `build_boto3_client`. |
| `storage/s3_config.py` | `S3StorageConfig`, `RedactedSecret`: validation and redaction. |
| `storage/s3_client.py` | `build_boto3_client`: an SDK client isolated from ambient AWS configuration. |
| `storage/s3_worker.py` | Cooperative cancellation of blocking SDK work in worker threads. |
| `storage/s3_errors.py` | The single boto3/botocore to KHAI error mapper, local I/O translation and lifecycle conflicts. |
| `storage/s3_cursor.py` | Scope-bound list cursors. |
| `storage/s3_presign.py` | `PresignRequest`, `PresignedRequest`, `S3Presigner`: local SigV4 signing of GET, PUT and ListObjectsV2 requests. |
| `storage/s3_endpoints.py` | `S3Endpoint`, `S3EndpointRegistry`: in-memory endpoint credentials with a default endpoint for `s3://` URLs. |

## Controller and Storage

- **`S3StorageController(*, client_factory=None)`** inherits core's
  `StorageController`. It owns one bucket's `Storage`. `client_factory(config)`
  replaces the default boto3 client builder (a test seam); the default is
  `build_boto3_client`.
- **`S3Storage`** inherits core's `Storage` and wraps the boto3 client for exactly
  one bucket. Obtain it only from `create_storage()`; do not construct it directly.

### Lifecycle

```
create_storage(config) -> use Storage -> close
```

| Call | Behavior |
| --- | --- |
| `create_storage(config)` | Validates the config, builds one client, then `head_bucket`; if the bucket is missing, `create_bucket` (a concurrent `BucketAlreadyOwnedByYou` counts as success, a non-default `region` is sent as the `LocationConstraint`). It then rechecks with `list_objects_v2(MaxKeys=1)`, the permission `Storage.list` needs, and returns the `S3Storage`. It never changes an existing bucket's contents or configuration. |
| failure | Any storage failure returns `None` and is logged at WARNING by the `khai.integrations.storage.s3` logger with only the code, the retryable flag and safe details, for example `S3 storage was not created: storage_access_denied (retryable=False, details={'operation': 'create_storage', 's3_code': '403'})`. The client is closed and the controller holds nothing, so a later call may succeed. A bucket owned by someone else (`BucketAlreadyExists`) is `storage_access_denied`; anything that is not an `S3StorageConfig` is `invalid_storage_config`. |
| repeated calls | While a `Storage` exists, an equal config returns that same `Storage`; a different config returns `None` (logged as `storage_already_initialized`) until `close()`. |
| `close()` | Idempotent. Stops in-flight `Storage` operations cooperatively, waits for their worker threads, then closes the client. Operations still running fail with `storage_closed`, and every `S3Storage` obtained earlier raises `storage_closed` for later calls. `create_storage()` may be called again afterwards and builds a new client and `S3Storage`. |

Calls are serialized by an `asyncio.Lock`; `Storage` operations are not, so
concurrent transfers are allowed. Cancelling `create_storage()` raises
`CancelledError`; it is never reported as `None`.

Because the bucket is created when it is missing, a misspelled bucket name creates a
new, empty bucket instead of failing. The return value alone also does not say
whether a failure is retryable (an outage) or permanent (wrong credentials, a bucket
owned by someone else); the log line does.

## Configuration

`S3StorageConfig` is a frozen, keyword-only dataclass. Every field is validated at
construction; an invalid field raises `ValidationError("invalid_storage_config")`
whose details contain only `{"field": "<name>"}`, never the key id, secret or URL.
Nothing is read from the environment.

| Field | Default | Validation and meaning |
| --- | --- | --- |
| `endpoint_url` | required | `http://` or `https://` URL with a host name or IP literal; no user info, query, fragment, whitespace, control characters or any of ``\ < > " ^ ` { } \| %``; the path must be empty or `/`; at most 2048 characters. A trailing `/` is stripped. |
| `bucket` | required | 3-63 characters: lowercase letters, digits, hyphen, dot; starts and ends alphanumeric; no `..`. |
| `access_key_id` | required | A string (wrapped immediately) or a `RedactedSecret`; non-empty, at most 1024 characters, no whitespace or control characters. |
| `secret_access_key` | required | A string (wrapped immediately) or a `RedactedSecret`; same character rules as the key id. |
| `region` | `"us-east-1"` | Lowercase letters, digits and hyphens, starting alphanumeric, at most 63 characters. Used for signing and as the `LocationConstraint` when `create_storage()` creates the bucket outside `us-east-1`. |
| `addressing_style` | `"path"` | `"path"`, `"virtual"` or `"auto"`, passed to botocore. Path style is what the SeaweedFS endpoint used for testing needs. |
| `connect_timeout_seconds` | `5` | Number greater than 0 that is finite as a float (an integer too large for a float is rejected). No upper bound is enforced. |
| `read_timeout_seconds` | `60` | Same rule as `connect_timeout_seconds`. This bounds each socket read, not a whole transfer. |
| `max_attempts` | `3` | Integer 1-10: the total number of tries of one request, the first included, in botocore's `standard` retry mode (bounded, with backoff). s3transfer separately re-reads an interrupted download body up to 5 times; that loop is not governed by this setting. |
| `max_object_bytes` | `None` | If set, an integer greater than 0 limiting each upload (local size) and download (remote size). Exceeding it raises `storage_limit_exceeded` before any data moves. It does not limit listings. |
| `ca_bundle` | `None` | If set, an absolute `Path` to a PEM file. Not touched at construction. |

`describe()` returns only `provider`, `endpoint` (host and optional port), `bucket`
and `region`. The config `repr` is built from `describe()`.

## Credentials and redaction

The composition root reads the key id and secret from its own secret source (the
credential resolver or a vault, never a file in the repository) and builds the
config. No credential belongs in source, examples, events or logs.

- Both credentials are held in `RedactedSecret`, which hides the value from `repr`,
  `str`, `format` and f-strings, from `copy`/`deepcopy` (they return the same
  wrapper), from `vars()`, `dataclasses.asdict` and dataclass `repr` (they show the
  wrapper) and from pickling (raises `TypeError`). The value is available only
  through `reveal()`, which is called at the single client-construction boundary.
  Comparison is constant-time and the hash is constant.
- Errors carry fixed messages and, at most, `operation`, a validated `s3_code` or a
  config `field`. botocore's message text, request ids, endpoints, credentials and
  local file paths are never copied. Errors are raised with an empty `__cause__` and
  `__context__`, so the original SDK or `OSError` exception is not reachable through
  the exception chain either.
- Pagination cursors carry nothing derived from the credentials.
- Out of this module's control: enabling DEBUG logging for the `boto3`/`botocore`
  loggers can expose request details such as endpoints, bucket and key names and the
  access key id inside signed headers. Keep it off outside local debugging.
- A plain `str` credential passed by the caller stays in the caller's memory; build
  the config from a short-lived value where that matters.

### Isolation from ambient AWS configuration

Each client is built on its own botocore session whose settings come from the config
alone. Not consulted: `AWS_PROFILE`/`AWS_DEFAULT_PROFILE` and every other `AWS_*`
setting botocore resolves (region, endpoint URLs, retry mode and attempts, checksum
behavior, FIPS and dual-stack endpoints, defaults mode, `AWS_DATA_PATH` and the S3
section variables such as `AWS_S3_US_EAST_1_REGIONAL_ENDPOINT`); the shared config
and credentials files (`~/.aws/config`, `~/.aws/credentials`, `AWS_CONFIG_FILE`,
`AWS_SHARED_CREDENTIALS_FILE`); and customer service models under `~/.aws/models`.
Ambient credentials (`AWS_ACCESS_KEY_ID`, `AWS_SESSION_TOKEN`) are never used.
`verify` is always passed explicitly, so `AWS_CA_BUNDLE` cannot change certificate
verification. Proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`)
are still honored.

## TLS and plaintext

- `https://` endpoints always verify certificates; there is no option to disable
  verification. `ca_bundle` selects the PEM file botocore trusts for this client. It
  **replaces** the default trust store rather than adding to it, so the file must
  contain every root the endpoint chain needs.
- `http://` is accepted only because the endpoint is configured explicitly; use it
  for a trusted network. SigV4 signing means the secret is never sent, but object
  data, keys and signed request headers then travel unencrypted, and the endpoint's
  identity is not verified. Use `https://` anywhere else.
- A TLS verification failure (including an unreadable `ca_bundle`) surfaces as the
  non-retryable `storage_transfer_failed`.

## Usage

All values below are placeholders.

```python
from pathlib import Path

from khai.core.contracts.storage_objects import StorageListQuery
from khai.integrations.storage.s3 import S3StorageConfig, S3StorageController

config = S3StorageConfig(
    endpoint_url="https://s3.example.invalid",
    bucket="example-bucket",
    access_key_id=key_id_from_secret_source,
    secret_access_key=secret_from_secret_source,
    max_object_bytes=5 * 1024**3,
)
controller = S3StorageController()
try:
    storage = await controller.create_storage(config)   # creates the bucket if missing
    if storage is None:
        raise RuntimeError("S3 storage unavailable; see the logged failure code")

    stored = await storage.upload(Path("weights.bin"), "projects/p1/weights.bin")
    await storage.download("projects/p1/weights.bin", Path("copy.bin"))

    query = StorageListQuery(directory="projects/p1/", limit=100)
    while True:
        page = await storage.list(query)
        for item in page.objects:
            print(item.key, item.size_bytes)
        if page.next_cursor is None:
            break
        query = StorageListQuery(directory="projects/p1/", limit=100, cursor=page.next_cursor)
finally:
    await controller.close()
```

## Semantics

- **Keys and directories.** Keys are object-store keys validated by core
  (`validate_storage_key`). A directory is a key prefix ending in `/`; no directory
  object exists. `directory=""` is the bucket root.
- **upload(source, key).** `source` must be an existing regular file
  (`invalid_storage_path` otherwise). The file is streamed by boto3's transfer
  manager (multipart for large files). An existing object is replaced. After the
  transfer a `head_object` verifies that the stored size equals the local size
  observed before sending; a mismatch (for example the file changed meanwhile) is
  `storage_transfer_failed`. Returns the stored object's metadata.
- **download(key, destination).** The destination's parent directory must exist and
  be writable, and the destination must not be a directory (`invalid_storage_path`).
  The object is checked with `head_object` first (missing: `storage_object_not_found`;
  over the limit: `storage_limit_exceeded`). The data is then streamed with
  `download_fileobj` into a private (`0600`) `.khai-download-*.part` file in the
  destination directory, which is the only file the transfer creates; it is seekable,
  so the transfer manager still writes ranges concurrently. The file is fsynced,
  size-checked against the remote `ContentLength` and moved over the destination with
  `os.replace`, so the result has mode `0600`. The staging file is removed on every
  failure or cancellation, and a partial destination is never left behind.
- **list(query).** One page per call. A non-recursive query uses the `/` delimiter
  and returns immediate child objects plus sub-directory prefixes in `directories`;
  a recursive query returns every object under the prefix. `limit` (1-1000) is the
  S3 `MaxKeys`, which counts objects and prefixes together, so a page can hold fewer
  entries than `limit`, even none, and still carry a `next_cursor`: loop until it is
  `None`. Order and consistency are whatever the endpoint provides; this module adds
  no consistency guarantee, so a listing right after a write is only as fresh as the
  provider makes it.
- **Listing filters.** Keys and sub-directory prefixes that core's key rules cannot
  represent are skipped, never failing the listing: directory markers and any other
  key ending in `/` (even a non-empty object), and keys with an empty, `.` or `..`
  segment, a backslash, a control character or more than 1024 bytes. Such objects
  cannot be downloaded through this interface either. Paging continues normally, so
  a page may come back empty with a `next_cursor`. `etag` is the endpoint's opaque
  tag with quotes removed, not a content checksum (multipart ETags are not an MD5).
  `last_modified` is UTC ISO-8601 ending in `Z` as reported by the endpoint.
- **Cursors.** `next_cursor` is opaque: an unauthenticated encoding of the S3
  continuation token with the bucket, directory and recursive flag of its listing.
  Reusing it with another bucket, directory or recursion mode, or a malformed cursor,
  raises `invalid_storage_cursor` without contacting the endpoint. It is not bound to
  `limit`. An edited token is sent to the endpoint, which either refuses it (S3's
  `InvalidArgument`, mapped to `invalid_storage_cursor`) or reads it as a position:
  SeaweedFS accepts arbitrary tokens. Either way the request prefix comes from the
  query, never from the cursor, so an edited cursor cannot list outside its directory.
- **Integrity.** Only the size is verified. This is not content verification, and an
  object replaced between the `head_object` check and the transfer is not detected
  unless its size differs.

## Cancellation and concurrency

Blocking boto3 calls run in worker threads. A thread cannot be killed, so
cancellation is cooperative. When the awaiting task is cancelled, a flag is set that
the transfer progress callback checks. The callback then raises an exception that
botocore does not retry and s3transfer treats as a failed transfer, so the transfer
stops at once and a multipart upload is aborted. That needs botocore 1.40.28 or later,
the first release that re-raises `concurrent.futures.CancelledError` from a request
instead of retrying it; the `s3` extra therefore requires `boto3>=1.40.28`. `CancelledError` reaches the caller
only after the worker thread has finished, including that abort and the removal of a
download's staging file; a download never replaces its destination after the flag is
set. Against the SeaweedFS test endpoint, five cancelled 30 MiB multipart uploads
returned `CancelledError` 13 ms (median; 15 ms at most) after the transfer resumed and
left no object and no pending multipart upload; five cancelled downloads took 4 ms
(median) and left no local file.

`close()` uses the same mechanism for every in-flight operation, waits for the
worker threads and only then closes the client. A cancelled `create_storage()` also
waits for its worker thread, and any client that thread built is closed.

The wait for a worker is bounded by `2 * max_attempts * (connect_timeout_seconds +
read_timeout_seconds + 20)` seconds (510 s with the defaults): the request in flight
plus one cleanup request, each using every attempt and the longest standard-mode
retry delay. A worker still running after that is logged at WARNING and abandoned;
its own cleanup still runs, and a client that a cancelled `create_storage()` builds
after the wait gave up is closed when it arrives (by the worker itself, and by a
completion callback while the event loop is alive), so `close()` need not recover it.

Residual limits, stated plainly:

- Requests without progress callbacks (HEAD, LIST, bucket calls and the body of an
  empty upload) run to completion, within the configured timeouts and attempts,
  before cancellation takes effect. A request already in flight may still complete
  remotely, so cancellation is never proof that nothing was stored; the remote state
  of a cancelled upload is unknown until listed again.
- Transfers use the interpreter's default thread pool. There is no locking across
  processes or hosts; concurrent writers to one key follow the endpoint's last-writer
  semantics. Nothing here serializes concurrent `Storage` calls.
- Retries are the SDK's bounded `standard` mode; the provider adds no retry loop. A
  retryable error describes an observation, not permission to blindly resubmit an
  uncertain upload.

## Errors

Every error is a core `KhaiError` with a fixed sanitized message. `details` hold
only `operation` and, when it matches `[A-Za-z0-9_.-]{1,64}`, `s3_code`. `Storage`
operations raise these errors; `create_storage()` returns `None` instead and logs the
code.

| Code | Type | Raised when |
| --- | --- | --- |
| `invalid_storage_config` | ValidationError | An invalid `S3StorageConfig` field, raised by its constructor (details: `field`), or a non-S3 config passed to `create_storage()` (logged). |
| `invalid_storage_key` | ValidationError | A key or directory passed by the caller violates core's key rules. Keys met while listing are skipped instead. |
| `invalid_storage_path` | ValidationError | Upload source missing or not a regular file; download destination parent missing, not searchable or not writable; destination is a directory. |
| `invalid_storage_cursor` | ValidationError | Malformed cursor, a cursor used for another bucket, directory or recursion mode, or a continuation token the endpoint refuses. |
| `storage_limit_exceeded` | ValidationError | Upload or download larger than `max_object_bytes`. |
| `storage_already_initialized` | ConflictError | `create_storage()` with a different config while a `Storage` exists (logged). |
| `storage_closed` | ConflictError | Any operation on a `Storage` of a closed controller, including one stopped by `close()`. |
| `storage_object_not_found` | NotFoundError | Download of a missing key. |
| `storage_bucket_missing` | NotFoundError | `NoSuchBucket`, or a 404 from `list_objects_v2`, for example after the bucket was deleted; during `create_storage()` a missing bucket is created instead. Remedy: `close()`, then `create_storage()`. |
| `storage_access_denied` | ProviderError, not retryable | `AccessDenied`, 403, `InvalidAccessKeyId`, `SignatureDoesNotMatch`, `ExpiredToken`, `InvalidToken`, `BucketAlreadyExists` (bucket owned by someone else). |
| `storage_unavailable` | ProviderError, retryable | Endpoint connection failure, connect or read timeout, closed connection, HTTP 5xx or 429, `SlowDown`, `RequestTimeout`, `Throttling`, `RequestLimitExceeded`, `ServiceUnavailable`, `InternalError`. |
| `storage_transfer_failed` | ProviderError, not retryable | Any other SDK or S3 failure; a local file failure during a transfer (source vanished, disk full, destination could not be replaced); TLS verification failure; stored or downloaded size mismatch; a provider response lacking valid metadata or carrying a continuation token whose cursor would exceed the readable size (8192 characters). |
| `storage_dependency_missing` | CapabilityError | boto3 is not installed (`pip install -e '.[s3]'`). |

A 404 or `NotFound` is read by operation: `storage_object_not_found` for download,
`storage_bucket_missing` for `create_storage` and `list`, and for upload it falls
through to `storage_transfer_failed`. Cancellation is never mapped to a
storage error: the cancelled caller receives `CancelledError`.

## Presigned requests

`S3Storage.presign(request)` and `S3Presigner(config).presign(request)` sign a `PresignRequest` (GET or PUT of one object, or one ListObjectsV2 page of a prefix with its continuation token) without contacting the endpoint: botocore computes a SigV4 query signature from the configuration, so a host can sign with no network access to the storage. The result carries the HTTP method, the URL (hidden from `repr`) and its UTC expiry; the lifetime is 1 second to 7 days. A presigned URL is a bearer credential until it expires: never log it. Listing URLs ask for `encoding-type=url`, so a consumer decodes keys when the response says so. SDK refusals become `storage_presign_failed` without echoing the request.

`S3EndpointRegistry` keeps endpoint credentials in memory (`put`, `remove`, `make_default`, `endpoint_for(object_url)`) and reuses one presigner per endpoint and bucket; replacing or removing an endpoint closes its presigners. Signing always uses path-style URLs. Nothing is persisted.

## Not implemented

- No delete, copy, move, metadata update, multipart presigned uploads, versioning, object
  locking, lifecycle rules, tagging or server-side encryption selection.
- No content digest and no `ArtifactRef` publication; verified artifact publication
  through Storage Controller plugins and the Execution Controller wiring remain
  future work. Callers that need integrity beyond size must add it above this layer.
- No credential resolver integration: the caller supplies the key id and secret.
- No recursive directory upload or download; transfers are single files.
- `ca_bundle` cannot extend the default trust store.

## Tests

The unit tests drive the provider through a fake client injected via
`client_factory`, plus real offline boto3 clients for service-model, retry and
isolation checks. They need no network, but they import boto3 (install the `test` or
`s3` extra) and the khai.core storage contracts, which are in this source tree. From
the `khai/` folder:

```sh
python -m pytest tests/integrations/unit/test_s3_storage.py
```

The live tests in `tests/integrations/integration/test_s3_storage_live.py` run the same
operations against a real S3-compatible endpoint and are opt-in: they skip unless
boto3 is installed and the environment variables `KHAI_S3_TEST_ENDPOINT`,
`KHAI_S3_TEST_ACCESS_KEY_ID`, `KHAI_S3_TEST_SECRET_ACCESS_KEY` and
`KHAI_S3_TEST_BUCKET` are set by the developer's own secret handling (never committed,
printed or copied into docs, logs or test output). Safety rules for any test run
against a shared server, which the suite follows:

- Create objects only under a unique prefix you generate (for example
  `khai-it/<uuid4 hex>/`) inside `KHAI_S3_TEST_BUCKET`, and temporary buckets only
  with unique names you generate (`khai-it-<uuid4 hex[:12]>`).
- Delete only what the test created, in `finally`/fixture cleanup, and verify
  nothing was left behind, including pending multipart uploads.
- Never remove or empty `KHAI_S3_TEST_BUCKET` or any bucket or object you did not
  create (no `rb --force`), and never list or touch other buckets' data.

### What has and has not been verified

The live suite passed against a SeaweedFS endpoint over plain `http://` with
path-style addressing, region `us-east-1`, boto3 1.43 and Python 3.12. It covers:
- the full lifecycle, including `create_storage()` creating a missing temporary
  bucket and reusing it later, and leaving an existing bucket's contents alone;
- wrong credentials and an unreachable endpoint returning `None` promptly with the
  right logged code and no credential, endpoint or port in the log;
- byte-exact round trips (empty, small and multipart), awkward keys, replacement of
  objects and of local files, and size limits;
- listing and pagination, directory markers, misused and edited cursors;
- private in-flight staging of a multipart download;
- cancellation and `close()` during transfers, leaving no local leftovers and no
  dangling multipart upload.

Not verified: a real HTTPS or `ca_bundle` connection, `addressing_style` other than
`path` against an endpoint, the non-default-region `LocationConstraint` branch of
`create_storage()` against an endpoint, a bucket owned by another account, AWS S3 itself, and
Python 3.10 (only a 3.12 environment was available). Unit tests with a fake client
establish provider logic and error mapping, not endpoint behavior.
