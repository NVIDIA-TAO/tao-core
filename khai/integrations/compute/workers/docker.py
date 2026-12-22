# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional Docker Engine adapter for a persistent, explicitly configured container.

Docker is imported only when constructing an actual adapter. Engine calls are
blocking; the execution worker must schedule them off its event loop. The
adapter pulls only explicitly requested images; it never invents a
keepalive command, retries mutations,
or treats a lost response as proof of failure/cancellation.
"""

import logging
import os
import pwd
import re
from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from khai.core.contracts.images import is_image, untagged
from khai.core.contracts.jobs import HOST_GATEWAY_ALIAS, ContainerSpec, ResourceRequirements
from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError
from khai.integrations.compute.workers.runtime import ContainerObservation, ExecObservation
from khai.integrations.preflight.probes import require_free_gpus, require_gpu_prerequisites, run_gpu_probe

_CONTAINER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_CHUNK_BYTES = 65536
DOCKER_HUB = "docker.io"  # the registry of an image reference that names no registry host
NGC_REGISTRY = "nvcr.io"  # its logins use the user $oauthtoken and an NGC API key as the password
# How Docker words a registry's refusal of its login, and a registry's answer for an image it lacks
# (read only to tell the two apart: Docker's own text is never passed on).
_LOGIN_REFUSED = ("unauthorized", "denied", "authentication required", "no basic auth credentials")
_NOT_IN_REGISTRY = ("manifest unknown", "name unknown", "not found", "does not exist")
_UNREACHABLE = ("dial tcp", "timeout", "no such host", "connection refused", "connection reset", "eof")
_DISK_FULL = "no space left"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# Docker writes the images of its own registry without these beginnings.
_DOCKER_HUB_NAMES = ("index.docker.io/", "docker.io/", "library/")
_LOGGER = logging.getLogger(__name__)


def _invalid_response() -> ProviderError:
    return ProviderError("docker_invalid_response", "Docker returned an invalid observation")


def _identifier(value: Any) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise _invalid_response()
    return value


def _argument_id(value: str) -> None:
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise ValidationError("invalid_docker_identity", "Expected a container or execution identity")


class _OutputStream(Iterator[bytes]):
    """Own the attached SDK stream even before the first output read."""

    def __init__(self, output: Iterator[bytes], errors: tuple[type[Exception], ...]) -> None:
        self._output = output
        self._errors = errors
        self._pending = memoryview(b"")
        self._closed = False

    def __iter__(self) -> "_OutputStream":
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            while not self._pending:
                chunk = next(self._output)
                if not isinstance(chunk, bytes):
                    raise _invalid_response()
                self._pending = memoryview(chunk)
        except StopIteration:
            self.close()
            raise
        except self._errors:
            self._close_after_failure()
            raise ProviderError(
                "docker_stream_lost", "Execution output was interrupted; inspect the saved exec identity"
            ) from None
        except ProviderError:
            self._close_after_failure()
            raise
        result = bytes(self._pending[:_CHUNK_BYTES])
        self._pending = self._pending[_CHUNK_BYTES:]
        return result

    def _close_after_failure(self) -> None:
        try:
            self.close()
        except ProviderError:
            # Preserve the already sanitized primary stream failure.
            pass

    def close(self) -> None:
        """Release the connection without cancelling the operation."""
        if self._closed:
            return
        self._closed = True
        self._pending = memoryview(b"")
        close = getattr(self._output, "close", None)
        if close is not None:
            try:
                close()
            except self._errors:
                raise ProviderError(
                    "docker_stream_lost", "Cannot close the execution output stream"
                ) from None


class DockerRuntime:
    """A target-local Linux Docker Engine connection with sanitized failures.

    ``endpoint`` must be an explicit Unix socket URL. Remote execution reaches
    this adapter through WorkerService's host connection, not an exposed Docker
    TCP endpoint. ``client`` and exception classes permit deterministic engine
    tests without importing the optional Docker SDK.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_seconds: int = 30,
        client: Any | None = None,
        api_errors: tuple[type[Exception], ...] = (),
        transport_errors: tuple[type[Exception], ...] = (OSError,),
        sdk_errors: tuple[type[Exception], ...] = (),
        gpu_probe: Callable[[tuple[str, ...]], str] = run_gpu_probe,
    ) -> None:
        if type(endpoint) is not str:
            raise ValidationError("invalid_docker_endpoint", "Use an explicit local Docker Unix socket")
        try:
            parsed = urlsplit(endpoint)
        except ValueError:
            raise ValidationError(
                "invalid_docker_endpoint", "Use an explicit local Docker Unix socket"
            ) from None
        if (
            parsed.scheme != "unix"
            or parsed.netloc
            or not parsed.path.startswith("/")
            or parsed.path == "/"
            or parsed.query
            or parsed.fragment
            or "\x00" in endpoint
        ):
            raise ValidationError("invalid_docker_endpoint", "Use an explicit local Docker Unix socket")
        if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300:
            raise ValidationError(
                "invalid_docker_timeout", "Docker timeout must be between 1 and 300 seconds"
            )
        self._client = client
        self._api_errors = api_errors
        self._transport_errors = transport_errors
        self._sdk_errors = sdk_errors
        self._gpu_probe = gpu_probe
        if client is None:
            self._connect(endpoint, timeout_seconds)
        try:
            self.check_prerequisites()
        except (ProviderError, CapabilityError):
            try:
                self.close()
            except ProviderError:
                pass
            raise

    def check_prerequisites(self, gpu_devices: tuple[str, ...] = ()) -> None:
        """Read Docker/GPU readiness without installation or container mutations."""
        resources = ResourceRequirements(gpu_devices=gpu_devices)
        info = self.info()
        if info.get("OSType") != "linux":
            raise CapabilityError(
                "unsupported_docker_os", "The worker requires a Linux container engine"
            )
        require_gpu_prerequisites(resources.gpu_devices, info, probe=self._gpu_probe)

    def info(self) -> Mapping[str, Any]:
        """What the engine says of itself, such as its version and the devices that it found."""
        info = self._call("info")
        if not isinstance(info, Mapping):
            raise _invalid_response()
        return info

    def check_gpus_free(self, gpu_devices: tuple[str, ...]) -> None:
        """Read the memory in use on ``gpu_devices`` (``require_free_gpus``)."""
        require_free_gpus(
            ResourceRequirements(gpu_devices=gpu_devices).gpu_devices, probe=self._gpu_probe
        )

    def check_ready(self, profile: ContainerSpec) -> None:
        """Check Project prerequisites before persisting container creation intent."""
        if not isinstance(profile, ContainerSpec):
            raise ValidationError("invalid_container_spec", "Expected a validated container profile")
        self.check_prerequisites(profile.resources.gpu_devices)
        self._require_image(profile)

    def check_pull_access(self, profile: ContainerSpec) -> None:
        """Confirm this engine has the profile's pinned image, or could pull it now, without pulling
        it. An image it already holds (its pinned digest) needs no pull, so no registry login: the
        registry is not asked. Otherwise the image's registry must serve its manifest to the registry
        login this account has; the account's Docker login file is read again first, so a login made
        since the worker started counts (and later pulls use it).

        ``registry_login_required`` when the registry refuses that login (none, expired, or one
        without access to the image): only the operator logs in, on the worker, as this account;
        the worker never does. ``image_not_in_registry`` when the registry has no such image;
        ``registry_unreachable`` when Docker cannot ask the registry; ``docker_login_unreadable``
        when the login file cannot be read; a held image that does not match its pin keeps its own
        error (``image_digest_mismatch``, ``unsupported_image_os``).
        """
        if not isinstance(profile, ContainerSpec):
            raise ValidationError("invalid_container_spec", "Expected a validated container profile")
        try:
            self._require_image(profile)
            return
        except CapabilityError as error:
            if error.code != "container_image_missing":
                raise
        registry = image_registry(profile.image)
        self._read_logins(registry)
        try:
            self._client.inspect_distribution(profile.image)
        except self._api_errors as error:
            raise _pull_access_error(error, profile.image, registry) from None
        except (*self._transport_errors, *self._sdk_errors):
            raise ProviderError(
                "docker_transport_error",
                f"Docker did not answer whether it can pull the image from {registry}",
                {"registry": registry},
                retryable=True,
            ) from None

    def _read_logins(self, registry: str) -> None:
        """Read the account's Docker login file again: a login made since the worker started counts."""
        try:
            self._client.reload_config()
        except (*self._sdk_errors, OSError, ValueError):
            raise ProviderError(
                "docker_login_unreadable",
                f"The Docker login file of account {_account()} cannot be read; fix it, or log in"
                f" again on the worker (docker login {registry})",
                {"registry": registry},
            ) from None

    def fetch_image(self, image: str) -> str:
        """Get ``image`` into this engine, named by its tag or its digest, and return its name by digest,
        from which containers start.

        An image named by its digest is pulled only when the engine does not hold it. The registry is asked
        about a tag each time, because it can stand for another image since the last time. Only when the
        registry cannot be reached, the image that this tag stood for last is used.

        The errors are those of ``check_pull_access``. ``image_only_on_worker``: the image was built on this
        machine, so no registry has it, and it has no digest. ``worker_disk_full`` and ``image_pull_failed``:
        what the names say."""
        if not is_image(image):
            raise ValidationError("invalid_container_image", "This is no name of a container image")
        name = untagged(image)
        if "@" in image:
            if self._held(image) is None:
                self._pull(name)
            self._require_held(name)
            return name
        tagged = image if name != image else f"{image}:latest"  # without a tag, Docker could pull them all
        try:
            pinned = f"{name}@{self._pull(tagged)}"
        except KhaiError as error:
            pinned = self._last_known(tagged, error)
        self._require_held(pinned)
        return pinned

    def _pull(self, image: str) -> str | None:
        """Pull ``image``; the digest that the registry gives for it."""
        registry = image_registry(image)
        self._read_logins(registry)
        digest = None
        output = None
        try:
            output = self._client.pull(image, stream=True, decode=True)
            for item in output:
                if not isinstance(item, Mapping):
                    raise _invalid_response()
                if item.get("error") or item.get("errorDetail"):
                    detail = item.get("errorDetail")
                    text = detail.get("message") if isinstance(detail, Mapping) else item.get("error")
                    raise _streamed_error(str(text), image, registry)
                status = item.get("status")
                if type(status) is str and status.startswith("Digest: "):
                    digest = status.removeprefix("Digest: ").strip()
        except self._api_errors as error:
            raise _pull_access_error(error, image, registry) from None
        except (*self._transport_errors, *self._sdk_errors):
            raise ProviderError(
                "image_pull_interrupted",
                f"Docker on this worker did not finish the pull of {image}",
                {"registry": registry},
                retryable=True,
            ) from None
        finally:
            close = getattr(output, "close", None)
            if close is not None:
                close()
        if digest is not None and _DIGEST.fullmatch(digest) is None:
            raise _invalid_response()
        return digest or _own_digest(self._held(image), image)

    def _last_known(self, image: str, error: KhaiError) -> str:
        """The image that the tag stood for last, when the registry cannot be reached; else ``error``, or a
        clearer one for an image that was built here."""
        held = self._held(image)
        digest = None if held is None else _own_digest(held, image)
        if error.code in ("registry_unreachable", "image_pull_interrupted") and digest is not None:
            pinned = f"{untagged(image)}@{digest}"
            _LOGGER.warning(
                "Cannot ask %s which image %s is now (%s). Using the one that this worker has: %s",
                image_registry(image),
                image,
                error.code,
                pinned,
            )
            return pinned
        if held is not None and digest is None:
            raise CapabilityError(
                "image_only_on_worker",
                f"The image {image} was built on this worker's machine, and {image_registry(image)} does not"
                " give it. Push it to a registry, so that it has a digest and every worker can pull it",
                {"registry": image_registry(image)},
            ) from None
        raise error

    def _held(self, image: str) -> Mapping[str, Any] | None:
        """What this engine knows of ``image``; None when it does not hold it."""
        try:
            found = self._call("inspect_image", image)
        except ProviderError as error:
            if error.code == "docker_api_rejected" and error.info.details.get("status_code") == 404:
                return None
            raise
        if not isinstance(found, Mapping):
            raise _invalid_response()
        return found

    def pull_image(self, profile: ContainerSpec) -> None:
        """Pull the exact approved digest through the SDK, then verify local content."""
        if not isinstance(profile, ContainerSpec):
            raise ValidationError("invalid_container_spec", "Expected a validated container profile")
        self.check_prerequisites(profile.resources.gpu_devices)
        try:
            self._require_image(profile)
            return
        except CapabilityError as error:
            if error.code != "container_image_missing":
                raise
        output = self._call("pull", profile.image, stream=True, decode=True, mutating=True)
        try:
            for item in output:
                if not isinstance(item, Mapping):
                    raise _invalid_response()
                if item.get("error") or item.get("errorDetail"):
                    raise ProviderError("image_pull_failed", "Docker could not pull the pinned image")
        except (*self._api_errors, *self._transport_errors, *self._sdk_errors):
            raise ProviderError(
                "image_pull_interrupted", "Image pull was interrupted; inspect and retry explicitly"
            ) from None
        finally:
            close = getattr(output, "close", None)
            if close is not None:
                close()
        self._require_image(profile)

    def _require_image(self, profile: ContainerSpec) -> None:
        self._require_held(profile.image, isolated_script=bool(profile.docker_options.get("isolated_script")))

    def _require_held(self, reference: str, *, isolated_script: bool = False) -> None:
        """Confirm that this engine holds the image ``reference``, a name with a digest, and that it is one
        for Linux."""
        try:
            image = self._call("inspect_image", reference)
        except ProviderError as error:
            if error.code == "docker_api_rejected" and error.info.details.get("status_code") == 404:
                if isolated_script:
                    # The normal missing-image code authorizes a registry check and automatic pull.
                    raise CapabilityError(
                        "script_image_missing", "The approved script image must be cached on the worker"
                    ) from None
                raise CapabilityError(
                    "container_image_missing",
                    "The pinned container image must be pulled before creation",
                ) from None
            raise
        if not isinstance(image, Mapping) or not isinstance(image.get("RepoDigests"), list):
            raise _invalid_response()
        # Docker may omit a supplied tag from RepoDigests while retaining the
        # same immutable manifest digest (repository:tag@sha256:... is valid).
        digest = reference.rsplit("@", 1)[1]
        if not any(
            type(known) is str and known.rsplit("@", 1)[-1] == digest for known in image["RepoDigests"]
        ):
            raise CapabilityError(
                "image_digest_mismatch", "Loaded image does not match the pinned reference"
            )
        if image.get("Os") != "linux":
            raise CapabilityError("unsupported_image_os", "The operation image must use Linux")
        if isolated_script:
            configuration = image.get("Config", {})
            if not isinstance(configuration, Mapping):
                raise _invalid_response()
            if configuration.get("Volumes"):
                raise CapabilityError("script_image_volumes", "Script images cannot declare volumes")
        _identifier(image.get("Id"))

    def _connect(self, endpoint: str, timeout_seconds: int) -> None:
        try:
            import docker
            from requests.exceptions import RequestException
        except ImportError:
            raise CapabilityError(
                "docker_dependency_missing", "Install the Docker provider extra on the execution target"
            ) from None
        self._api_errors = (docker.errors.APIError,)
        self._transport_errors = (RequestException, OSError)
        self._sdk_errors = (docker.errors.DockerException,)
        try:
            self._client = docker.APIClient(base_url=endpoint, version="auto", timeout=timeout_seconds)
        except (*self._sdk_errors, *self._transport_errors):
            raise ProviderError(
                "docker_unavailable", "Cannot connect to the configured Docker engine"
            ) from None

    def _failure(self, error: Exception, *, mutating: bool) -> ProviderError:
        status = getattr(error, "status_code", None)
        if isinstance(error, self._api_errors) and type(status) is int and 400 <= status < 500:
            return ProviderError(
                "docker_api_rejected", "Docker rejected the operation", {"status_code": status}
            )
        if mutating:
            return ProviderError(
                "docker_outcome_unknown", "Docker operation outcome is uncertain; reconcile before retry"
            )
        return ProviderError(
            "docker_transport_error", "Docker observation is unavailable", retryable=True
        )

    def _call(self, method: str, *args: Any, mutating: bool = False, **kwargs: Any) -> Any:
        try:
            return getattr(self._client, method)(*args, **kwargs)
        except (*self._api_errors, *self._transport_errors) as error:
            raise self._failure(error, mutating=mutating) from None
        except self._sdk_errors:
            raise ProviderError(
                "docker_configuration_error", "Docker cannot represent the requested configuration"
            ) from None

    def inspect_container(self, name_or_id: str) -> ContainerObservation | None:
        """Return absent only for an actual Docker 404, never for transport failure."""
        _argument_id(name_or_id)
        try:
            data = self._client.inspect_container(name_or_id)
        except self._api_errors as error:
            if getattr(error, "status_code", None) == 404:
                return None
            raise self._failure(error, mutating=False) from None
        except self._transport_errors as error:
            raise self._failure(error, mutating=False) from None
        except self._sdk_errors:
            raise ProviderError(
                "docker_configuration_error", "Docker inspection is unavailable"
            ) from None
        if not isinstance(data, Mapping):
            raise _invalid_response()
        state, config = data.get("State"), data.get("Config")
        if not isinstance(state, Mapping) or not isinstance(config, Mapping):
            raise _invalid_response()
        labels = config.get("Labels")
        if labels is None:
            labels = {}
        if (
            type(state.get("Running")) is not bool
            or not isinstance(labels, Mapping)
            or any(type(k) is not str or type(v) is not str for k, v in labels.items())
        ):
            raise _invalid_response()
        return ContainerObservation(
            container_id=_identifier(data.get("Id")),
            image_id=_identifier(data.get("Image")),
            image_reference=_identifier(config.get("Image")),
            running=state["Running"],
            labels=MappingProxyType(dict(labels)),
            exit_code=state.get("ExitCode") if type(state.get("ExitCode")) is int else None,
            oom_killed=state.get("OOMKilled") if type(state.get("OOMKilled")) is bool else None,
            error=state.get("Error")[:4096] if type(state.get("Error")) is str else None,
        )

    def container_logs(self, container_id: str, *, tail: int = 100, max_bytes: int = 65536) -> bytes:
        """Read bounded protected diagnostic output before deleting a stopped container."""
        _argument_id(container_id)
        if (
            type(tail) is not int
            or not 1 <= tail <= 1000
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 65536
        ):
            raise ValidationError("invalid_log_limit", "Container diagnostics require bounded limits")
        output = self._call(
            "logs", container_id, stdout=True, stderr=True, stream=True, follow=False, tail=tail
        )
        data = bytearray()
        try:
            chunks = (output,) if isinstance(output, bytes) else output
            for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise _invalid_response()
                data.extend(chunk[-max_bytes:])
                del data[:-max_bytes]
        except (*self._api_errors, *self._transport_errors, *self._sdk_errors):
            raise ProviderError(
                "container_logs_unavailable", "Container diagnostic output is unavailable"
            ) from None
        finally:
            close = getattr(output, "close", None)
            if close is not None:
                close()
        return bytes(data)

    def create_container(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        """Create an immutable-profile container using its explicit startup argv.

        The caller owns the persistent name/profile identity and verifies labels
        before adoption. Image availability and Linux compatibility are checked
        before mutation. Resource settings apply to the persistent container.
        """
        if not isinstance(profile, ContainerSpec):
            raise ValidationError("invalid_container_spec", "Expected a validated container profile")
        if type(name) is not str or _CONTAINER_NAME.fullmatch(name) is None:
            raise ValidationError("invalid_container_name", "Invalid persistent container name")
        if not isinstance(labels, Mapping) or any(
            type(k) is not str or type(v) is not str or "\x00" in k or "\x00" in v
            for k, v in labels.items()
        ):
            raise ValidationError("invalid_container_labels", "Container labels must be text mappings")
        extra_host, extra_container = docker_options(profile)
        self._require_image(profile)
        host_options: dict[str, Any] = {
            **extra_host,
            # The worker's machine, for a server there (``ContainerSpec``); a container without a
            # network has no hosts to resolve.
            **({} if extra_host.get("network_mode") == "none" else {"extra_hosts": dict(_HOST_GATEWAY)}),
            "auto_remove": False,
            "restart_policy": {"Name": "no"},
            "mounts": [
                {
                    "Type": "bind",
                    "Source": mount.source,
                    "Target": mount.target,
                    "ReadOnly": mount.read_only,
                }
                for mount in profile.mounts
            ],
        }
        resources = profile.resources
        if resources.cpu_millis is not None:
            host_options["nano_cpus"] = resources.cpu_millis * 1_000_000
        if resources.memory_bytes is not None:
            host_options["mem_limit"] = resources.memory_bytes
        if resources.gpu_devices:
            request: dict[str, Any] = {"Driver": "nvidia", "Capabilities": [["gpu"]]}
            if resources.gpu_devices == ("all",):
                request["Count"] = -1
            else:
                request["DeviceIDs"] = list(resources.gpu_devices)
            host_options["device_requests"] = [request]
        host_config = self._call("create_host_config", **host_options)
        result = self._call(
            "create_container",
            mutating=True,
            image=profile.image,
            entrypoint=[profile.argv[0]],
            command=list(profile.argv[1:]),
            name=name,
            labels=dict(labels),
            environment=dict(profile.environment),
            working_dir=profile.workdir,
            host_config=host_config,
            detach=True,
            stdin_open=False,
            tty=False,
            **extra_container,
        )
        if not isinstance(result, Mapping):
            raise _invalid_response()
        if result.get("Warnings"):
            raise ProviderError(
                "docker_configuration_warning",
                "Docker reported a configuration warning; inspect the created container before use",
            )
        return _identifier(result.get("Id"))

    def start_container(self, container_id: str) -> None:
        """Request startup; the caller must inspect whether the process remains alive."""
        _argument_id(container_id)
        self._call("start", container_id, mutating=True)

    def stop_container(self, container_id: str, timeout_seconds: int = 10) -> None:
        """Request Project-container stop, never an individual Job cancellation.

        The caller must authorize Project lifecycle termination and observe the
        stopped state before claiming terminal cancellation.
        """
        _argument_id(container_id)
        if type(timeout_seconds) is not int or not 0 <= timeout_seconds <= 300:
            raise ValidationError(
                "invalid_stop_timeout", "Stop timeout must be between 0 and 300 seconds"
            )
        self._cleanup_call("stop", container_id, timeout=timeout_seconds)

    def remove_container(self, container_id: str) -> None:
        """Remove only an already stopped, ownership-verified container; never prune images."""
        _argument_id(container_id)
        self._cleanup_call("remove_container", container_id, force=False, v=False)

    def _cleanup_call(self, method: str, container_id: str, **kwargs: Any) -> None:
        """Reconcile narrow cleanup races without retrying a mutation or inventing absence."""
        try:
            self._call(method, container_id, mutating=True, **kwargs)
        except ProviderError as error:
            if error.code != "docker_api_rejected":
                raise
            status = error.info.details.get("status_code")
            if status == 404:
                # A stop/remove 404 alone does not prove the target disappeared:
                # re-inspect the same ID before treating cleanup as complete.
                if self.inspect_container(container_id) is None:
                    return
            elif status != 409 or method != "remove_container":
                raise
            # A removal may still be progressing after an earlier request lost
            # its acknowledgement. Let the worker reconcile on its next tick.
            raise ProviderError(
                "docker_cleanup_pending",
                "Container cleanup requires another engine observation",
                {"status_code": status},
                retryable=True,
            ) from None

    def create_exec(
        self, container_id: str, spec: ContainerSpec, secrets: Mapping[str, str] | None = None
    ) -> str:
        """Prepare the literal operation command without starting it.

        The worker must validate image/mount/resource compatibility before this
        call and persist the returned exec identity before calling start_exec.
        ``secrets`` holds the value of each of ``spec.credentials``, which the
        worker resolved for this operation: they join its environment only, are
        never persisted and are left out of every error.
        """
        _argument_id(container_id)
        if not isinstance(spec, ContainerSpec):
            raise ValidationError(
                "invalid_container_spec", "Expected a validated operation specification"
            )
        secrets = dict(secrets or {})
        if set(secrets) != set(spec.credentials) or any(
            type(value) is not str or not value or "\x00" in value for value in secrets.values()
        ):
            raise ValidationError(
                "invalid_job_credentials",
                "The operation needs one nonempty value for each of its credentials",
            )
        result = self._call(
            "exec_create",
            container_id,
            cmd=list(spec.argv),
            environment={**spec.environment, **secrets},
            workdir=spec.workdir,
            stdout=True,
            stderr=True,
            stdin=False,
            tty=False,
            privileged=False,
            mutating=True,
        )
        if not isinstance(result, Mapping):
            raise _invalid_response()
        return _identifier(result.get("Id"))

    def start_exec(self, exec_id: str) -> Iterator[bytes]:
        """Start once, returning an attached output stream after engine acceptance.

        Persist the acceptance before draining output. Closing/disconnecting this
        stream is not job cancellation, and output cannot be reattached after a
        service restart. Reconcile the persisted exec identity; never restart it
        merely because output or the start acknowledgement was lost.
        """
        _argument_id(exec_id)
        output = self._call(
            "exec_start", exec_id, detach=False, tty=False, stream=True, demux=False, mutating=True
        )
        if not isinstance(output, Iterator):
            raise _invalid_response()
        return _OutputStream(output, self._api_errors + self._transport_errors + self._sdk_errors)

    def inspect_exec(self, exec_id: str) -> ExecObservation:
        """Inspect state; exited zero alone does not prove a never-started exec ran."""
        _argument_id(exec_id)
        data = self._call("exec_inspect", exec_id)
        if not isinstance(data, Mapping):
            raise _invalid_response()
        running, exit_code, pid = data.get("Running"), data.get("ExitCode"), data.get("Pid")
        if (
            type(running) is not bool
            or (exit_code is not None and type(exit_code) is not int)
            or type(pid) is not int
            or pid < 0
        ):
            raise _invalid_response()
        return ExecObservation(
            running=running,
            exit_code=exit_code,
            pid=pid,
            container_id=_identifier(data.get("ContainerID")),
        )

    def close(self) -> None:
        """Release the SDK client; this never stops containers or operations."""
        self._call("close")


def image_registry(image: str) -> str:
    """The registry host of an image reference, as Docker resolves it: the reference's first path
    component when that names a host (it has a dot or a port, or is ``localhost``), else Docker Hub."""
    first, separator, _ = image.partition("/")
    if separator and ("." in first or ":" in first or first == "localhost"):
        return first
    return DOCKER_HUB


def _account() -> str:
    """This process's account: the one whose Docker login file the engine client reads."""
    try:
        return pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        return f"uid {os.geteuid()}"


def _pull_access_error(error: Exception, image: str, registry: str) -> KhaiError:
    """Why the registry would not serve ``image`` (``check_pull_access``), from the engine's API error:
    its status code and, for a registry error Docker reports as its own failure, its wording."""
    status = getattr(error, "status_code", None)
    wording = str(getattr(error, "explanation", None) or "").lower()
    details = {"registry": registry, "status_code": status}
    if status in (401, 403) or any(phrase in wording for phrase in _LOGIN_REFUSED):
        how = " (user $oauthtoken, your NGC API key as the password)" if registry == NGC_REGISTRY else ""
        return CapabilityError(
            "registry_login_required",
            f"Docker on this worker cannot pull the image: {registry} refuses the registry login of"
            f" account {_account()} (it has none, it expired, or it has no access to the image)."
            f" Log in on the worker yourself, as {_account()}: docker login {registry}{how}."
            " KHAI never logs in for you.",
            details,
        )
    if status == 404 or any(phrase in wording for phrase in _NOT_IN_REGISTRY):
        return CapabilityError(
            "image_not_in_registry",
            f"{registry} has no image {image}. Check its name in the skill that lists the images, and that"
            " this account may see it",
            details,
        )
    return ProviderError(
        "registry_unreachable",
        f"Docker on this worker cannot reach {registry} to check the image (status {status})",
        details,
        retryable=True,
    )


def _streamed_error(text: str, image: str, registry: str) -> KhaiError:
    """Why a pull that had begun failed, from Docker's wording, which is not passed on."""
    wording = text.lower()
    if _DISK_FULL in wording:
        return CapabilityError(
            "worker_disk_full", f"The disk of this worker is too full for the image {image}. Free some space"
        )
    if any(phrase in wording for phrase in (*_LOGIN_REFUSED, *_NOT_IN_REGISTRY, *_UNREACHABLE)):
        return _pull_access_error(SimpleNamespace(explanation=text), image, registry)
    return ProviderError(
        "image_pull_failed",
        f"Docker on this worker could not pull the image {image}. The log of Docker says why"
        " (journalctl -u docker)",
        {"registry": registry},
    )


def _own_digest(image: Mapping[str, Any] | None, name: str) -> str | None:
    """The digest under which an image came from the registry of ``name``; None when it came from none."""
    known = image.get("RepoDigests") if image is not None else None
    wanted = _familiar(untagged(name))
    for reference in known if isinstance(known, list) else ():
        repository, _, digest = str(reference).partition("@")
        if _familiar(repository) == wanted and _DIGEST.fullmatch(digest):
            return digest
    return None


def _familiar(repository: str) -> str:
    """A repository as Docker writes it: ``docker.io/library/ubuntu`` is ``ubuntu``."""
    for beginning in _DOCKER_HUB_NAMES:
        repository = repository.removeprefix(beginning)
    return repository


_HOST_GATEWAY = MappingProxyType({HOST_GATEWAY_ALIAS: "host-gateway"})  # Docker 20.10 or later
# The Linux capabilities a container may keep when it drops the others (``cap_drop: [ALL]``): a program
# that runs as root needs them to write files of another user, change user and stop its own processes. All
# are among Docker's defaults, so ``cap_add`` never gives a container more than it has without options.
_KEPT_CAPABILITIES = frozenset(
    {"CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETGID", "SETUID"}
)
_NO_NEW_PRIVILEGES = "no-new-privileges:true"
_MAX_PIDS = 4_194_304  # the largest pid limit of a 64-bit Linux


def docker_options(profile: ContainerSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate supported additional SDK options, preserving framework-owned settings."""
    host, container = {}, {}
    allowed = {
        "isolated_script",
        "shm_size",
        "ipc_mode",
        "ulimits",
        "network_mode",
        "init",
        "read_only",
        "user",
        "hostname",
        "cap_drop",
        "cap_add",
        "security_opt",
        "pids_limit",
    }
    if set(profile.docker_options) - allowed:
        raise ValidationError(
            "unsupported_docker_option", "Unsupported or framework-owned Docker setting"
        )
    for key, value in profile.docker_options.items():
        valid = False
        if key == "isolated_script":
            # One restrictive profile. No additional user-controlled Docker options or mount targets.
            options = profile.docker_options
            if (
                value is not True or options.get("network_mode") != "none"
                or options.get("read_only") is not True or options.get("ipc_mode") != "private"
                or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", str(options.get("user")))
                or profile.credentials or profile.data_dir_mount is not None
                or any(not mount.read_only and mount.target != "/sandbox" for mount in profile.mounts)
            ):
                raise ValidationError("invalid_docker_option", "Unsafe isolated script profile")
            host.update(
                cap_drop=["ALL"], security_opt=["no-new-privileges:true"], pids_limit=256,
                tmpfs={"/tmp": "rw,nosuid,nodev,size=512m,mode=1777"},
            )
            container["healthcheck"] = {"Test": ["NONE"]}
            continue
        if key == "shm_size":
            valid = type(value) is int and 0 < value <= 2**63 - 1
            if type(value) is str:
                size = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)([bB]|[kKmMgG][bB]?)?", value)
                if size is not None:
                    suffix = (size.group(2) or "b")[0].lower()
                    amount = (
                        float(size.group(1)) * {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[suffix]
                    )
                    valid = 0 < amount <= 2**63 - 1
                    if valid:
                        value = int(amount)
                        valid = value > 0
        elif key in {"init", "read_only"}:
            valid = type(value) is bool
        elif key == "ipc_mode":
            valid = type(value) is str and value in ("private", "shareable", "none")
        elif key == "network_mode":
            valid = (
                type(value) is str
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is not None
                and value != "host"
            )
        elif key in {"user", "hostname"}:
            valid = type(value) is str and bool(value.strip()) and "\x00" not in value
        elif key == "cap_drop":
            valid = isinstance(value, (tuple, list)) and list(value) == ["ALL"]
        elif key == "cap_add":
            valid = (
                isinstance(value, (tuple, list))
                and list(profile.docker_options.get("cap_drop", ())) == ["ALL"]
                and set(value) <= _KEPT_CAPABILITIES
                and len(set(value)) == len(value)
            )
        elif key == "security_opt":
            valid = isinstance(value, (tuple, list)) and list(value) == [_NO_NEW_PRIVILEGES]
        elif key == "pids_limit":
            valid = type(value) is int and 0 < value <= _MAX_PIDS
        elif key == "ulimits":
            valid = isinstance(value, (tuple, list))
            if valid:
                normalized = []
                names = set()
                for item in value:
                    if not isinstance(item, Mapping) or set(item) != {"name", "soft", "hard"}:
                        valid = False
                        break
                    if (
                        type(item["name"]) is not str
                        or re.fullmatch(r"[a-z][a-z0-9_]*", item["name"]) is None
                        or item["name"] in names
                        or any(type(item[k]) is not int or item[k] < -1 for k in ("soft", "hard"))
                        or (item["hard"] != -1 and (item["soft"] == -1 or item["soft"] > item["hard"]))
                    ):
                        valid = False
                        break
                    names.add(item["name"])
                    normalized.append({"Name": item["name"], "Soft": item["soft"], "Hard": item["hard"]})
                value = normalized
        if not valid:
            raise ValidationError("invalid_docker_option", "Docker setting has an invalid value")
        if key in {"cap_drop", "cap_add", "security_opt"}:
            value = list(value)
        (container if key in {"user", "hostname"} else host)[key] = value
    return host, container
