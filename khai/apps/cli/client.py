# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GatewayClient: synchronous REST client for the KHAI gateway; httpx is imported lazily."""

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from khai.core.contracts.script_provenance import patch_sha256, valid_project_metadata, valid_record_id

if TYPE_CHECKING:
    import httpx

DEFAULT_TIMEOUT_SECONDS = 10.0
SUPPORTED_API_VERSION = 1
STREAM_READ_TIMEOUT_SECONDS = 600.0


class GatewayError(Exception):
    """A gateway or transport failure with a stable code and a message safe to print."""

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class GatewayClient:
    """Call the gateway REST API with a bounded timeout."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: "httpx.BaseTransport | None" = None,
    ) -> None:
        import httpx

        self._http = httpx.Client(
            base_url=base_url,
            trust_env=False,  # Keep local gateway traffic, including one-use grants, off HTTP proxies.
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        """Release the underlying connection pool."""
        self._http.close()

    def telemetry_status(self) -> dict[str, Any]:
        """Read collector health and retained coverage on the gateway."""
        return self._request("GET", "/v1/telemetry/status")

    def telemetry_events(self, *, filters: dict[str, str] | None = None, **options: Any) -> dict[str, Any]:
        """Page through one stable, scoped occurrence-time selection."""
        params = {key: value for key, value in options.items() if value is not None}
        params["filters"] = json.dumps(filters or {})
        return self._request("GET", "/v1/telemetry/events", params=params)

    def telemetry_delete(self, selection: dict[str, Any]) -> dict[str, Any]:
        """Delete only a confirmed snapshot from the telemetry database."""
        return self._request("POST", "/v1/telemetry/delete", json=selection)

    def configuration(self):
        return self._request("GET", "/v1/config")

    def update_configuration(self, group, fields):
        return self._request("PUT", "/v1/config/" + _segment(group), json=fields, timeout=None)

    def get_user(self) -> dict[str, Any]:
        return self._request("GET", "/v1/user")

    def environments(self) -> dict[str, Any]:
        """List configured GPU image and advertised local devices."""
        return self._request("GET", "/v1/execution/environments")

    def probe_targets(
        self, inventory_sha256: str, target: str | None, environment: str | None,
    ) -> dict[str, Any]:
        """Probe only the operator's configured inventory through the live listener."""
        body = {"inventory_sha256": inventory_sha256, "target": target, "environment": environment}
        reply = self._request(
            "POST", "/v1/execution/targets/probe", json=body, timeout=STREAM_READ_TIMEOUT_SECONDS,
        )
        if not isinstance(reply.get("targets"), dict):
            raise GatewayError("invalid_response", "The gateway did not return a target inventory")
        return reply["targets"]

    def artifacts(self, session_id: str) -> dict[str, Any]:
        """Read the verified local paths of this session's exports."""
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}/artifacts", timeout=120)

    def provenance(self, session_id: str, limit: int = 50, before: str | None = None) -> dict[str, Any]:
        """Read one page of this session's script execution records, newest first."""
        params: dict[str, Any] = {"limit": limit}
        if before is not None:
            params["before"] = before
        page = self._request("GET", f"/v1/sessions/{_segment(session_id)}/provenance", params=params)
        if page.get("session_id") != session_id:
            raise GatewayError("invalid_response", "The gateway did not confirm the requested session")
        records, cursor = page.get("records"), page.get("next_before")
        if (not isinstance(records, list) or len(records) > limit or "next_before" not in page
                or (cursor is not None and (not isinstance(cursor, str) or not cursor or not records))):
            raise GatewayError("invalid_response", "Invalid script history page")
        return page

    def _verified_export(self, session_id: str, record_id: str) -> dict[str, Any]:
        """Check the requested identities and the exact patch bytes before use."""
        if not valid_record_id(record_id):
            raise GatewayError("invalid_record_id", "Expected a full patch export record ID")
        data = self._request("GET", f"/v1/sessions/{_segment(session_id)}/provenance/{record_id}/diff")
        patch = data.get("patch")
        digest = patch_sha256(patch)
        if (data.get("session_id") != session_id or data.get("record_id") != record_id
                or digest is None or data.get("patch_sha256") != digest):
            raise GatewayError("invalid_response", "Could not verify the requested patch")
        return data

    def workspace_diff(self, session_id: str, record_id: str) -> str:
        """Read a patch, including exports made without a host grant."""
        return self._verified_export(session_id, record_id)["patch"]

    def project_export(self, session_id: str, record_id: str) -> dict[str, Any]:
        """Read an exact host-bound project proposal for local review."""
        data = self._verified_export(session_id, record_id)
        project = data.get("project")
        if not valid_project_metadata(project):
            raise GatewayError(
                "project_unavailable", "No verified host project binding. Use session diff to export the patch.",
            )
        return {
            "session_id": session_id, "record_id": record_id, "patch": data["patch"],
            "patch_sha256": data["patch_sha256"], **project,
        }

    def cancel_script(self, session_id: str) -> None:
        """Cancel the active GPU command and wait for termination evidence."""
        self._request("DELETE", f"/v1/sessions/{_segment(session_id)}/gpu-command", timeout=60)

    def create_session(
        self, *, input_grant: str | None = None, gpu_worker: str | None = None,
        gpu_device: int = 0, has_inputs: bool = True, snapshot: bool = False,
    ) -> dict[str, Any]:
        """Create a session. Provisioning a verified input sandbox may take longer than a normal POST."""
        if snapshot and (input_grant is None or not has_inputs):
            raise GatewayError("invalid_host_inputs", "A snapshot requires a local input grant.")
        if gpu_worker is not None and input_grant is None:
            raise GatewayError("invalid_gpu_grant", "A GPU requires a local device grant.")
        if input_grant is None:
            return self._request("POST", "/v1/sessions")
        session = self._request("POST", "/v1/sessions", json={"input_grant": input_grant}, timeout=240.0)
        if snapshot and session.get("input_kind") != "snapshot":
            raise GatewayError("host_inputs_unavailable", "The gateway did not confirm the CPU snapshot.")
        if has_inputs and session.get("read_only_inputs") is not True:
            raise GatewayError(
                "host_inputs_unavailable", "The gateway did not confirm read-only inputs. Check its version."
            )
        if gpu_worker is not None:
            gpu = session.get("pytorch", {})
            if (not isinstance(gpu, dict) or gpu.get("available") is not True
                    or gpu.get("worker") != gpu_worker or type(gpu.get("device")) is not int
                    or gpu["device"] != gpu_device):
                raise GatewayError("gpu_unavailable", "The gateway did not confirm the selected GPU")
        return session

    def list_sessions(self, limit: int = 50, cursor: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        return self._request("GET", "/v1/sessions", params=params)

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}")

    def delete_session(self, session_id: str) -> None:
        self._request("DELETE", f"/v1/sessions/{_segment(session_id)}")

    def attach_input(self, session_id: str, token: str) -> dict[str, Any]:
        """Attach one session-bound grant from the local terminal, never a host path."""
        return self._request(
            "POST", f"/v1/sessions/{_segment(session_id)}/inputs", json={"input_grant": token},
            timeout=STREAM_READ_TIMEOUT_SECONDS,
        )

    def detach_inputs(self, session_id: str) -> None:
        """Wait for the current command to finish and the input sandbox to be removed."""
        self._request(
            "DELETE", f"/v1/sessions/{_segment(session_id)}/inputs", timeout=STREAM_READ_TIMEOUT_SECONDS + 120,
        )

    def list_messages(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}/messages")

    def list_plans(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}/plans")

    def plan_progress(self, session_id: str) -> dict[str, Any]:
        """The live progress of the session's plans (``plans``), as the gateway's plan threads last saw it."""
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}/progress")

    def list_workers(self) -> dict[str, Any]:
        """The GPU workers of the gateway (``workers``), those that it cannot use for their version included,
        and the version that it needs (``service_version``)."""
        return self._request("GET", "/v1/workers")

    def put_storage_endpoint(self, endpoint: dict[str, Any]) -> dict[str, Any]:
        """Add or replace one S3 endpoint's credentials on the gateway."""
        return self._request("PUT", "/v1/storage/endpoints", json=endpoint)

    def list_storage_endpoints(self) -> dict[str, Any]:
        return self._request("GET", "/v1/storage/endpoints")

    def remove_storage_endpoint(self, endpoint_url: str) -> None:
        self._request("DELETE", "/v1/storage/endpoints", params={"endpoint_url": endpoint_url})

    def chat(self, session_id: str, text: str) -> dict[str, Any]:
        """Send one message and wait for the complete, saved reply."""
        return self._request("POST", f"/v1/sessions/{_segment(session_id)}/chat", json={"text": text})

    def chat_stream(
        self, session_id: str, text: str, *, show_commands: bool = False
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Send one message over server-sent events and yield ``(event, data)`` pairs.

        The server always ends a turn with ``done``; a stream that stops earlier is an error,
        because the reply may or may not have been saved.
        """
        return self._event_stream(
            f"/v1/sessions/{_segment(session_id)}/chat/stream",
            {"text": text, "show_commands": True} if show_commands else {"text": text},
            "The reply stream ended early; check the session history",
        )

    def gpu_smoke_stream(self, request: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run a GPU smoke test and yield its ``(event, data)`` pairs until ``done``.

        Closing the iterator early closes the connection, and the gateway cancels the run.
        """
        return self._event_stream(
            "/v1/smoke-tests/gpu",
            request,
            "The smoke test stream ended early; see the gateway log for the outcome",
        )

    def _event_stream(
        self, path: str, body: dict[str, Any], interrupted: str
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """POST ``body`` and yield server-sent events; a stream without ``done`` is an error."""
        import httpx

        timeout = httpx.Timeout(DEFAULT_TIMEOUT_SECONDS, read=STREAM_READ_TIMEOUT_SECONDS)
        try:
            with self._http.stream("POST", path, json=body, timeout=timeout) as response:
                if response.is_error:
                    response.read()
                    raise _error_from(response)
                finished = False
                for name, data in _server_sent_events(response.iter_lines()):
                    finished = name == "done"
                    yield name, data
                if not finished:
                    raise GatewayError("stream_interrupted", interrupted)
        except httpx.ReadTimeout:
            # The gateway was reached, but sent nothing (not even a keepalive) for this long.
            raise GatewayError(
                "gateway_no_answer",
                f"The gateway sent nothing for {STREAM_READ_TIMEOUT_SECONDS:.0f} s; its work may still"
                " finish: check /history, and the gateway log",
            ) from None
        except httpx.TransportError:
            raise GatewayError("gateway_unreachable", "Could not reach the gateway") from None

    def get_plan(self, session_id: str, plan_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/sessions/{_segment(session_id)}/plans/{_segment(plan_id)}")

    def _request(self, method: str, path: str, **options: Any) -> dict[str, Any]:
        import httpx

        try:
            response = self._http.request(method, path, **options)
        except httpx.TransportError:
            raise GatewayError("gateway_unreachable", "Could not reach the gateway") from None
        if response.is_error:
            raise _error_from(response)
        if not response.content:
            return {}
        return _versioned_object(response)


def _versioned_object(response: "httpx.Response") -> dict[str, Any]:
    """Parse a JSON object body and reject any API version this client does not speak."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise GatewayError("invalid_response", "The gateway returned a body that is not a JSON object")
    if body.get("api_version") != SUPPORTED_API_VERSION:
        raise GatewayError(
            "unsupported_api_version",
            f"Gateway API version {body.get('api_version')!r} is not supported "
            f"(expected {SUPPORTED_API_VERSION})",
        )
    return body


def _server_sent_events(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse ``event:``/``data:`` frames; each frame ends at a blank line.

    Other lines, such as ``: keepalive`` comments, carry no event and are skipped.
    """
    name, payload = "message", []
    for line in lines:
        if line == "":
            if payload:
                yield name, _event_data("\n".join(payload))
            name, payload = "message", []
        elif line.startswith("event:"):
            name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            payload.append(line[len("data:") :].lstrip())
    if payload:
        yield name, _event_data("\n".join(payload))


def _event_data(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise GatewayError("invalid_response", "The gateway sent an event that is not a JSON object")
    if data.get("api_version") != SUPPORTED_API_VERSION:
        raise GatewayError(
            "unsupported_api_version",
            f"Gateway API version {data.get('api_version')!r} is not supported "
            f"(expected {SUPPORTED_API_VERSION})",
        )
    return data


def _segment(value: str) -> str:
    """Escape one user-supplied URL path segment."""
    return quote(value, safe="")


def _error_from(response: "httpx.Response") -> GatewayError:
    status = response.status_code
    try:
        body = _versioned_object(response)
        error = body["error"]
        return GatewayError(str(error["code"]), str(error["message"]), status)
    except GatewayError as failure:
        if failure.code == "unsupported_api_version":
            raise
        return GatewayError("gateway_error", f"Gateway returned HTTP {status}", status)
    except (KeyError, TypeError):
        return GatewayError("gateway_error", f"Gateway returned HTTP {status}", status)
