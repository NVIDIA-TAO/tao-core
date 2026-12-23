# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application exposing the session service over REST; no authentication yet."""

import asyncio
import json
import logging
import re

import khai
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

from khai.core.errors import CapabilityError, ErrorCategory, KhaiError
from khai.harness.planning.coordinator import PlanRuntime
from khai.harness.runtime.engine import ChatEvent, ChatService

from khai.apps.config.storage import s3_config, s3_endpoint
from khai.apps.gateway.service import API_VERSION, PLANS_UNAVAILABLE, SessionService, plan_progress
from khai.apps.gateway.telemetry import install_routes
from khai.apps.host.gpu_smoke import DEFAULT_MODEL_URI, DEFAULT_WAIT_SECONDS, GpuSmokeRequest

if TYPE_CHECKING:
    from fastapi import FastAPI
    from khai.integrations.compute.connections import HostWorkerListener
    from khai.integrations.storage.s3_endpoints import S3Endpoint, S3EndpointRegistry
    from khai.integrations.telemetry.resource_monitoring import SystemHealth

    from khai.integrations.compute.backends.registered import RegisteredCompute
    from khai.apps.host.gpu_smoke import GpuSmokeRunner, SmokeEvent

# Reuse uvicorn's logger so the listener's address appears with the server's own startup lines.
_LOGGER = logging.getLogger("uvicorn.error")

_STATUS_BY_CATEGORY = {
    ErrorCategory.VALIDATION: 422,
    ErrorCategory.SCHEMA_VERSION: 422,
    ErrorCategory.NOT_FOUND: 404,
    ErrorCategory.CONFLICT: 409,
    ErrorCategory.CAPABILITY: 409,
    ErrorCategory.PROVIDER: 502,
}


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _host_name(header: str) -> str:
    """Return the hostname of a Host header value, without port or IPv6 brackets."""
    if header.startswith("["):
        return header[1:].partition("]")[0]
    return header.partition(":")[0]


CHAT_NOT_CONFIGURED = "chat_not_configured"
WORKER_LISTENER_DISABLED = "worker_listener_disabled"
STORAGE_ENDPOINTS_UNAVAILABLE = "storage_endpoints_unavailable"


def _status_for(error: KhaiError) -> int:
    if error.code in (PLANS_UNAVAILABLE, CHAT_NOT_CONFIGURED):
        return 501
    return _STATUS_BY_CATEGORY.get(error.category, 500)


def _envelope(
    status: int, code: str, message: str, retryable: bool = False
) -> dict[str, Any]:
    return {
        "status": status,
        "body": {
            "api_version": API_VERSION,
            "error": {"code": code, "message": message, "retryable": retryable},
        },
    }


def _sse(event: ChatEvent) -> str:
    # A comment line keeps the connection visibly alive without being an event the client parses.
    if event.name == "keepalive":
        return ": keepalive\n\n"
    return f"event: {event.name}\ndata: {json.dumps(event.data)}\n\n"


def _smoke_sse(event: "SmokeEvent") -> str:
    # A comment line keeps the connection visibly alive without being an event the client parses.
    if event.name == "keepalive":
        return ": keepalive\n\n"
    data = {"api_version": API_VERSION, **event.data}
    return f"event: {event.name}\ndata: {json.dumps(data)}\n\n"


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
# How long a chat stream may stay silent before a keepalive comment (the CLI reads a turn for up to
# ``client.STREAM_READ_TIMEOUT_SECONDS``).
CHAT_KEEPALIVE_SECONDS = 15.0
_SSE_RESPONSES = {
    200: {"description": "Server-sent events", "content": {"text/event-stream": {"schema": {"type": "string"}}}}
}


def _endpoint_view(
    registry: "S3EndpointRegistry", endpoint: "S3Endpoint"
) -> dict[str, Any]:
    """An endpoint as the API shows it: never its secret, and only the end of its key ID."""
    return {
        **endpoint.describe(),
        "default": registry.default_endpoint == endpoint.endpoint_url,
    }


def _api_version() -> str:
    """The OpenAPI ``info.version``: semver whose major is the wire API version the envelopes and
    ``/v<major>/`` paths carry, its minor.patch the khai distribution's when that is a clean
    ``x.y.z``, else ``0.0`` (a development build)."""
    release = re.fullmatch(r"\d+\.(\d+\.\d+)", khai.__version__)
    return f"{API_VERSION}.{release.group(1) if release else '0.0'}"


def create_app(
    service: SessionService,
    chat: ChatService | None = None,
    plans: PlanRuntime | None = None,
    *,
    close_resources: Callable[[], Awaitable[None]] | None = None,
    worker_listener: "HostWorkerListener | None" = None,
    gpu_smoke: "GpuSmokeRunner | None" = None,
    storage_endpoints: "S3EndpointRegistry | None" = None,
    cv_compute: "RegisteredCompute | None" = None,
    telemetry: Any = None,
    telemetry_scope: Any = None,
    health: "SystemHealth | None" = None,
    configuration: Any = None,
) -> "FastAPI":
    """Build the gateway app; fastapi is imported here so importing this module stays cheap.

    A ``worker_listener`` is started when the app starts, so a port that cannot be bound stops
    startup, and closed when it stops. ``gpu_smoke`` runs GPU smoke tests on that listener's
    workers on request; an active run is cancelled when the app stops, before the listener closes.
    ``storage_endpoints`` holds the S3 credentials users manage through ``/v1/storage/endpoints``.
    ``cv_compute`` (the gear sessions' compute backend) runs its calls on the app's event loop from
    when the app starts, before the plans start. ``health`` runs its system health check from when
    the app starts until it stops (and it must not delay readiness). ``configuration`` (the
    live ``GatewayConfiguration``) serves ``/v1/config`` and holds the chat and plans a
    configuration change swaps in.
    """
    from fastapi import Body, FastAPI, Query, Request  # optional: apps
    from fastapi.exceptions import RequestValidationError  # optional: apps
    from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse  # optional: apps
    from pydantic import BaseModel, Field  # optional: apps
    from starlette.exceptions import HTTPException as StarletteHTTPException  # optional: apps

    def respond(envelope: dict[str, Any]) -> JSONResponse:
        return JSONResponse(status_code=envelope["status"], content=envelope["body"])

    class ChatBody(BaseModel):
        text: str

    class S3Body(BaseModel):
        endpoint_url: str
        bucket: str
        access_key_id: str
        secret_access_key: str
        region: str | None = None
        addressing_style: str | None = None

    class EndpointBody(BaseModel):
        endpoint_url: str
        access_key_id: str
        secret_access_key: str
        region: str | None = None
        default: bool = False

    class StopPlanBody(BaseModel):
        reason: str = Field(min_length=1)
        request_id: str = Field(min_length=1)

    class GpuSmokeBody(BaseModel):
        s3: S3Body | None = None
        model_uri: str = DEFAULT_MODEL_URI
        worker_id: str | None = None
        wait_seconds: float = DEFAULT_WAIT_SECONDS

    @asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        # Register cleanup before starting: startup failures must also release RAG/model resources.
        # Exit callbacks run in reverse: plans, smoke jobs, listener, chat, then RAG.
        async with AsyncExitStack() as cleanup:
            if close_resources is not None:
                cleanup.push_async_callback(close_resources)
            if health is not None:
                # Run the system health check for the app's whole life; it closes after chat.
                await health.start()
                cleanup.push_async_callback(health.close)
            async def close_chat():
                current = configuration.chat if configuration else chat
                if current:
                    await current.close()
            cleanup.push_async_callback(close_chat)
            if worker_listener is not None:
                await worker_listener.start()
                cleanup.push_async_callback(worker_listener.close)
                _LOGGER.info(
                    "Worker listener accepting any worker on %s:%s",
                    worker_listener.bind_host,
                    worker_listener.bound_port,
                )
            if gpu_smoke is not None:
                cleanup.push_async_callback(gpu_smoke.close)
            if cv_compute is not None:
                cv_compute.start(asyncio.get_running_loop())
            async def stop_plans():
                current = configuration.plans if configuration else plans
                if current and (configuration or chat is not None):
                    await asyncio.to_thread(current.stop)
            cleanup.push_async_callback(stop_plans)
            if plans is not None and chat is not None:
                plans.start(chat, asyncio.get_running_loop())
            if configuration:
                configuration.start()
            yield

    app = FastAPI(title="KHAI Gateway API", version=_api_version(), lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    async def api_docs() -> RedirectResponse:
        return RedirectResponse("docs")
    # info.version's major is the wire API version the envelopes carry as api_version and the
    # paths as /v<major>/; the package's own version goes under x-khai-version.
    default_openapi = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = default_openapi()
            schema["info"]["x-khai-version"] = khai.__version__
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi
    if telemetry_scope is not None:
        install_routes(app, telemetry, telemetry_scope)

    def require_endpoints() -> "S3EndpointRegistry":
        if storage_endpoints is None:
            raise CapabilityError(
                STORAGE_ENDPOINTS_UNAVAILABLE,
                "This gateway does not hold S3 endpoint credentials",
            )
        return storage_endpoints

    def require_chat() -> ChatService:
        current = configuration.chat if configuration else chat
        if current is None:
            raise CapabilityError(
                CHAT_NOT_CONFIGURED, "Configure khai llm using /model in the KHAI CLI"
            )
        return current

    @app.middleware("http")
    async def _loopback_hosts_only(request: Request, call_next: Any) -> Any:
        # Without authentication, a web page must not reach this service by DNS rebinding.
        if _host_name(request.headers.get("host", "")) not in _LOOPBACK_HOSTS:
            return respond(
                _envelope(400, "invalid_host", "Requests must address a loopback host")
            )
        return await call_next(request)

    @app.exception_handler(KhaiError)
    async def _khai_error(_: Request, error: KhaiError) -> JSONResponse:
        info = error.info
        return respond(
            _envelope(_status_for(error), info.code, info.message, info.retryable)
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, error: StarletteHTTPException) -> JSONResponse:
        return respond(_envelope(error.status_code, "http_error", str(error.detail)))

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        fields = ", ".join(
            sorted(
                {".".join(str(part) for part in item["loc"]) for item in error.errors()}
            )
        )
        return respond(
            _envelope(422, "invalid_request", f"Invalid request parameters: {fields}")
        )

    if configuration is not None:
        @app.get("/v1/config", summary="Read settings, credential presence and pending restart state")
        async def get_configuration() -> dict:
            return configuration.public()

        @app.put("/v1/config/{group}")
        async def update_configuration(
            group: Literal["khai", "deft", "hugging_face", "ngc_api", "system", "effort"],
            body: dict = Body(
                ...,
                description=(
                    "Model profiles require base_url, model and api_key (which may be empty). "
                    "Registry profiles take api_key. An empty string clears the credential. "
                    "System updates take one or more editable systemconfig fields from GET /v1/config. "
                    "Effort takes effort: high (Intake reasons first, the default) or low (it answers at once)."
                ),
                openapi_examples={
                    "model": {"value": {"base_url": "http://localhost:8000/v1", "model": "my-model", "api_key": ""}},
                    "registry": {"value": {"api_key": ""}},
                    "system": {"value": {"KHAI_GATEWAY_PORT": 8650}},
                    "effort": {"value": {"effort": "low"}},
                },
            ),
        ) -> dict:
            """Check a user profile before saving it, or stage system settings for the next restart."""
            return await configuration.update(group, body)

    @app.get("/v1/user")
    async def get_user() -> Any:
        return service.current_user()

    @app.post("/v1/sessions", status_code=201)
    async def create_session() -> Any:
        return await service.create()

    @app.get("/v1/sessions")
    async def list_sessions(limit: int = Query(50), cursor: str | None = None) -> Any:
        return await service.list(limit, cursor)

    @app.get("/v1/sessions/{session_id}")
    async def get_session(session_id: str) -> Any:
        return await service.get(session_id)

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> Response:
        await service.delete(session_id)
        return Response(status_code=204)

    @app.get("/v1/sessions/{session_id}/messages")
    async def list_messages(session_id: str) -> Any:
        return await service.messages(session_id)

    @app.post("/v1/sessions/{session_id}/chat")
    async def chat_turn(session_id: str, body: ChatBody) -> Any:
        handle = await require_chat().start_turn(session_id, body.text)
        return await handle.result()

    @app.post("/v1/sessions/{session_id}/chat/stream", response_class=StreamingResponse, responses=_SSE_RESPONSES)
    async def chat_turn_stream(session_id: str, body: ChatBody) -> StreamingResponse:
        # Validation errors surface here as normal HTTP errors, before the stream opens.
        handle = await require_chat().start_turn(session_id, body.text)

        async def events() -> AsyncIterator[str]:
            async for event in handle.events(keepalive_seconds=CHAT_KEEPALIVE_SECONDS):
                yield _sse(event)

        return StreamingResponse(
            events(), media_type="text/event-stream", headers=_SSE_HEADERS
        )

    @app.put("/v1/storage/endpoints")
    async def put_storage_endpoint(body: EndpointBody) -> Any:
        registry = require_endpoints()
        endpoint = s3_endpoint(body.model_dump(exclude={"default"}))
        registry.put(endpoint)
        if body.default:
            registry.make_default(endpoint.endpoint_url)
        return {
            "api_version": API_VERSION,
            "endpoint": _endpoint_view(registry, endpoint),
        }

    @app.get("/v1/storage/endpoints")
    async def list_storage_endpoints() -> Any:
        registry = require_endpoints()
        views = [
            _endpoint_view(registry, endpoint) for endpoint in registry.endpoints()
        ]
        return {"api_version": API_VERSION, "endpoints": views}

    @app.delete("/v1/storage/endpoints", status_code=204)
    async def remove_storage_endpoint(endpoint_url: str = Query(...)) -> Response:
        require_endpoints().remove(endpoint_url)
        return Response(status_code=204)

    @app.post("/v1/smoke-tests/gpu", response_class=StreamingResponse, responses=_SSE_RESPONSES)
    async def gpu_smoke_test(body: GpuSmokeBody) -> StreamingResponse:
        # Validation and a run already in progress surface here, before the stream opens.
        if gpu_smoke is None:
            raise CapabilityError(
                WORKER_LISTENER_DISABLED,
                "The GPU smoke test needs the worker listener; it is disabled",
            )
        run = gpu_smoke.start(
            GpuSmokeRequest(
                model_uri=body.model_uri,
                storage=s3_config(body.s3.model_dump()) if body.s3 is not None else None,
                worker_id=body.worker_id,
                wait_seconds=body.wait_seconds,
            )
        )

        async def events() -> AsyncIterator[str]:
            # Closing the run's stream at once, also on disconnect, is what cancels the run.
            async with aclosing(run.events()) as stream:
                async for event in stream:
                    yield _smoke_sse(event)

        return StreamingResponse(
            events(), media_type="text/event-stream", headers=_SSE_HEADERS
        )

    @app.get("/v1/sessions/{session_id}/plans")
    async def list_plans(session_id: str) -> Any:
        return await service.plans(session_id)

    @app.get("/v1/sessions/{session_id}/progress")
    async def plan_progress_view(session_id: str) -> Any:
        # The plan threads' last view of the session's plans: no store read, so it can be polled.
        return plan_progress(configuration.plans if configuration else plans, session_id)

    @app.get("/v1/sessions/{session_id}/plans/{plan_id}")
    async def get_plan(session_id: str, plan_id: str) -> Any:
        return await service.plan(session_id, plan_id)

    @app.get("/v1/sessions/{session_id}/plans/{plan_id}/report")
    async def get_plan_report(session_id: str, plan_id: str) -> Any:
        return await service.report(session_id, plan_id)

    @app.post("/v1/sessions/{session_id}/plans/{plan_id}/stop", status_code=202)
    async def stop_plan(session_id: str, plan_id: str, body: StopPlanBody) -> Any:
        return await service.stop(session_id, plan_id, body.reason, body.request_id)

    return app
