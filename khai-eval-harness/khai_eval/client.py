# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KHAI gateway's REST API, as a user's client sees it."""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from typing import Any


class GatewayError(Exception):
    """The gateway answered with an error (``status``, ``code``), or did not answer (``status`` None)."""

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.status = code, status


class Client:
    def __init__(self, port: int) -> None:
        self._base = f"http://127.0.0.1:{port}"
        # The gateway is on this machine: a proxy set in the environment must not get the request.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ready(self) -> bool:
        try:
            self._call("GET", "/v1/user", timeout=5)
        except GatewayError as error:
            return error.status is not None and error.status < 500
        return True

    def config(self) -> dict[str, Any]:
        return self._call("GET", "/v1/config", timeout=30)

    def new_session(self) -> str:
        try:
            return str(self._call("POST", "/v1/sessions", timeout=60)["session_id"])
        except (KeyError, TypeError):
            raise GatewayError("unexpected_reply", "the new session has no session_id", 200) from None

    def chat(self, session_id: str, text: str, timeout: float) -> str:
        """One turn: what KHAI replied to ``text``."""
        answer = self._call("POST", f"/v1/sessions/{session_id}/chat", {"text": text}, timeout)
        try:
            return str(answer["reply"]["content"])
        except (KeyError, TypeError):
            raise GatewayError("unexpected_reply", "the chat answer has no reply.content", 200) from None

    def _call(self, method: str, path: str, body: Any = None, timeout: float = 60) -> Any:
        request = urllib.request.Request(self._base + path, method=method)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise _refusal(error) from None
        except TimeoutError:
            raise GatewayError("timeout", f"no answer to {method} {path} in {timeout:g} s") from None
        except urllib.error.URLError as error:
            timed_out = isinstance(error.reason, TimeoutError)
            raise GatewayError("timeout" if timed_out else "unreachable", str(error.reason)) from None
        except (OSError, http.client.HTTPException) as error:
            raise GatewayError("unreachable", repr(error)) from None
        except ValueError:
            raise GatewayError("unexpected_reply", f"{method} {path} did not answer JSON", 200) from None


def _refusal(error: urllib.error.HTTPError) -> GatewayError:
    try:
        detail = json.loads(error.read())["error"]
        return GatewayError(str(detail["code"]), str(detail["message"]), error.code)
    except (OSError, ValueError, KeyError, TypeError):
        return GatewayError("http_error", f"HTTP {error.code}", error.code)
