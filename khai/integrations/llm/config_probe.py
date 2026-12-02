# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a candidate credential on its intended provider, without publishing it to other callers."""

import httpx

from khai.core.contracts.llm import ModelRef
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.llm.discovery import PROBE_IMAGE
from khai.integrations.llm.openai import _decode_turn
from khai.integrations.model_sources.ngc import API_URL, AUTH_URL, PERSONAL_KEY_PREFIX


async def check_setting(kind, values, timeout, output_limit, *, transport=None):
    key = values["api_key"]
    if key and (not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key)):
        raise ValidationError("invalid_credential", "The credential contains unsupported characters")
    if kind in ("ngc_api", "hugging_face") and not key:
        return
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    stage = {
        "khai": "harness chat",
        "deft": "DEFT image",
        "hugging_face": "Hugging Face identity",
        "ngc_api": "NGC credential",
    }[kind]
    try:
        async with httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=timeout, transport=transport
        ) as client:
            if kind in ("ngc_api", "hugging_face"):
                if kind == "ngc_api" and not key.startswith(PERSONAL_KEY_PREFIX):
                    r = await client.get(AUTH_URL, params={"service": "ngc"}, auth=("$oauthtoken", key))
                    r.raise_for_status()
                    token = r.json().get("token")
                    if not isinstance(token, str) or not token:
                        raise ValueError
                else:
                    url = (
                        API_URL + "/v2/users/me"
                        if kind == "ngc_api"
                        else "https://huggingface.co/api/whoami-v2"
                    )
                    r = await client.get(url, headers=headers)
                    r.raise_for_status()
                    identity = r.json()
                    if (
                        not isinstance(identity, dict)
                        or not identity
                        or (kind == "hugging_face" and not identity.get("name"))
                    ):
                        raise ValueError
                return
            model = ModelRef(provider="openai-compatible", name=values["model"])
            endpoint = values["base_url"].rstrip("/")
            if kind == "khai":
                r = await client.post(
                    endpoint + "/chat/completions",
                    headers=headers,
                    json={
                        "model": model.name,
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                        values["token_parameter"]: output_limit,
                    },
                )
                r.raise_for_status()
                if not _decode_turn(bytearray(r.content), model).text.strip():
                    raise ValueError
                return
            tool = {
                "type": "function",
                "name": "ping",
                "description": "Confirm the check",
                "strict": False,
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            }
            checks = [
                {
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Name the image color briefly."},
                                {"type": "input_image", "image_url": PROBE_IMAGE, "detail": "auto"},
                            ],
                        }
                    ]
                },
                {
                    "input": [{"role": "user", "content": "Call ping with no arguments."}],
                    "tools": [tool],
                },
            ]
            for body in checks:
                stage = "DEFT function call" if "tools" in body else "DEFT image"
                r = await client.post(
                    endpoint + "/responses",
                    headers=headers,
                    json={"model": model.name, "store": False, "max_output_tokens": output_limit, **body},
                )
                r.raise_for_status()
                turn = _decode_turn(bytearray(r.content), model, responses=True)
                if "tools" in body:
                    if (
                        len(turn.tool_calls) != 1
                        or turn.tool_calls[0].name != "ping"
                        or turn.tool_calls[0].arguments != {}
                    ):
                        raise ValueError
                elif not turn.text.strip():
                    raise ValueError
    except httpx.HTTPStatusError as error:
        message = f"The {stage} check received HTTP {error.response.status_code}."
    except (httpx.HTTPError, TimeoutError):
        message = f"The {stage} check could not reach the provider."
    except (KhaiError, ValueError, TypeError, AttributeError):
        message = f"The {stage} check received an unusable response from the provider."
    else:
        return
    raise ValidationError("config_check_failed", message) from None
