# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A CV failure as a khai.core error: ``fail`` raises the error class of the failure's kind and
keeps the diagnostic fields in ``details``. The host's rules and a gear's decisions both fail
through it, so neither imports the other.

``kind`` is the error class (``khai.core.errors``): ``ValidationError`` (the request, data or
configuration is wrong; the default), ``CapabilityError`` (versions, model / task / workflow
combinations or image coverage do not fit), ``ProviderError`` (target, storage, network, GPU,
container), ``ConflictError`` (a stale version or a changed input), ``BudgetExceeded``,
``NotFoundError`` or ``KhaiError`` itself (``internal``: a bug). The diagnostic fields add no
category: ``remediation`` (what to do), ``path`` (the offending field), ``stage``,
``failure_class`` (what failed: infra, hardware, workflow, config_data, code), ``owner`` and any
other JSON ``details``.
"""

from typing import Any, NoReturn

from khai.core.errors import ValidationError

DIAGNOSTICS = ("remediation", "path", "stage", "failure_class", "owner")


def fail(code: str, message: str, **info: Any) -> NoReturn:
    """Raise ``info["kind"]`` (default ``ValidationError``) with ``code`` and ``message``;
    ``retryable`` is passed on, the diagnostic fields (``DIAGNOSTICS``; empty ones are left out) and
    ``details`` (a mapping) go into the error's ``details``. Any other keyword is a ``TypeError``.
    """
    kind = info.pop("kind", ValidationError)
    code = getattr(code, "value", code)  # a vocab.ErrorCode member, or its string
    retryable = info.pop("retryable", False)
    details: dict[str, Any] = dict(info.pop("details", None) or {})
    unknown = set(info) - set(DIAGNOSTICS)
    if unknown:
        raise TypeError(f"Unknown error fields: {sorted(unknown)}")
    details.update(
        {key: list(value) if key == "path" else value for key, value in info.items() if value}
    )
    raise kind(code, message, details, retryable=retryable)


__all__ = ["DIAGNOSTICS", "fail"]
