# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV agent loop's input determination (``InputDetermination``): a partial request completed against
its workflow and the defaults, with one line per value that was filled in.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.harness.cv.context import CvContext
from khai.harness.cv.documents import plain
from khai.harness.cv.errors import fail
from khai.harness.cv.planner.requests import validate_request


@dataclass(frozen=True)
class Completion:
    """The completed request and one ``"<path> = <value> (default)"`` line per value filled in."""

    request: dict[str, Any]
    applied: list[str] = field(default_factory=list)


class RequestInputDetermination:
    """Completes a partial request: the workflow's settings and every defaulted field, normalized the
    way the planner reads it; a value the request gives is never replaced.
    """

    def __init__(self, context: CvContext) -> None:
        self.context = context

    def complete(self, partial: Mapping[str, Any]) -> Completion:
        """The completed request; ``invalid_arguments`` with every issue when it cannot be planned."""
        checked = validate_request(partial, self.context)
        if not checked["valid"]:
            fail(
                ErrorCode.INVALID_ARGUMENTS,
                "The request cannot be planned",
                details={
                    "issues": [
                        {
                            **issue,
                            "code": getattr(issue.get("code"), "value", issue.get("code")),
                        }
                        for issue in checked["issues"]
                    ],
                    "issues_text": plain(checked["issues"]),
                },
            )
        request = checked["request"]
        applied = [f"{path} = {value} (default)" for path, value in _filled(partial, request)]
        return Completion(request, applied + checked.get("notes", []))


def _filled(given: Any, completed: Any, path: str = "") -> list[tuple[str, Any]]:
    """``(path, value)`` of every value ``completed`` has and ``given`` lacks, but an empty block
    (``{}``: no methods chosen, no workflow settings), which fills in nothing. A value given in a
    shorthand form (a location string for ``{uri: ...}``, ``model.id`` for ``model.candidates``) is
    the user's, so nothing under it is.
    """
    if isinstance(completed, list) and isinstance(given, list) and len(given) == len(completed):
        return [
            found
            for index, (mine, theirs) in enumerate(zip(given, completed))
            for found in _filled(mine, theirs, f"{path}[{index}]")
        ]
    if not isinstance(completed, Mapping):
        return [] if given is not None else [(path, completed)]
    if given is not None and not isinstance(given, Mapping):
        return []
    if given and set(given) - set(completed):  # rewritten into its canonical form
        return []
    given = given or {}
    filled = []
    # Store round-trips sort JSON keys; the approved default report must keep the same order.
    for key, value in sorted(completed.items()):
        where = f"{path}.{key}" if path else str(key)
        if key not in given:
            if value != {}:
                filled.append((where, value))
        else:
            filled += _filled(given[key], value, where)
    return filled
