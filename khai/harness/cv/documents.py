# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for the CV documents the harness writes. Their ``payload_type`` names are khai.core's
(``khai.core.cv.payloads``).

* ``SCHEMA_VERSION``: the ``schema_version`` every CV document carries (khai.core's,
  ``khai.core.cv.document``).

``plain`` makes a harness value the JSON a wire record accepts (vocabulary members become
their strings).
"""

import json
from typing import Any

from khai.core.cv.document import SCHEMA_VERSION as SCHEMA_VERSION
from khai.core.cv.validation import canonical_json


def plain(value: Any) -> Any:
    """``value`` as the plain JSON it serializes to (a ``vocab`` member becomes its string, a tuple a
    list); ``ValueError`` for a non-finite number.
    """
    return json.loads(canonical_json(value))
