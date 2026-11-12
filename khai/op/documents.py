# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``SCHEMA_VERSION``: the ``schema_version`` every CV document a pack writes carries, read from khai.core's
``Versioned`` document model (``khai.core.cv`` defines the documents but exports no constant for their version).
"""
from typing import get_args

from khai.core.cv.document import Versioned

SCHEMA_VERSION: int = get_args(Versioned.model_fields["schema_version"].annotation)[0]
