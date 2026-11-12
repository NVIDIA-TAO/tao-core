# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public failure API; exception and wire-record imports remain compatible."""

from khai.core._exceptions import BudgetExceeded as BudgetExceeded
from khai.core._exceptions import CapabilityError as CapabilityError
from khai.core._exceptions import ConflictError as ConflictError
from khai.core._exceptions import ErrorCategory as ErrorCategory
from khai.core._exceptions import KhaiError as KhaiError
from khai.core._exceptions import NotFoundError as NotFoundError
from khai.core._exceptions import ProviderError as ProviderError
from khai.core._exceptions import SchemaVersionError as SchemaVersionError
from khai.core._exceptions import ValidationError as ValidationError
from khai.core.contracts.error_info import ErrorInfo as ErrorInfo
