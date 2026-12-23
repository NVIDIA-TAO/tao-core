# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""String-backed enum base for CV contracts."""

from enum import Enum


class Name(str, Enum):
    """A closed vocabulary: members compare, hash and serialize as their string value."""

    def __str__(self) -> str:
        """The member's wire string."""
        return self.value

    @classmethod
    def values(cls) -> tuple[str, ...]:
        """Every member's wire string, in declaration order."""
        return tuple(member.value for member in cls)
