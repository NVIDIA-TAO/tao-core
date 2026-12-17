# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The base of every CV document model.

A ``Document`` is a wire contract: it is validated the way it travels, as JSON (strict types; enum and literal
values as strings; unknown fields rejected). ``Model.check(value)`` validates a plain dict and returns it
unchanged, so digests over the dict stay stable; ``Model.parse(value)`` returns the typed object.
``Model.model_json_schema()`` is the JSON Schema. Pydantic stays inside ``khai.core.cv``.
"""

import json
from collections.abc import Mapping
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

_DocumentT = TypeVar("_DocumentT", bound="Document")


def first_error(error: ValidationError) -> str:
    """``loc: message`` of a pydantic error's first problem."""
    return _located(error.errors()[0])


def _located(problem: Mapping[str, Any]) -> str:
    """``loc: message`` of one pydantic problem (the message alone when it has no location)."""
    where = ".".join(str(part) for part in problem["loc"])
    return f"{where}: {problem['msg']}" if where else problem["msg"]


class Document(BaseModel):
    """A wire document: strict JSON types, enum values as strings, unknown fields rejected, frozen."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
        use_enum_values=True,
    )

    @classmethod
    def parse(cls: type[_DocumentT], value: Any, name: str | None = None) -> _DocumentT:
        """The typed document for plain JSON data; ``ValueError`` naming the first invalid field."""
        try:
            return cls.model_validate_json(json.dumps(value))
        except ValidationError as error:
            raise ValueError(f"Invalid {name or cls.__name__}: {first_error(error)}") from None
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid {name or cls.__name__}: {error}") from None

    @classmethod
    def check(cls, value: Mapping[str, Any], name: str | None = None) -> Mapping[str, Any]:
        """Validate plain JSON data and return it unchanged."""
        cls.parse(value, name)
        return value

    @classmethod
    def problems(cls, value: Any, name: str | None = None) -> list[str]:
        """Every invalid field of plain JSON data, one ``Invalid <name>: loc: message`` line each, so a
        caller can report them all at once (``parse`` names only the first); empty when it is valid."""
        try:
            cls.model_validate_json(json.dumps(value))
        except ValidationError as error:
            return [f"Invalid {name or cls.__name__}: {_located(problem)}" for problem in error.errors()]
        except (TypeError, ValueError) as error:
            return [f"Invalid {name or cls.__name__}: {error}"]
        return []

    def to_json(self) -> dict[str, Any]:
        """The document as plain JSON data (only the fields that were set)."""
        return self.model_dump(mode="json", exclude_unset=True)


class OpenDocument(Document):
    """A document whose readers ignore fields they do not know (forward-compatible payloads)."""

    model_config = ConfigDict(extra="allow")


class Versioned(Document):
    """A request or result that carries ``schema_version: 1``."""

    schema_version: Literal[1]
