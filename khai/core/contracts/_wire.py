# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-record versioned serialization and immutable contract fields."""

from collections.abc import Mapping
from dataclasses import MISSING, fields
from enum import Enum
from math import isfinite
from types import UnionType
from typing import Any, ClassVar, TypeVar, Union, get_args, get_origin, get_type_hints

from khai.core._exceptions import SchemaVersionError, ValidationError
from khai.core._json import freeze_json
from khai.core.contracts._version import SCHEMA_VERSION

RecordT = TypeVar("RecordT", bound="WireRecord")


def _invalid(field: str) -> "ValidationError":
    return ValidationError("invalid_field", "Invalid contract field type", {"field": field})


def _float_value(value: Any, path: str) -> float:
    if type(value) not in (int, float):
        raise _invalid(path)
    try:
        number = float(value)
    except OverflowError as error:
        raise _invalid(path) from error
    if not isfinite(number) or number != value:
        raise _invalid(path)
    return number


def _normalize(value: Any, annotation: Any, path: str) -> Any:
    if annotation is Any:
        try:
            return freeze_json(value)
        except ValueError as error:
            raise _invalid(path) from error
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        _require_optional_union(args)
        for option in args:
            try:
                return _normalize(value, option, path)
            except ValidationError:
                continue
        raise _invalid(path)
    if origin is Mapping:
        if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
            raise _invalid(path)
        return freeze_json({key: _normalize(item, args[1], path) for key, item in value.items()})
    if origin in (tuple, frozenset):
        containers = (list, tuple) if origin is tuple else (list, tuple, set, frozenset)
        if not isinstance(value, containers):
            raise _invalid(path)
        items = tuple(_normalize(item, args[0], path) for item in value)
        return frozenset(items) if origin is frozenset else items
    if annotation in (str, int, bool, float, type(None)):
        if annotation is float:
            value = _float_value(value, path)
        elif type(value) is not annotation:
            raise _invalid(path)
        return value
    if not isinstance(value, annotation):
        raise _invalid(path)
    return value


def _decode(value: Any, annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        _require_optional_union(args)
        if value is None and type(None) in args:
            return None
        options = [option for option in args if option is not type(None)]
        if len(options) == 1:
            return _decode(value, options[0])
    if origin in (tuple, frozenset) and isinstance(value, list):
        items = tuple(_decode(item, args[0]) for item in value)
        return frozenset(items) if origin is frozenset else items
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(value)
    if isinstance(annotation, type) and issubclass(annotation, WireRecord):
        return annotation.from_dict(value)
    return value


def _require_optional_union(options: tuple[Any, ...]) -> None:
    if len([option for option in options if option is not type(None)]) != 1:
        raise ValidationError("unsupported_contract_union", "Union contracts need an explicit discriminator")


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, WireRecord):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, frozenset)):
        items = sorted(value) if isinstance(value, frozenset) else value
        return [_encode(item) for item in items]
    return value


class WireRecord:
    """Base for frozen dataclass records; nested records retain their wire version."""

    WIRE_VERSION: ClassVar[int] = SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Normalize immutable fields and validate the complete record."""
        annotations = get_type_hints(type(self))
        for item in fields(self):
            value = _normalize(getattr(self, item.name), annotations[item.name], item.name)
            object.__setattr__(self, item.name, value)
        self._validate()

    def _validate(self) -> None:
        """Validate record-specific invariants after type checks and defensive copies."""

    def to_dict(self) -> dict[str, Any]:
        """Return detached finite JSON without live provider handles."""
        return {
            "schema_version": self.WIRE_VERSION,
            **{item.name: _encode(getattr(self, item.name)) for item in fields(self)},
        }

    @classmethod
    def from_dict(cls: type[RecordT], data: Mapping[str, Any]) -> RecordT:
        """Reject malformed fields; finite float fields also accept exact integers."""
        if not isinstance(data, Mapping):
            raise _invalid(cls.__name__)
        try:
            freeze_json(data)
        except ValueError as error:
            raise ValidationError("invalid_json", "Expected a finite JSON envelope") from error
        if type(data.get("schema_version")) is not int or data["schema_version"] != cls.WIRE_VERSION:
            raise SchemaVersionError("unsupported_schema_version", "Unsupported contract schema version")
        annotations = get_type_hints(cls)
        record_fields = {item.name: item for item in fields(cls)}
        if set(data) - {"schema_version"} - set(record_fields):
            raise ValidationError("unknown_field", "Unknown contract fields")
        required = {
            name
            for name, item in record_fields.items()
            if item.default is MISSING and item.default_factory is MISSING
        }
        if required - set(data):
            raise ValidationError(
                "missing_field", "Missing required contract fields", {"fields": sorted(required - set(data))}
            )
        try:
            values = {name: _decode(data[name], annotations[name]) for name in record_fields if name in data}
            return cls(**values)
        except (TypeError, ValueError) as error:
            if isinstance(error, ValidationError):
                raise
            raise ValidationError("invalid_record", "Malformed contract record") from error
