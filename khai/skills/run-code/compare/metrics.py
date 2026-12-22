# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check named measurements inside an offline Python command. Append a call to compare()."""

import hashlib
import json
import sys
from fractions import Fraction


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate metric")
    return result


def _number_map(values, expected_hash=None):
    if not isinstance(values, dict) or len(values) > 16:
        raise ValueError("Expected a map of up to 16 measurements")
    for key, value in values.items():
        if not isinstance(key, str) or not 1 <= len(key) <= 64 or not key.isprintable() or key != key.strip():
            raise ValueError("Invalid metric name")
        if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
            raise ValueError("Expected finite measurements")
    if expected_hash is not None:
        encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest() != expected_hash:
            raise ValueError("Measurements differ from the supplied metrics_sha256")


def _number(value: Fraction) -> int | float:
    """Keep integral errors exact and reject out-of-range results instead of returning infinity or zero."""
    rounded = float(value)
    if value and not rounded:
        raise OverflowError
    return value.numerator if value.denominator == 1 else rounded


def _compare(reference: int | float, actual: int | float, tolerance: dict) -> dict:
    # Compare the parsed numbers' decimal forms exactly, including inclusive boundaries like 0.4 - 0.3.
    baseline = Fraction(str(reference))
    error = abs(Fraction(str(actual)) - baseline)
    absolute = Fraction(str(tolerance.get("absolute", 0)))
    relative = Fraction(str(tolerance.get("relative", 0)))
    allowed = max(absolute, relative * abs(baseline))
    return {
        "match": error <= allowed, "reference": reference, "actual": actual,
        "absolute_error": _number(error), "allowed_error": _number(allowed),
    }


def compare(reference, actual, tolerances=None, *, reference_sha256=None, actual_sha256=None):
    """Return an exact or tolerance-based verdict for maps or raw JSON from KHAI_METRICS."""
    if isinstance(reference, str):
        reference = json.loads(reference, object_pairs_hook=_unique)
    if isinstance(actual, str):
        actual = json.loads(actual, object_pairs_hook=_unique)
    _number_map(reference, reference_sha256)
    _number_map(actual, actual_sha256)
    if not reference:
        raise ValueError("A reference measurement is required")
    if tolerances is None:
        tolerances = {}
    if not isinstance(tolerances, dict) or tolerances.keys() - reference.keys():
        raise ValueError("Each tolerance must name a reference metric")
    for bounds in tolerances.values():
        _number_map(bounds)
        if not bounds or bounds.keys() - {"absolute", "relative"} or min(bounds.values()) < 0:
            raise ValueError("Expected nonnegative absolute or relative bounds")

    missing = sorted(reference.keys() - actual.keys())
    unexpected = sorted(actual.keys() - reference.keys())
    metrics = {
        key: _compare(reference[key], actual[key], tolerances.get(key, {}))
        for key in sorted(reference.keys() & actual.keys())
    }
    return {
        "match": not missing and not unexpected and all(metric["match"] for metric in metrics.values()),
        "metrics": metrics, "missing": missing, "unexpected": unexpected,
    }
