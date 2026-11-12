# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker registration remains a strict domain record outside the RPC envelope."""

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import SchemaVersionError, ValidationError


def registration(**changes):
    return WorkerRegistration(
        **{
            "worker_id": "worker-1",
            "instance_id": "boot-1",
            "scope": AccessScope(user_id="user", workspace_id="workspace"),
            "target_id": "target-1",
            **changes,
        }
    )


def test_registration_round_trip_and_process_identity():
    first = registration()
    assert WorkerRegistration.from_dict(first.to_dict()) == first
    restarted = registration(instance_id="boot-2")
    assert first.worker_id == restarted.worker_id
    assert first.instance_id != restarted.instance_id


@pytest.mark.parametrize("value", ["", " ", "bad\x00id", "bad\nid", "a" * 257, True, 3])
@pytest.mark.parametrize("field", ["worker_id", "instance_id", "target_id"])
def test_bad_registration_identity(field, value):
    with pytest.raises(ValidationError):
        registration(**{field: value})


def test_schema_unknown_fields_and_nested_scope_fail_closed():
    wire = registration().to_dict()
    with pytest.raises(SchemaVersionError):
        WorkerRegistration.from_dict({**wire, "schema_version": 2})
    with pytest.raises(ValidationError):
        WorkerRegistration.from_dict({**wire, "token": "not-a-contract-field"})
    wire["scope"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        WorkerRegistration.from_dict(wire)
