# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every test of the application gets."""

import pytest
from quick_disk import no_disk_waits


@pytest.fixture(autouse=True)
def no_openshell_of_this_machine(monkeypatch):
    """A gateway on the host looks for an OpenShell gateway on its machine. In a test it finds none, so no
    test makes or deletes sandboxes there."""
    monkeypatch.setattr("khai.integrations.sandbox.openshell.missing", lambda: "this is a test")


@pytest.fixture(scope="module", autouse=True)
def _quick_disk():
    with no_disk_waits():
        yield
