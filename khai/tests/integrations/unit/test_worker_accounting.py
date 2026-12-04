# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable lease observations preserve gaps independently of Docker lifecycle work."""

import sqlite3

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.workers.accounting import WorkerAccounting


@pytest.fixture
def accounting(tmp_path):
    store = WorkerAccounting(tmp_path / "accounting.sqlite")
    store.tick(100.0)
    return store


def test_delayed_contact_keeps_observation_time_without_claiming_clock_rollback(accounting):
    accounting.contact(105.0, 10.0)
    accounting.tick(120.0)
    accounting.contact(109.0, 10.0)

    # A lifecycle tick ran while this pong awaited persistence. Its high-water
    # timestamp is neither the pong's time nor evidence of a reversed clock.
    now, last_contact, expired = accounting.tick(120.0)
    assert (now, last_contact, expired) == (120.0, 109.0, False)
    assert now - last_contact >= 10.0  # A late DB write cannot grant extra lease.


def test_true_gap_stays_latched_across_later_healthy_contacts_and_restart(accounting):
    accounting.contact(110.0, 10.0)  # Exactly the deadline is an expired interval.
    accounting.contact(111.0, 10.0)
    restored = WorkerAccounting(accounting.path, existing_history=True)
    assert restored.tick(111.0) == (111.0, 111.0, True)

    # Only the enforcer may acknowledge this after durable Project stop fences.
    restored.acknowledge_expiry(111.0, 111.0, 10.0)
    assert restored.tick(111.0) == (111.0, 111.0, False)


def test_gap_during_fencing_cannot_be_cleared_by_an_older_acknowledgment(accounting):
    accounting.contact(110.0, 10.0)
    now, contact, expired = accounting.tick(110.0)
    assert expired
    accounting.contact(120.0, 10.0)  # Another full gap before the fence pass ends.
    accounting.acknowledge_expiry(contact, now, 10.0)
    assert accounting.tick(120.0) == (120.0, 120.0, True)


def test_newer_contact_during_fencing_requires_a_fresh_acknowledgment(accounting):
    accounting.contact(110.0, 10.0)
    now, contact, expired = accounting.tick(110.0)
    assert expired
    accounting.contact(111.0, 10.0)
    accounting.acknowledge_expiry(contact, now, 10.0)
    assert accounting.tick(111.0) == (111.0, 111.0, True)


def test_acknowledgment_cannot_clear_expiry_after_the_accounting_clock_advances(accounting):
    accounting.contact(110.0, 10.0)
    now, contact, expired = accounting.tick(110.0)
    assert expired
    accounting.tick(120.0)
    accounting.acknowledge_expiry(contact, now, 10.0)
    assert accounting.tick(120.0) == (120.0, 110.0, True)


@pytest.mark.parametrize("now", [109.0, 120.0, 125.0])
def test_acknowledgment_requires_a_contact_fresh_at_the_supplied_time(accounting, now):
    accounting.contact(110.0, 10.0)
    accounting.acknowledge_expiry(110.0, now, 10.0)
    assert accounting.tick(max(110.0, now))[2] is True


def test_ordered_contact_clock_rollback_latches_expiry_without_reducing_last_contact(accounting):
    accounting.contact(105.0, 10.0)
    accounting.contact(104.0, 10.0)
    assert accounting.tick(105.0) == (105.0, 105.0, True)


@pytest.mark.parametrize("observed_at,timeout", [(True, 10.0), (105.0, 0.0), (105.0, float("inf"))])
def test_invalid_contact_timestamps_do_not_change_durable_lease(accounting, observed_at, timeout):
    with pytest.raises(ValidationError):
        accounting.contact(observed_at, timeout)
    assert accounting.tick(100.0) == (100.0, 100.0, False)


@pytest.mark.parametrize("bad_contact", ["corrupt", float("inf"), -1.0])
def test_contact_rejects_corrupt_persisted_deadline_with_a_typed_failure(accounting, bad_contact):
    with sqlite3.connect(accounting.path) as db:
        db.execute("UPDATE clock SET last_contact=? WHERE id=1", (bad_contact,))
    with pytest.raises(ProviderError) as error:
        accounting.contact(105.0, 10.0)
    assert error.value.code == "worker_accounting_corrupt"


def test_forgetting_projects_deletes_only_their_intervals(accounting):
    accounting.begin("job-1", "project-a", 100.0)
    accounting.begin("job-2", "project-a", 100.0)
    accounting.begin("job-3", "project-b", 100.0)
    accounting.finish("job-3", 150.0)
    assert accounting.forget_projects(["project-a", "unknown"]) == 2
    assert accounting.totals("project-a", 200.0) == (0.0, False)
    assert accounting.totals("project-b", 200.0) == (50.0, False)
