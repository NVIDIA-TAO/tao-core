# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One describe fetch per store (``describes.fetch_for_planning`` /
``start_fetch_for_planning``): the gateway's background prefetch and a reader that needs the
offers share the one in-flight fetch — a second caller waits for its answer instead of running
a second fetch; a failed fetch frees the store and raises to whoever waited on it."""

import threading
from types import SimpleNamespace

import pytest

from khai.harness.cv.site import describes


def _site(root):
    return SimpleNamespace(execution=SimpleNamespace(root=root))


def _fake_fetch(monkeypatch, tmp_path, lacking=("_",), result=None, error=None, gate=None):
    """The fetch machinery replaced by a counted fake: ``gate`` (an Event) holds the fetch open
    while a second caller arrives."""
    calls = []

    def run(site):
        calls.append(site)
        if gate is not None:
            assert gate.wait(timeout=30)
        if error is not None:
            raise error
        return result if result is not None else []

    monkeypatch.setattr(describes, "_lacking", lambda site: list(lacking))
    monkeypatch.setattr(describes, "_fetch_for_planning", run)
    return calls


def test_nothing_lacking_starts_and_fetches_nothing(monkeypatch, tmp_path):
    calls = _fake_fetch(monkeypatch, tmp_path, lacking=())
    site = _site(tmp_path)
    assert describes.start_fetch_for_planning(site) is False
    assert describes.fetch_for_planning(site) == []
    assert calls == []


def test_a_background_fetch_answers_the_planning_caller_once(monkeypatch, tmp_path):
    gate = threading.Event()
    calls = _fake_fetch(monkeypatch, tmp_path, result=["c"], gate=gate)
    site = _site(tmp_path)

    assert describes.start_fetch_for_planning(site) is True
    # a second start while the fetch is in flight starts nothing
    assert describes.start_fetch_for_planning(site) is False
    # a reader that needs the offers waits for the same fetch, then gets its missing list
    gate.set()
    assert describes.fetch_for_planning(site) == ["c"]
    assert len(calls) == 1


def test_a_sync_fetch_answers_a_second_reader_and_blocks_a_start(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    calls = _fake_fetch(monkeypatch, tmp_path, result=["b"], gate=release)
    site = _site(tmp_path)
    waited = {}

    def owner():
        waited["owner"] = describes.fetch_for_planning(site)

    def reader():
        assert entered.wait(timeout=30)  # the owner's fetch holds the gate
        waited["reader"] = describes.fetch_for_planning(site)

    # hold the fake fetch open until the owner is inside it
    def open_once(site):
        calls.append(site)
        entered.set()
        assert release.wait(timeout=30)
        return ["b"]

    monkeypatch.setattr(describes, "_fetch_for_planning", open_once)
    first = threading.Thread(target=owner)
    second = threading.Thread(target=reader)
    first.start()
    second.start()
    # while the owner's fetch holds, the background start declines
    assert entered.wait(timeout=30)
    assert describes.start_fetch_for_planning(site) is False
    release.set()
    first.join(timeout=30)
    second.join(timeout=30)
    assert waited["owner"] == waited["reader"] == ["b"]
    assert len(calls) == 1


def test_a_failed_fetch_raises_to_the_waiter_and_frees_the_store(monkeypatch, tmp_path):
    gate = threading.Event()
    boom = RuntimeError("describe job died")
    calls = _fake_fetch(monkeypatch, tmp_path, error=boom, gate=gate)
    site = _site(tmp_path)

    assert describes.start_fetch_for_planning(site) is True
    gate.set()
    with pytest.raises(RuntimeError, match="describe job died"):
        describes.fetch_for_planning(site)
    assert len(calls) == 1
    # the store's in-flight slot is free again: the next caller fetches itself
    monkeypatch.setattr(describes, "_fetch_for_planning", lambda site: calls.append(site) or ["a"])
    assert describes.fetch_for_planning(site) == ["a"]
    assert len(calls) == 2
