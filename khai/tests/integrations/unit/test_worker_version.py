# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whoever changes the worker service raises its version: a reminder, not a proof.

``worker_source.json`` has the version, and a fingerprint of each file that the worker service consists of.
Run this file as a program to write it anew."""

import hashlib
import json
import re
from pathlib import Path

from khai.core.worker_version import WORKER_SERVICE_VERSION

KHAI = Path(__file__).resolve().parents[3]
RECORD = Path(__file__).with_name("worker_source.json")
# khai/AGENTS.md ("Worker service version") has the same list, for people and coding agents.
WORKER_SOURCE = (
    "integrations/compute/workers/*.py",
    "integrations/compute/scripts/*",
    "integrations/compute/connections.py",
    "integrations/compute/channel.py",
    "integrations/compute/transport.py",
    "integrations/compute/tls.py",
    "integrations/compute/journal.py",
    "integrations/compute/projects.py",
    "integrations/compute/job_access.py",
    "integrations/compute/object_part_messages.py",
    "integrations/compute/object_url_messages.py",
    "integrations/compute/telemetry_delivery.py",
    "integrations/preflight/probes.py",
    "integrations/sandbox/confine.py",
    "integrations/sandbox/openshell.py",
    "integrations/sandbox/session.py",
    "integrations/sandbox/session_confine.py",
    "integrations/storage/s3_urls.py",
    "integrations/storage/s3_worker.py",
    "core/contracts/_wire.py",
    "core/contracts/compute_projects.py",
    "core/contracts/images.py",
    "core/contracts/jobs.py",
    "core/contracts/sandboxes.py",
    "core/contracts/worker_channels.py",
    "core/contracts/workers.py",
)
WHAT_TO_DO = """
The source of the worker service has changed: {changed}

1. Does a worker now behave differently, or does it speak differently with the gateway? Then raise
   WORKER_SERVICE_VERSION in khai/core/worker_version.py, for example from v1.0 to v1.1. Do it once for each
   merge request. Every user then has to upgrade their workers, and KHAI tells them so.
   If only comments, texts or the gateway's half of a file changed, keep the version.
2. In both cases, run this in the khai/ folder and commit the file that it writes:
   python tests/integrations/unit/test_worker_version.py
"""


def fingerprints() -> dict[str, str]:
    found = {}
    for pattern in WORKER_SOURCE:
        files = [path for path in sorted(KHAI.glob(pattern)) if path.is_file()]
        assert files, f"{pattern} names no file any more: correct WORKER_SOURCE and khai/AGENTS.md"
        for path in files:
            found[path.relative_to(KHAI).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def test_a_change_of_the_worker_service_comes_with_a_decision_about_its_version():
    record, now = json.loads(RECORD.read_text(encoding="utf-8")), fingerprints()
    known = record["files"]
    changed = sorted(name for name in now.keys() | known.keys() if now.get(name) != known.get(name))
    assert not changed, WHAT_TO_DO.format(changed=", ".join(changed))
    assert record["version"] == WORKER_SERVICE_VERSION, WHAT_TO_DO.format(changed="its version")


def test_the_version_looks_like_v1_0():
    assert re.fullmatch(r"v\d+\.\d+", WORKER_SERVICE_VERSION)


def test_the_rule_for_coding_agents_names_the_same_files():
    rule = (KHAI / "AGENTS.md").read_text(encoding="utf-8").partition("## Worker service version")[2]
    rule = rule.partition("\n## ")[0]
    assert [pattern for pattern in WORKER_SOURCE if f"`{pattern}`" not in rule] == []


if __name__ == "__main__":
    text = json.dumps({"version": WORKER_SERVICE_VERSION, "files": fingerprints()}, indent=2) + "\n"
    RECORD.write_text(text, encoding="utf-8")
    print(f"wrote {RECORD}")
