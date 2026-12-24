# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the CV suites share: the cleanup of their compute workers (``compute_jobs``), sites that run CV
workflow files (``cv_bench_support``), and the plans on such a site (``cv_gateway_support``)."""

import pytest
from compute_jobs import close_all, close_since, open_count
from container_support import benches
from cv_bench_support import KEYS, CvBench, machine
from cv_gateway_support import CvGateway
from cv_request_support import CvDesk
from workflow_support import RTX, worker


@pytest.fixture(autouse=True)
def _close_compute_jobs():
    """Cancel the Projects and stop the workers a test started (a class's shared one at session end)."""
    count = open_count()
    yield
    close_since(count)


@pytest.fixture(autouse=True, scope="session")
def _close_every_compute_job():
    yield
    close_all()


@pytest.fixture
def cv_site(tmp_path, monkeypatch):
    """Makes sites that run CV workflow files from start to end, with a made-up model (``CvBench``)."""
    for name in KEYS:
        monkeypatch.setenv(name, f"the value of {name}")
    with benches(tmp_path, CvBench, machine) as make:
        yield make


@pytest.fixture
def cv_gateway(cv_site):
    """Makes gateways with CV plans on a site of their own (``CvGateway``). ``model`` changes what the
    made-up model can do, ``machines`` the workers, ``clock`` the time; everything else changes the
    gateway."""

    def make(*machines, model=None, clock=None, **options):
        site = {"clock": clock} if clock else {}
        return CvGateway(cv_site(*machines, model=model, **site), **options)

    return make


@pytest.fixture
def desk(tmp_path):
    """A site where requests are planned (``CvDesk``). Its worker has two GPUs."""
    return CvDesk(tmp_path, worker("w1", RTX, RTX))
