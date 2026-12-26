# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the CV suites share: the cleanup of their compute workers (``compute_jobs``), sites that run CV
workflow files (``cv_bench_support``), and the plans on such a site (``cv_gateway_support``)."""

import pytest
from compute_jobs import close_all, close_since, open_count
from container_support import benches
from cv_bench_support import KEYS, CvBench, machine
from cv_gateway_support import CvGateway, GatewayBench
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
def server_keys(monkeypatch):
    """The keys of the site's servers, in the gateway's environment."""
    for name in KEYS:
        monkeypatch.setenv(name, f"the value of {name}")


@pytest.fixture
def cv_site(tmp_path, server_keys):
    """Makes sites that run CV workflow files from start to end, with a made-up model (``CvBench``)."""
    with benches(tmp_path, CvBench, machine) as make:
        yield make


@pytest.fixture
def cv_gateway(tmp_path, server_keys):
    """Makes gateways with CV plans, each on a site of its own (``CvGateway``). ``options`` change the site:
    ``model`` what the made-up model can do, ``clock`` the time; see ``GatewayBench``."""
    with benches(tmp_path, GatewayBench, machine) as make:
        yield lambda *machines, **options: CvGateway(make(*machines, **options))


@pytest.fixture
def desk(tmp_path):
    """A site where requests are planned (``CvDesk``). Its worker has two GPUs."""
    return CvDesk(tmp_path, worker("w1", RTX, RTX))
