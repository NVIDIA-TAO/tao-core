# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A server that is named by a loopback URL: which URLs are, what a container on a worker reaches instead, and
the warning of a proposal whose workers cannot reach it."""

from unittest import mock

import pytest
from harness_support import site, task

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.harness.cv.task import LOOPBACK_VLM, PlanCompiler
from khai.harness.workflow.services import container_url, loopback_url

KEY = "KHAI_DEFT_API_KEY"


@pytest.mark.parametrize(
    "url,loopback",
    [
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://10.63.177.208:8000/v1", False),
        ("https://inference-api.nvidia.com/v1", False),
    ],
)
def test_a_url_naming_the_machine_itself_is_loopback(url, loopback):
    assert loopback_url(url) is loopback


@pytest.mark.parametrize(
    "url,reached",
    [
        ("http://localhost:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://127.0.0.1:8000/v1/", "http://host.docker.internal:8000/v1/"),
        ("https://[::1]/v1?x=1", "https://host.docker.internal/v1?x=1"),
        ("http://10.63.177.208:8000/v1", "http://10.63.177.208:8000/v1"),
        ("https://inference-api.nvidia.com/v1", "https://inference-api.nvidia.com/v1"),
    ],
)
def test_a_loopback_url_is_sent_as_the_host_a_container_reaches(url, reached):
    assert container_url(url) == reached


# --- the proposal


HERE = "a" * 64


def worker(worker_id, machine_id):
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id="i",
        scope=AccessScope(user_id="u", workspace_id="w"),
        target_id=worker_id,
        gpus=(GpuInfo(index=0, name="NVIDIA A100"),),
        machine_id=machine_id,
    )


def loopback_warnings(workers):
    context = site()
    context.vlm_endpoint = {"model": "qwen", "base_url": "http://localhost:8000/v1", "api_key_env": KEY}
    with mock.patch("khai.harness.cv.task.machine_identity", return_value=HERE):
        draft = PlanCompiler(context, workers=lambda: workers).draft(
            task(methods={"gap_analysis": {"name": "astra_attribute"}})
        )
    return [item for item in draft["summary"].get("warnings", []) if item["code"] == LOOPBACK_VLM]


def test_a_localhost_vlm_needs_no_warning_when_every_worker_is_on_the_gateways_machine():
    assert loopback_warnings([worker("w1", HERE)]) == []


def test_a_localhost_vlm_warns_naming_the_workers_on_other_machines():
    (warning,) = loopback_warnings([worker("w1", HERE), worker("w2", "b" * 64), worker("w3", None)])
    assert "workers w2, w3 are not on the gateway's machine" in warning["message"]


@pytest.mark.parametrize("name", ["astra_attribute", "astra_discover"])
def test_a_proposal_whose_gap_analysis_vlm_is_localhost_warns_before_approval(name):
    context = site()
    context.vlm_endpoint = {"model": "qwen", "base_url": "http://localhost:8000/v1", "api_key_env": KEY}
    warnings = PlanCompiler(context).draft(task(methods={"gap_analysis": {"name": name}}))["summary"].get(
        "warnings", []
    )

    (warning,) = [item for item in warnings if item["code"] == LOOPBACK_VLM]
    assert warning["details"] == {"base_url": "http://localhost:8000/v1"}
    assert "cannot be reached from the gear containers" in warning["message"]
    assert "did not say which machine it is on" in warning["message"]  # no worker known

    context.vlm_endpoint = {**context.vlm_endpoint, "base_url": "http://10.63.177.208:8000/v1"}
    warnings = PlanCompiler(context).draft(task(methods={"gap_analysis": {"name": name}}))["summary"].get(
        "warnings", []
    )
    assert LOOPBACK_VLM not in [item["code"] for item in warnings]
