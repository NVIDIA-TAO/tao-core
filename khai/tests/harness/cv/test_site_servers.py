# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Servers that a site has added for its own steps (``servers`` in the site file)."""

import pytest
from cv_gateway_support import site_config
from pipeline_support import CARDS, READ, SCORE

from khai.harness.cv.methods import site_servers
from khai.harness.cv.site import site_context

LABELS = {"base_url": "https://models.example/v1/", "model": "label-7b", "api_key_env": "LABEL_KEY"}
CALLS = "requirements: {network: [label_model], secrets: [label_model]}\n"


def test_a_site_file_names_servers_beside_those_of_khai(tmp_path):
    config = site_config(
        tmp_path, servers={"label_model": LABELS, "open": {"base_url": "http://10.0.0.7:8000"}}
    )
    assert config.server_keys == {"LABEL_KEY"}
    vision = {"model": "eye", "base_url": "https://eye.example", "api_key_env": "EYE_KEY"}
    found = site_servers(site_context(None, vlm_endpoint=vision, servers=config.servers))
    assert sorted(found) == ["label_model", "open", "vision_model"]
    label = found["label_model"]
    assert (label.url, label.model, label.key) == ("https://models.example/v1", "label-7b", "LABEL_KEY")
    assert (found["open"].model, found["open"].key) == (None, None)


@pytest.mark.parametrize("keys", [("LABEL_KEY",), ()])
def test_a_step_of_the_site_calls_its_server(sign_gateway, monkeypatch, keys):
    """Its program gets the address, and the key when the gateway may give it out."""
    monkeypatch.setenv("LABEL_KEY", "the value of LABEL_KEY")
    files = {"sign_score": CARDS[SCORE] + CALLS}
    gateway = sign_gateway(files=files, own_servers={"label_model": LABELS}, keys=keys)
    plan_id = gateway.start()
    [(_, told)] = gateway.told(plan_id)
    assert "score calls label_model" in told
    assert gateway.finish(plan_id)["status"] == "completed"
    given = [one["secrets"] for one in gateway.site.docker().programs.values() if one["secrets"]]
    assert given == [{name: f"the value of {name}"} for name in keys]


def test_a_card_that_calls_an_unknown_server_makes_the_pipeline_useless(sign_gateway):
    gateway = sign_gateway(
        files={"sign_read": CARDS[READ].replace("{gpu: 1}", "{gpu: 1, network: [labels]}")}
    )
    [row] = gateway.plans.requests().catalog()["planning"]["pipelines"]
    assert any("this site has no server labels" in reason for reason in row["why_not"])
