# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pack adapter's ``mine`` PackJob (``khai.op.jobs.packs``): the resolved mining params as the policy, the ids
mined before, and the round's analysis when the mine component was given it: the saved gap report, the routed seeds
and the analyzed evaluation's proxy embeddings."""
from pathlib import Path
from types import SimpleNamespace

from khai.core.cv.vocab import Operation
from khai.op.jobs.binding import OperationIO
from khai.op.jobs.packs import PackModelSpec
from khai.op.resolved import Resolved

METHODS = {"methods": {"mining": {"name": "deterministic_v2", "params": {"neighbors_per_query": 5, "max_samples": 9}},
                       "gap_analysis": {"name": "deterministic_v2",
                                        "params": {"gap_fraction": 0.25, "max_gap_queries": 10, "evidence_depth": 20}}}}


def mine_job(report=None, seeds=None, embeddings=None):
    spec = PackModelSpec.__new__(PackModelSpec)
    spec.id, spec.data_format = "siglip2-pas", SimpleNamespace(manifest="annotations.jsonl")
    binding = SimpleNamespace(pack=Path("/packs/siglip2"), config={})
    io = OperationIO(Path("/w"), Path("/w/out"), Path("/w/c.pth"), dataset=Path("/w/proxy"), mining=Path("/w/pool"),
                     exclude=("t1",), resolved=Resolved.of({"options": METHODS}), report=report,
                     seeds=seeds, embeddings=embeddings)
    return spec.job(Operation.MINE, binding, io)


def test_the_mine_job_names_the_saved_gap_report_only_when_given():
    job = mine_job(Path("/w/inputs/report.json"))
    assert job["options"]["policy"] == {"neighbors_per_query": 5, "max_samples": 9}
    assert (job["options"]["exclude"], job["options"]["gap_report"]) == (["t1"], "/w/inputs/report.json")
    assert "gap_report" not in mine_job()["options"]


def test_the_mine_job_names_the_routed_seeds_and_the_proxy_embeddings_only_when_given():
    job = mine_job(Path("/w/inputs/report.json"), ("q2", "q1"), Path("/w/inputs/embeddings.npy"))
    assert (job["options"]["seeds"], job["options"]["proxy_embeddings"]) == (["q2", "q1"], "/w/inputs/embeddings.npy")
    assert {"seeds", "proxy_embeddings"}.isdisjoint(mine_job()["options"])
    assert mine_job(seeds=())["options"]["seeds"] == []  # nothing routed to mining: no seed, not the failing ones
