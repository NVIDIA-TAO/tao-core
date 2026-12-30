# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``failures.py`` of the skill data-gear/review: it counts the failures of a round for the agent that decides
how many rows the round may mine. It is run here as the agent runs it, on files with the fields of the real
ones."""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from khai.harness.workflow.documents import read_yaml

SKILL = Path(__file__).resolve().parents[2] / "skills" / "data-gear/review"
SCRIPT = SKILL / "scripts" / "failures.py"


@pytest.fixture(name="script", scope="module")
def _script():
    """The script as a module."""
    spec = importlib.util.spec_from_file_location("deft_review_failures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def queries(*numbers):
    return [f"q{number}" for number in numbers]


class Round:
    """The files of one round in ``folder``. ``groups``: the failed queries of each group. The router sends
    those in ``generate`` to the image generator, and the others to mining. The files that they name are in
    ``objects/`` by their checksum; ``uri`` says where a reference finds them."""

    def __init__(self, folder, groups, *, generate=(), uri=None):
        self.folder, self.uri = folder, uri or f"file://{folder}/objects"
        (folder / "objects").mkdir()
        failures = [
            {
                "id": f"F-{name}",
                "kind": "attribute.violation",
                "slice": f"accessory={name}",
                "sample_ids": ids,
            }
            for name, ids in groups.items()
        ]
        self.gaps = {
            "sample_count": 20,
            "failures": failures,
            "gap_report": {"sample_count": 20, "bad_sample_count": 10},
            "provenance": {},
        }
        self.routing = {
            "status": "proposed",
            "decisions": [
                {
                    "failure_id": one["id"],
                    "component": {
                        "component_id": "generate.synthetic" if name in generate else "mine.siglip2-pas"
                    },
                    "query_sample_ids": one["sample_ids"],
                }
                for name, one in zip(groups, failures)
            ],
        }
        self.best = {"metrics": {"retrieval_map": 0.7}}

    def names(self, value):
        """A reference to a file with this JSON value."""
        content = json.dumps(value).encode()
        sha256 = hashlib.sha256(content).hexdigest()
        (self.folder / "objects" / sha256).write_bytes(content)
        return {"uri": f"{self.uri}/{sha256}", "sha256": sha256, "schema": "json.v1"}

    def count(self, *more, best=True):
        """What the script prints for these files."""
        files = []
        for name in ("gaps", "routing", "best") if best else ("gaps", "routing"):
            files.append(self.folder / f"{name}.json")
            files[-1].write_text(json.dumps(getattr(self, name)))
        command = [sys.executable, "-I", str(SCRIPT), *map(str, files), *more]
        return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


@pytest.fixture(name="round_")
def _round(tmp_path):
    """The second round of a loop. The failures of two groups overlap, and one group is generated for. The
    folder has a name that an address on the web could not have."""
    groups = {
        "black bag": queries(4, 5, 6, 7),
        "black hat": queries(1, 2, 3, 4, 5),
        "red hat": queries(8),
        "blue bag": queries(9),
        "umbrella": queries(10),
    }
    folder = tmp_path / "run #1 at 50%25"
    folder.mkdir()
    made = Round(folder, groups, generate=("umbrella",))
    earlier = {"round": 1, "failed_queries": 12, "pool_used": 0.0, "queries": 20, "groups": {}}
    ledger = {"rounds": [earlier, {**earlier, "round": 2, "failed_queries": 10, "pool_used": 0.29}]}
    made.gaps["provenance"]["ledger"] = made.names(ledger)
    near = {**dict.fromkeys(queries(1, 2, 3, 4, 5, 6), 1.0), **dict.fromkeys(queries(7, 8), 0.0)}
    scores = [{"sample_id": id, "evaluable": True, "recall_at_5": value} for id, value in near.items()]
    others = [{"sample_id": "q9", "evaluable": False}, {**scores[0], "sample_id": "q11"}]
    made.best["predictions"] = made.names([*scores, *others])
    return made


FOUND = {
    "queries": 20,
    "failed": 10,
    "to_mine": 9,
    "groups": 4,
    "largest_groups": [
        {"name": "accessory=black hat", "failed": 5, "share": 0.56},
        {"name": "accessory=black bag", "failed": 4, "share": 0.44},
        {"name": "accessory=red hat", "failed": 1, "share": 0.11},
    ],
    "largest_share": 0.89,  # 8 of 9 queries, each counted once
    "near_misses": 0.75,  # 6 of the 8 that have a score
    "rounds": [
        {"round": 1, "failed": 12, "pool_used": 0.0},
        {"round": 2, "failed": 10, "pool_used": 0.29},
    ],
    "max_samples": {"4": 500, "8": 500, "12": 500},
}


def test_it_counts_the_failures_that_the_round_mines_for(round_):
    assert round_.count() == FOUND


def test_the_skill_explains_every_field(round_):
    table = re.findall(r"^ *\| (`.+?`) \| ", (SKILL / "SKILL.md").read_text(), re.MULTILINE)
    assert re.findall(r"`(\w+)`", " ".join(table)) == list(round_.count())


def test_what_the_files_do_not_tell_is_null(round_):
    round_.gaps |= {"provenance": {}, "gap_report": None}
    found = round_.count(best=False)
    assert found == {**FOUND, "failed": None, "near_misses": None, "rounds": []}
    round_.best["predictions"]["uri"] = "file:///no/such/file"
    assert round_.count() == found


def test_a_round_that_mines_nothing_needs_no_limit(tmp_path):
    found = Round(tmp_path, {"umbrella": queries(1)}, generate=("umbrella",)).count()
    assert (found["to_mine"], found["groups"], found["largest_groups"]) == (0, 0, [])
    assert (found["largest_share"], found["near_misses"], found["max_samples"]) == (None, None, None)


def test_the_files_of_deft_py_are_found_by_their_checksums(round_):
    """Its references have the paths that its containers see, and its third file can be a keep-best result."""
    for named in (round_.gaps["provenance"]["ledger"], round_.best["predictions"]):
        named["uri"] = f"file:///khai/jobs/cas/{named['sha256']}"
    round_.best = {"accepted": True, "evaluation": round_.best}
    assert round_.count()["near_misses"] is None
    assert round_.count("--objects", str(round_.folder / "objects")) == FOUND


@pytest.mark.parametrize(
    ("failed", "limits"),
    [
        (30, [500, 500, 500]),
        (707, [2800, 5700, 8500]),
        (1234, [4900, 9900, 14_800]),
        (4000, [16_000, 20_000, 20_000]),
    ],
)
def test_the_limits_are_round_numbers_that_the_step_takes(script, failed, limits):
    ids = queries(*range(failed))
    decisions = [
        {"failure_id": id, "component": {"component_id": "mine.m"}, "query_sample_ids": some}
        for id, some in (("F-1", ids), ("F-2", ids[: failed // 2]))
    ]
    found = script.summary({"failures": [{"id": "F-1", "kind": "k"}]}, {"decisions": decisions}, {})
    assert (found["to_mine"], list(found["max_samples"].values())) == (failed, limits)  # each query once
    assert found["largest_groups"][0] == {"name": "k", "failed": failed, "share": 1.0}  # it has no slice


def test_the_script_the_step_card_and_the_table_of_the_skill_agree(script):
    rule = read_yaml((SKILL / "skill.yaml").read_text(), "skill.yaml")["outputs"]["max_samples"]
    assert (script.LEAST, script.MOST) == (rule["min"], rule["max"])
    rows = re.findall(r"^ *\| (\d+) \| ", (SKILL / "SKILL.md").read_text(), re.MULTILINE)
    assert sorted(map(int, rows)) == list(script.ROWS_PER_QUERY)
