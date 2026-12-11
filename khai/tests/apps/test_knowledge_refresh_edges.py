# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: khai knowledge refresh / skillbank / stale."""

import io
import json
from pathlib import Path

import pytest
from test_knowledge import QUESTIONS, _knowledge_command, _questions

from khai.apps.cli.main import main
from khai.integrations.knowledge.sources import SourceInput

SKILL_BANK = Path(__file__).parents[1] / "integrations" / "fixtures" / "skillbank"


def refresh(
    tmp_path,
    snapshot,
    generation,
    *sources,
    collections="khai-methods",
    collection="khai-methods",
    extra=(),
    operation=None,
    questions=True,
):
    arguments = [
        "refresh",
        "--collection",
        collection,
        "--snapshot",
        snapshot,
        "--approved-by",
        "qa",
        "--operation-id",
        operation or f"refresh-{snapshot}",
        "--expected-generation",
        str(generation),
    ]
    if questions:
        arguments += ["--questions", str(_questions(tmp_path, QUESTIONS[:2]))]
    for source in sources:
        arguments += ["--from", source]
    return _knowledge_command(tmp_path, collections, *arguments, *extra)


def head(tmp_path, collection="khai-methods"):
    return _knowledge_command(tmp_path, collection, "head", "--collection", collection)[1]


def test_no_evaluation_publishes_a_collection_no_question_covers(tmp_path):
    code, result, error = refresh(
        tmp_path,
        "t1",
        0,
        f"skillbank:{SKILL_BANK}@7.3.1",
        collections="tao-models",
        collection="tao-models",
        extra=("--no-evaluation",),
    )
    assert code == 0, error
    assert result["published"] is True and result["evaluation"] == {"staged": None, "current": None}
    assert head(tmp_path, "tao-models")["current_snapshot"] == "t1"


def test_a_published_refresh_is_reported_when_its_telemetry_cannot_be_saved(tmp_path, monkeypatch):
    """QA: the telemetry store timed out on close after the snapshot was published; the command printed
    an error and exited 1 although `head` showed the new snapshot."""
    from khai.core.errors import ProviderError
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    async def close(self):
        raise ProviderError("telemetry_unavailable", "Telemetry did not answer in time")

    monkeypatch.setattr(SQLiteTelemetryStore, "close", close)
    code, result, error = refresh(
        tmp_path,
        "t1",
        0,
        f"skillbank:{SKILL_BANK}@7.3.1",
        collections="tao-models",
        collection="tao-models",
        extra=("--no-evaluation",),
    )
    assert code == 0, error
    assert result["published"] is True
    assert result["telemetry"] == "not saved: telemetry_unavailable: Telemetry did not answer in time"


def test_without_no_evaluation_an_uncovered_collection_stays_staged_with_the_reason(tmp_path):
    code, result, _ = refresh(
        tmp_path, "t1", 0, f"skillbank:{SKILL_BANK}@7.3.1", collections="tao-models", collection="tao-models"
    )
    assert code == 1 and result["published"] is False and "--no-evaluation" in result["reason"]
    assert head(tmp_path, "tao-models")["current_snapshot"] is None


def test_duplicate_source_ids_across_from_are_refused_before_staging(tmp_path):
    code, result, error = refresh(tmp_path, "r1", 0, "khai", "khai")
    assert code != 0 and "duplicate_knowledge_source" in error + json.dumps(result), error
    assert head(tmp_path)["current_snapshot"] is None


def test_the_same_docs_directory_twice_is_a_duplicate(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nastra_attribute max_calls notes.\n")
    code, _, error = refresh(tmp_path, "r1", 0, f"docs:{docs}", f"docs:{docs}")
    assert code != 0 and "duplicate" in error.lower(), error


def test_a_rerun_with_the_same_operation_id_returns_the_same_receipt(tmp_path):
    code, first, error = refresh(tmp_path, "r1", 0, "khai")
    assert code == 0, error
    code, second, error = refresh(tmp_path, "r1", 0, "khai")
    assert code == 0, error
    assert second["published"] is True
    assert second["receipt"]["head"] == first["receipt"]["head"]


def test_equal_quality_to_the_current_snapshot_publishes(tmp_path):
    assert refresh(tmp_path, "r1", 0, "khai")[0] == 0
    code, result, error = refresh(tmp_path, "r2", 1, "khai")
    assert code == 0, error
    assert (
        result["evaluation"]["current"]["mean_recall_at_k"]
        == result["evaluation"]["staged"]["mean_recall_at_k"]
    )
    assert head(tmp_path)["current_snapshot"] == "r2"


def test_a_stale_expected_generation_fails_after_evaluation_and_keeps_the_head(tmp_path):
    assert refresh(tmp_path, "r1", 0, "khai")[0] == 0
    code, _, error = refresh(tmp_path, "r2", 0, "khai")
    assert code != 0 and error
    assert head(tmp_path)["current_snapshot"] == "r1"


def test_an_hf_source_reaches_the_snapshot(tmp_path, monkeypatch):
    card = b"---\ntitle: org/m\nsource_url: https://huggingface.co/org/m/blob/abc/README.md\n---\n# org/m\n\nastra_attribute max_calls.\n"

    async def fake(spec, **_):
        assert spec == "org/m@main"
        return SourceInput(source_id="hf:org/m", source_version="a" * 40, name="README.md", data=card)

    monkeypatch.setattr("khai.integrations.knowledge.remote_sources.fetch_hf_model_card", fake)
    code, result, error = refresh(tmp_path, "h1", 0, "hf:org/m@main", extra=("--no-evaluation",))
    assert code == 0, error
    assert result["staged"]["source_count"] == 1


def test_a_skillbank_path_with_an_at_sign_is_split_on_the_last_one(tmp_path):
    import shutil

    copy = tmp_path / "team@site" / "bank"
    shutil.copytree(SKILL_BANK, copy)
    code, result, error = refresh(
        tmp_path,
        "t1",
        0,
        f"skillbank:{copy}@7.3.1",
        collections="tao-models",
        collection="tao-models",
        extra=("--no-evaluation",),
    )
    assert code == 0, error


def test_an_empty_docs_directory_is_a_clear_refusal(tmp_path):
    (tmp_path / "empty").mkdir()
    code, _, error = refresh(tmp_path, "r1", 0, f"docs:{tmp_path / 'empty'}")
    assert code != 0 and error


@pytest.mark.parametrize("extra", [("--limit", "0"), ("--limit", "101"), ("--min-similarity", "2")])
def test_out_of_range_evaluation_settings_are_refused_before_staging(tmp_path, extra):
    """evaluate validates --limit (1..100); refresh should too, before it stages a snapshot."""
    code, result, error = refresh(tmp_path, "r1", 0, "khai", extra=extra)
    assert code != 0 and result is None, (result, error)


def local(*args):
    out, err = io.StringIO(), io.StringIO()
    code = main(["knowledge", *args], environment={"KHAI_ENV_FILE": "/absent.env"}, stdout=out, stderr=err)
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


@pytest.mark.parametrize("as_of", ["2026-13-01", "yesterday", "", "2026/12/01"])
def test_stale_refuses_an_invalid_as_of(as_of):
    code, result, error = local("stale", "--as-of", as_of)
    if as_of == "":
        # an empty --as-of falls back to today (falsy); accepted
        assert code in (0, 3) and result is not None
    else:
        # exit 1 is an invocation error; stale entries found exit 3 (STALE_EXIT)
        assert code == 1 and result is None and "ISO" in error, (code, error)


def test_the_stale_help_names_the_exit_code_it_returns():
    import argparse

    from khai.apps.cli.knowledge import STALE_EXIT, add_commands

    groups = argparse.ArgumentParser().add_subparsers()
    add_commands(groups)
    knowledge = next(iter(groups.choices.values()))
    commands = next(a for a in knowledge._actions if isinstance(a, argparse._SubParsersAction))
    stale = next(action for action in commands._choices_actions if action.dest == "stale")
    assert f"exit {STALE_EXIT} when any" in stale.help


def test_stale_refuses_negative_days():
    code, _, error = local("stale", "--days", "-1")
    assert code == 1 and "negative" in error


def test_stale_with_a_site_includes_its_registry_layer(tmp_path):
    import yaml

    layer = tmp_path / "knowledge"
    layer.mkdir()
    (layer / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "deploy_support": [
                    {
                        "id": "qa_site_old_fact",
                        "model": "m",
                        "runtime": "trt",
                        "precision": "fp16",
                        "platform": "any GPU",
                        "supported": True,
                        "source": {"kind": "experiment", "ref": "notes"},
                        "verified_at": "2020-01-01",
                        "verified_by": "qa",
                    }
                ],
            }
        )
    )
    site = _site(tmp_path, layer)
    code, result, error = local("stale", "--site", str(site), "--as-of", "2026-12-09", "--days", "365")
    assert code == 3, error  # stale entries found (1 is an invocation error)
    assert any(item["id"] == "qa_site_old_fact" and item["layer"] == "site" for item in result["stale"])


def test_stale_with_a_missing_site_is_refused(tmp_path):
    code, result, error = local("stale", "--site", str(tmp_path / "nope.json"))
    assert code == 1 and result is None and error


def _site(tmp_path, layer):
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"knowledge": {"registry_dir": layer.name}}))
    return site


def test_skillbank_command_without_cards_out_writes_only_the_registry(tmp_path):
    code, result, error = local(
        "skillbank", "--path", str(SKILL_BANK), "--ref", "7.3.1", "--registry-out", str(tmp_path / "reg")
    )
    assert code == 0, error
    assert sorted(path.name for path in (tmp_path / "reg").iterdir()) == ["tao-skill-bank.yaml"]
    assert result["collections"]["tao-models"] == 2


def test_skillbank_command_on_a_non_bank_is_a_clear_refusal(tmp_path):
    code, _, error = local(
        "skillbank", "--path", str(tmp_path), "--ref", "x", "--registry-out", str(tmp_path / "r")
    )
    assert code == 1 and "tao-skill-bank" in error
