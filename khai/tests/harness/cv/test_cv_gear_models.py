# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gear session's model files (``cv/gear_models.py``): the catalog's sources prepared before staging."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from khai.core.cv.container import JobState
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import ProviderError, ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.gear_models import prepare_models
from khai.harness.cv.loop.session import GearExecution
from khai.harness.cv.planner.feasibility import teacher_issues
from khai.harness.cv.registries.bindings import (
    BindingCatalog,
    catalog_bindings,
    starting_checkpoint,
)
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.runner.job_client import OPERATIONS_DIR, job_id
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.sessions import driver
from khai.harness.cv.sessions.sessions import GearSessions, _preparation_phase
from khai.harness.cv.site.site import ExecutionSite
from khai.harness.cv.stores import Stores
from khai.integrations.model_sources.base import Release, ReleaseFile
from khai.integrations.model_sources.ngc import NgcSource
from khai.integrations.model_sources.store import ModelFiles

VARIANT = "fixture-so400m-256"
WEIGHTS = f"hf://google/{VARIANT}@main"
CHECKPOINT = "ngc://nvidia/tao/fixture_teacher:trainable_v1"
CHECKPOINT_BYTES = b"pas teacher weights"
STORE_ROOTS = {"data": "datasets", "models": "models"}
STORED = {"binding": "pas", "config": {}, "checkpoint": {"sha256": "a" * 64}}


class Source:
    """In-memory releases by URI."""

    def __init__(self, releases):
        self.releases, self.fetched = releases, []

    def resolve(self, uri):
        files = self.releases[uri]
        return Release(uri, "pinned", tuple(ReleaseFile(name, len(data)) for name, data in files.items()))

    def fetch(self, release, file, destination, progress):
        self.fetched.append((release.uri, file.path))
        destination.write_bytes(self.releases[release.uri][file.path])
        progress(destination.stat().st_size)


def site(tmp_path, variant=VARIANT, stores=True, snapshot=None):
    """The teacher ``pas``: the catalog's ``retrieval-teacher`` with ``variant`` (and ``snapshot``) in its
    configuration, as a revision overrides it, and, with ``stores``, local stores under ``tmp_path``."""
    model = {"variant": variant, **({"snapshot": snapshot} if snapshot else {})}
    defaults = load_cv_defaults()
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    binding = {"id": "pas", "model": "retrieval-teacher", "config": {"model": model}}
    roots = {name: {"backend": "local", "root": root} for name, root in STORE_ROOTS.items()}
    return CvContext(
        BindingCatalog(models, [binding], defaults=defaults),
        defaults=defaults,
        stores=Stores.load(roots, tmp_path) if stores else None,
    )


def store(context, sources):
    """The site's models store over in-memory ``sources`` by scheme."""
    return ModelFiles(context.stores.models, sources)


def teacher_codes(context):
    request = {"task": [context.host("pas").binding.profile], "workflow": "deft_mining"}
    return [issue["code"] for issue in teacher_issues(context, "pas", request)]


def quiet(*args):
    pass


def test_the_catalog_gives_the_teacher_its_starting_checkpoint_source(tmp_path):
    context = site(tmp_path)
    assert starting_checkpoint(context.host("pas")) == {"source": CHECKPOINT}
    assert "invalid_checkpoint" not in teacher_codes(context)


def test_a_variant_without_a_weight_source_is_refused_at_draft_time(tmp_path):
    assert "model_source_missing" in teacher_codes(site(tmp_path, variant="fixture-g-384"))


def test_preparing_downloads_the_weights_and_copies_the_checkpoint_into_the_artifact_store(tmp_path):
    context = site(tmp_path)
    providers = WorkspaceProviders(tmp_path / "runner", defaults=context.defaults)
    source = Source(
        {
            WEIGHTS: {"config.json": b"{}", "model.safetensors": b"w" * 8},
            CHECKPOINT: {"model.pth": CHECKPOINT_BYTES},
        }
    )
    by_scheme = {"hf": source, "ngc": source}
    job = {"binding": "pas", "config": {"train": {"num_gpus": 1}}, "checkpoint": {"source": CHECKPOINT}}
    seen = []

    prepared_job, prepared = prepare_models(
        context, store(context, by_scheme), providers, job, lambda uri, done, total: seen.append(uri)
    )

    weights = tmp_path / "models" / "hf" / "google" / VARIANT / "pinned"
    assert prepared_job["config"] == {"train": {"num_gpus": 1}, "model": {"snapshot": str(weights)}}
    checkpoint = prepared_job["checkpoint"]
    assert checkpoint["sha256"] == hashlib.sha256(CHECKPOINT_BYTES).hexdigest()
    assert checkpoint["schema"] == "model-checkpoint"
    assert providers.artifacts.path(checkpoint).read_bytes() == CHECKPOINT_BYTES
    assert prepared["checkpoint"] == checkpoint
    assert sorted(prepared["models"]) == sorted([CHECKPOINT, WEIGHTS])
    assert set(seen) == {WEIGHTS, CHECKPOINT}

    prepare_models(context, store(context, by_scheme), providers, job, quiet)
    assert len(source.fetched) == 3  # the second preparation found every release in the store


def test_a_checkpoint_beside_its_training_spec_is_the_releases_pth_file(tmp_path):
    """An NGC version holds its training spec (``experiment.yaml``) beside the checkpoint. The catalog
    names no file, so the checkpoint is the release's only ``.pth`` file."""
    context = site(tmp_path)
    providers = WorkspaceProviders(tmp_path / "runner", defaults=context.defaults)
    source = Source(
        {
            WEIGHTS: {"config.json": b"{}"},
            CHECKPOINT: {"experiment.yaml": b"model_name: clip", "siglip_v2.pth": CHECKPOINT_BYTES},
        }
    )
    job = {"binding": "pas", "config": {}, "checkpoint": {"source": CHECKPOINT}}
    models = store(context, {"hf": source, "ngc": source})

    _, prepared = prepare_models(context, models, providers, job, quiet)

    assert providers.artifacts.path(prepared["checkpoint"]).read_bytes() == CHECKPOINT_BYTES


def test_a_teacher_checkpoint_from_ngc_without_its_key_fails_before_it_is_downloaded(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("NGC_API_KEY", raising=False)  # onboarding skipped it
    context = site(tmp_path)
    providers = WorkspaceProviders(tmp_path / "runner", defaults=context.defaults)
    weights = Source({WEIGHTS: {"config.json": b"{}"}})  # public Hugging Face weights need no token
    sources = {"hf": weights, "ngc": NgcSource()}  # the gateway's NGC source, its key in NGC_API_KEY
    job = {"binding": "pas", "config": {}, "checkpoint": {"source": CHECKPOINT}}

    with pytest.raises(ProviderError) as raised:
        prepare_models(context, store(context, sources), providers, job, quiet)

    # The gear session fails with this code and message (GearSessions records both).
    assert raised.value.code == "source_key_missing"
    message = f"Downloading {CHECKPOINT} needs an NGC API key. Set NGC_API_KEY with /ngc_api"
    assert raised.value.message.startswith(message)
    assert weights.fetched == [(WEIGHTS, "config.json")]
    assert not (tmp_path / "models" / "ngc").exists()  # nothing of the checkpoint was written


def test_a_job_that_needs_model_files_fails_without_stores_or_providers(tmp_path):
    context = site(tmp_path, stores=False)
    providers = WorkspaceProviders(tmp_path / "runner", defaults=context.defaults)
    job = {"binding": "pas", "config": {}, "checkpoint": {"source": CHECKPOINT}}
    with pytest.raises(ValidationError) as raised:
        prepare_models(context, None, providers, job, quiet)
    assert raised.value.code == "model_source_missing"


def test_the_session_reports_the_download_before_staging():
    assert _preparation_phase({}) == "preparing the model files"
    preparing = {"preparing": {"uri": CHECKPOINT, "bytes": 2_100_000_000, "total": 4_900_000_000}}
    assert _preparation_phase(preparing) == f"downloading {CHECKPOINT} (2.1 / 4.9 GB)"
    assert _preparation_phase({**preparing, "prepared": {}}) == "staging the data"


def test_the_variant_the_session_runs_is_the_one_downloaded(tmp_path):
    context = site(tmp_path)
    providers = WorkspaceProviders(tmp_path / "runner", defaults=context.defaults)
    other = "fixture-base-224"
    source = Source({f"hf://google/{other}@main": {"config.json": b"{}"}})
    job = {"binding": "pas", "config": {"model": {"variant": other}}, "checkpoint": {"sha256": "a" * 64}}
    prepared_job, prepared = prepare_models(context, store(context, {"hf": source}), providers, job, quiet)
    assert list(prepared["models"]) == [f"hf://google/{other}@main"]
    assert prepared_job["config"]["model"]["variant"] == other


def test_a_snapshot_the_site_already_names_is_kept_and_nothing_downloaded(tmp_path):
    context = site(tmp_path, snapshot="/srv/stores/models/own-teacher")
    assert prepare_models(context, store(context, {}), None, STORED, quiet) == (STORED, {})


def test_a_site_without_stores_downloads_no_weights_and_refuses_a_checkpoint_source(tmp_path):
    context = site(tmp_path, stores=False)
    assert prepare_models(context, None, None, STORED, quiet) == (STORED, {})
    assert teacher_codes(context) == ["model_source_missing"]


def test_a_failed_session_keeps_its_error_details_and_its_evidence_lists_the_release(tmp_path, monkeypatch):
    """The session record keeps the error's details (the release's files, what fixes it); its status
    passes them on, and its evidence lists the release from the models store without asking a source."""
    context = site(tmp_path)
    source = Source({CHECKPOINT: {"best.pth": b"1", "last.pth": b"2", "experiment.yaml": b"spec"}})
    models = store(context, {"ngc": source})
    sessions = GearSessions(
        ExecutionSite(context, tmp_path / "gears", model_store=models), "data_gear"
    )
    preparing = {"uri": CHECKPOINT, "bytes": 6, "total": 6}
    sessions._save("j1", {"job": {"plan_id": "p"}, "state": "running", "preparing": preparing})
    monkeypatch.setattr(
        sessions, "_run", lambda job_id, record: models.ensure(CHECKPOINT, quiet).file(None)
    )

    # two .pth files and no file named: model_source_missing (advanced directly: _drive is a thread)
    driver.advance(sessions._records, sessions._site, "j1", sessions._run)

    status = sessions.status("j1")
    assert (status.state, status.error_code) == (JobState.FAILED, "model_source_missing")
    assert sorted(status.error_details["files"]) == ["best.pth", "experiment.yaml", "last.pth"]
    assert "sources.checkpoint.file" in status.error_details["remediation"]
    fetched = len(source.fetched)
    evidence = sessions.evidence("j1")
    assert (evidence["state"], evidence["error_details"], evidence["preparing"]) == (
        "failed",
        status.error_details,
        preparing,
    )
    assert evidence["phase"] == f"downloading {CHECKPOINT} (0.0 / 0.0 GB)"
    (release,) = evidence["models"]
    facts = (release["uri"], release["held"], release["pinned"], release["file_count"])
    assert facts == (CHECKPOINT, True, "pinned", 3)
    assert {entry["path"]: entry["size"] for entry in release["files"]} == {
        "best.pth": 1,
        "last.pth": 1,
        "experiment.yaml": 4,
    }
    assert len(source.fetched) == fetched  # the evidence asked no source
    assert sessions.evidence("unknown") is None
    # A session that found its checkpoint in the store saved no download: its job's source names it.
    job = {"plan_id": "p", "checkpoint": {"source": CHECKPOINT}}
    sessions._save("j2", {"job": job, "state": "failed", "error": "older record, no details"})
    (needed,) = sessions.evidence("j2")["models"]
    assert (needed["uri"], needed["held"], needed["file_count"]) == (CHECKPOINT, True, 3)


def test_a_failed_steps_evidence_has_its_jobs_result_log_progress_and_journal_record(
    tmp_path, monkeypatch
):
    """A failed step's latest Job comes with what this host keeps of it: its result.json error, the end
    of its operation.log, its last progress line and the compute journal's record (no worker asked)."""

    class Journal:  # the compute backend's read of its journal file
        def job_records(self, plan_id):
            return [{"job_id": job, "state": "failed", "exit_code": 137}] if plan_id == "p" else []

    execution = GearExecution({"pytorch": "cv@sha256:" + "a" * 64}, "pytorch", root=tmp_path / "compute")
    gear_site = ExecutionSite(site(tmp_path), tmp_path / "gears", Journal(), execution)
    sessions = GearSessions(gear_site, "data_gear")
    request = {"plan_id": "p", "project_id": "r1", "step_id": "i1_select", "idempotency_key": "k" * 40}
    job = job_id(request)
    operations = gear_site.providers.work / "run-1" / OPERATIONS_DIR
    operations.mkdir(parents=True)
    (operations / "a.json").write_text(json.dumps({"request": request, "submitted_at": 2.0}))
    other = {**request, "step_id": "i1_gap", "idempotency_key": "g" * 40}  # another step's Job
    (operations / "b.json").write_text(json.dumps({"request": other, "submitted_at": 1.0}))
    folder = gear_site.folder(request)
    (folder / "outputs").mkdir(parents=True)
    failure = {
        "status": "failed",
        "error": {"code": "operation_failed", "message": "HTTP 400: token=abc12345"},
    }
    (folder / "outputs" / "result.json").write_text(json.dumps(failure))
    (folder / "outputs" / "operation.log").write_text(
        "".join(f"line {number}\n" for number in range(1, 41))
    )
    (folder / "progress.jsonl").write_text(
        '{"phase": "mine", "step": 1}\n{"phase": "mine", "step": 2}\n'
    )
    failed = {
        "status": "failed",
        "attempt": 0,
        "error_detail": {"message": "HTTP 400", "error_code": "op_failed"},
    }
    run = {
        "id": "run-1",
        "status": "needs_recovery",
        "steps": {"i1_gap": {"status": "succeeded"}, "i1_select": failed},
    }
    sessions._save("j1", {"job": {"plan_id": "p"}, "state": "failed", "run_id": "run-1", "spec": {}})
    monkeypatch.setattr(sessions, "_run_of", lambda record: run)

    (step,) = sessions.evidence("j1")["failed_steps"]
    (found,) = step["jobs"]

    assert (step["step"], step["error_code"], found["job_id"]) == ("i1_select", "op_failed", job)
    assert found["folder"] == str(folder)
    assert found["result"]["error"]["code"] == "operation_failed"
    assert "abc12345" not in json.dumps(found)  # secrets masked
    assert found["output"] == [f"line {number}" for number in range(11, 41)]  # its last lines
    assert found["progress"] == {"phase": "mine", "step": 2}
    assert (found["journal"]["state"], found["journal"]["exit_code"]) == ("failed", 137)
    # A site that runs no Jobs has no Job evidence.
    plain = GearSessions(ExecutionSite(site(tmp_path), tmp_path / "plain", compute=None), "a_gear")
    plain._save("j1", {"job": {"plan_id": "p"}, "state": "failed", "run_id": "run-1", "spec": {}})
    monkeypatch.setattr(plain, "_run_of", lambda record: run)
    assert plain.evidence("j1")["failed_steps"][0]["jobs"] == []


def test_a_cancel_survives_the_drivers_record_saves(tmp_path):
    sessions = GearSessions(ExecutionSite(site(tmp_path), tmp_path / "gears", compute=None), "a_gear")
    sessions._save("j1", {"job": {}, "state": "running"})
    sessions.cancel("j1")  # the user's cancel, from another thread
    sessions._save("j1", {"job": {}, "state": "running", "preparing": {"uri": WEIGHTS}})  # the driver
    assert sessions._records.cancel_control("j1").requested()


def test_changing_a_catalog_source_keeps_the_binding_identity(tmp_path):
    binding = site(tmp_path).host("pas").binding
    sources = {**binding.spec.sources, "checkpoint": {"source": "ngc://org/m:v9"}}
    assert replace(binding, spec=replace(binding.spec, sources=sources)).fingerprint == binding.fingerprint
    renamed = {**binding.spec.manifest, "title": "another model"}
    assert replace(binding, spec=replace(binding.spec, manifest=renamed)).fingerprint != binding.fingerprint


def catalog_hosts():
    """Every model of the catalog, bound with its default configuration."""
    defaults = load_cv_defaults()
    models = ModelRegistry(catalog_specs(), defaults=defaults)
    context = CvContext(
        BindingCatalog(models, catalog_bindings(models), defaults=defaults), defaults=defaults
    )
    return [context.host(model).binding for model in sorted(models.ids())]


@pytest.mark.parametrize("binding", catalog_hosts(), ids=lambda binding: binding.model)
def test_a_runtime_setting_is_in_the_configuration_and_changing_it_keeps_the_binding_identity(binding):
    """Every ``runtime_config`` path a model declares names a setting of its configuration, and a changed
    value keeps the binding's identity (a run stays the same run); any other change does not."""
    for path in binding.spec.manifest.get("runtime_config") or ():
        *parents, leaf = path.split(".")
        changed = deepcopy(binding.config)
        node = changed
        for key in parents:
            node = node[key]
        assert leaf in node, path
        node[leaf] = node[leaf] + 1
        assert replace(binding, config=changed).fingerprint == binding.fingerprint, path
    assert replace(binding, config={**binding.config, "added": 1}).fingerprint != binding.fingerprint
