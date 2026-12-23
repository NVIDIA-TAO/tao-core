# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A code bundle in a Job: checked against its digest, its modules served from memory, run without
network, and a pack-slot override refused unless it subclasses the slot's base."""

import json
import os

import pytest

from khai.core.cv.container import IMAGE_DIGEST_ENV
from khai.core.cv.schema.code import (
    CODE_CANDIDATE_FAILED,
    ApprovalLevel,
    CodeBundle,
    CodeResources,
    approval_level,
    bundle_digest,
    bundle_references,
    execution_identity,
    execution_key,
)
from khai.core.cv.validation import canonical_json
from khai.core.errors import ValidationError
from khai.op.code import (
    OVERRIDE_REFUSED,
    _published_files,
    applied_overrides,
    load_bundle,
    resolve_override,
    run_code,
)
from khai.op.jobs import JobArtifacts


class Base:
    """A pack slot's base class."""


def bundle(files, entry, purpose="analysis"):
    return {"schema": "khai.code-bundle.v1", "files": files, "entry": entry, "purpose": purpose,
            "lineage": {"author": "agent", "reason": "test"}}


def staged(tmp_path, document):
    """The bundle as a Job's input: ``inputs/<sha256>`` of its canonical JSON; its reference."""
    inputs = tmp_path / "inputs"
    inputs.mkdir(exist_ok=True)
    sha256 = bundle_digest(document)
    (inputs / sha256).write_text(canonical_json(document))
    return inputs, {"uri": (inputs / sha256).as_uri(), "sha256": sha256, "schema": "khai.code-bundle.v1"}


def test_the_bundle_runs_from_memory_on_the_inputs_it_was_given(tmp_path):
    source = (
        "from .helper import double\n\n\nclass Stats:\n    def run(self, inputs, outputs):\n"
        "        (outputs / 'n.txt').write_text(str(double(len(inputs))))\n"
        "        return {'names': sorted(inputs)}\n"
    )
    document = bundle({"pkg/stats.py": source, "pkg/helper.py": "def double(n):\n    return 2 * n\n"}, "pkg.stats:Stats")
    inputs, reference = staged(tmp_path, document)
    artifacts = JobArtifacts(inputs, tmp_path / "out")
    data = artifacts.put_json({"rows": 1})
    (inputs / data["sha256"]).write_bytes((tmp_path / "out" / "objects" / data["sha256"]).read_bytes())
    result = run_code({"request": {"bundle": reference, "input": {"a": data}}}, artifacts, inputs, tmp_path / "files")
    assert {key: result[key] for key in ("schema_version", "bundle", "purpose", "summary")} == {
        "schema_version": 1, "bundle": reference["sha256"], "purpose": "analysis",
        "summary": {"names": ["input.a"]},
    }
    # every output file is a verified artifact reference by its relative name — read back byte-exact
    assert set(result["files"]) == {"n.txt"}
    assert artifacts.path(result["files"]["n.txt"]).read_text() == "2"
    # the workspace manifest (khai.code-files.v1) records the run and its files
    manifest = artifacts.read_json(result["workspace"])
    assert manifest["schema"] == "khai.code-files.v1"
    assert manifest["bundle"] == reference["sha256"] and manifest["files"] == result["files"]
    # the execution identity: the source digest and the canonical key of what ran
    assert manifest["execution"] == result["execution"]
    assert result["execution"]["source_sha256"] and result["execution"]["execution_key"]
    assert (tmp_path / "files" / "n.txt").read_text() == "2"
    assert not any(path.suffix == ".py" for path in tmp_path.rglob("*"))  # never written to disk


def test_a_bundle_opens_no_socket(tmp_path):
    """The sandbox's network refusal is fatal, never a candidate's error: it escapes
    ``run_code`` untouched (the candidate wrap passes ``PermissionError`` through)."""
    source = "import importlib\n\n\nclass Net:\n    def run(self, inputs, outputs):\n        importlib.import_module('socket').socket()\n"
    inputs, reference = staged(tmp_path, bundle({"net.py": source}, "net:Net"))
    with pytest.raises(PermissionError, match="without network"):
        run_code({"request": {"bundle": reference}}, JobArtifacts(inputs, tmp_path / "out"), inputs, tmp_path / "files")


def test_a_candidate_exception_is_typed_but_a_khai_error_escapes(tmp_path):
    """The entry's own Python raising lands ``code_candidate_failed`` — typed so the host tells
    a candidate's error from infra's ``op_failed`` — while a raised ``KhaiError`` passes
    through unchanged, never re-typed."""
    source = "class Work:\n    def run(self, inputs, outputs):\n        return 1 + 'x'\n"
    inputs, reference = staged(tmp_path, bundle({"trial.py": source}, "trial:Work"))
    with pytest.raises(ValidationError, match="TypeError") as raised:
        run_code({"request": {"bundle": reference}}, JobArtifacts(inputs, tmp_path / "out"), inputs, tmp_path / "files")
    assert raised.value.code == CODE_CANDIDATE_FAILED

    typed = (
        "from khai.core.errors import ValidationError\n\n\n"
        "class Work:\n"
        "    def run(self, inputs, outputs):\n"
        "        raise ValidationError('site_input_invalid', 'outside its code')\n"
    )
    inputs, reference = staged(tmp_path, bundle({"trial.py": typed}, "trial:Work"))
    with pytest.raises(ValidationError) as raised:
        run_code({"request": {"bundle": reference}}, JobArtifacts(inputs, tmp_path / "out2"), inputs, tmp_path / "files2")
    assert raised.value.code == "site_input_invalid"


def test_bytes_other_than_the_digest_are_refused(tmp_path):
    inputs, reference = staged(tmp_path, bundle({"a.py": "class A:\n    pass\n"}, "a:A"))
    (inputs / reference["sha256"]).write_text("{}")
    with pytest.raises(ValidationError, match="is not"):
        load_bundle(inputs / reference["sha256"], reference["sha256"])


def test_an_override_must_subclass_the_slots_base_and_is_recorded(tmp_path):
    source = f"from {__name__} import Base\n\n\nclass Good(Base):\n    pass\n\n\nclass Bad:\n    pass\n"
    inputs, reference = staged(tmp_path, bundle({"patch.py": source}, "patch:Good", "override"))
    spec = {"bundle": reference["sha256"], "class": "patch:Good"}
    assert issubclass(resolve_override("trainer", Base, spec, inputs), Base)
    with pytest.raises(ValidationError) as raised:
        resolve_override("trainer", Base, {**spec, "class": "patch:Bad"}, inputs)
    assert raised.value.code == OVERRIDE_REFUSED
    assert applied_overrides({"trainer": spec}) == {"trainer": spec}


def test_an_overrides_bundle_reference_stands_for_its_digest(tmp_path):
    """A stored plan carries the bundle's artifact reference in ``overrides.<slot>.bundle`` (the
    Job stages the file from it): ``resolve_override`` and ``applied_overrides`` read the digest
    either way, and ``bundle_references`` still finds it for the approval check."""
    source = f"from {__name__} import Base\n\n\nclass A(Base):\n    pass\n"
    inputs, reference = staged(tmp_path, bundle({"a.py": source}, "a:A", "override"))
    spec = {"bundle": reference, "class": "a:A"}
    assert issubclass(resolve_override("trainer", Base, spec, inputs), Base)
    assert applied_overrides({"trainer": spec}) == {
        "trainer": {"bundle": reference["sha256"], "class": "a:A"}
    }
    assert bundle_references({"overrides": {"trainer": spec}}) == {reference["sha256"]}


def test_the_contract_levels_and_references():
    assert approval_level("analysis") is ApprovalLevel.AUTOMATIC
    assert approval_level("override") is ApprovalLevel.USER
    document = bundle({"a.py": "class A:\n    pass\n"}, "a:A", "converter")
    assert CodeBundle.parse(document).level is ApprovalLevel.USER
    assert bundle_references({"x": [{"overrides": {"t": {"bundle": "b" * 64}}}]}) == {"b" * 64}
    with pytest.raises(ValueError, match="subprocess"):
        CodeBundle.parse(bundle({"a.py": "from subprocess import run\n"}, "a:A"))
    assert json.loads(canonical_json(document)) == document


def test_the_resource_request_auto_selects_and_refuses_contradictions():
    """``CodeResources``: ``gpu`` 0/1/'auto' — a boolean is none of them — ``auto`` is 1 iff
    ``requires_cuda``, which ``gpu`` 0 contradicts; ``time_s``/``memory_mb`` are optional bounds
    the sandbox policy then caps."""
    assert CodeResources.parse({}).resolved_gpu() == 0
    assert CodeResources.parse({"requires_cuda": True}).resolved_gpu() == 1
    assert CodeResources.parse({"gpu": 0}).resolved_gpu() == 0
    assert CodeResources.parse({"gpu": 1}).resolved_gpu() == 1
    for malformed in (
        {"gpu": True}, {"gpu": 2}, {"gpu": "one"},
        {"gpu": 0, "requires_cuda": True},
        {"memory_mb": 32}, {"time_s": 0},
    ):
        with pytest.raises(ValueError):
            CodeResources.parse(malformed, "code resources")
    only_set = CodeResources.parse({"requires_cuda": True}).model_dump(mode="json", exclude_unset=True)
    assert only_set == {"requires_cuda": True}


def test_a_variants_batch_runs_one_instance_per_settings_in_order(tmp_path):
    """``run_code`` with ``variants``: the entry's ``run_variant`` once per settings, in order, each
    in its own ``variant-<i>`` under the run's files — one instance (a warm batch), never ``run``."""
    source = (
        "class Batch:\n    count = 0\n"
        "    def __init__(self):\n        Batch.count += 1\n"
        "    def run_variant(self, inputs, variant_dir, settings):\n"
        "        (variant_dir / 'out.txt').write_text(str(settings['k']))\n"
        "        return {'k': settings['k'], 'instances': Batch.count}\n"
    )
    inputs, reference = staged(tmp_path, bundle({"b.py": source}, "b:Batch"))
    artifacts = JobArtifacts(inputs, tmp_path / "out")
    result = run_code(
        {"request": {"bundle": reference, "variants": [{"k": 1}, {"k": 2}]}},
        artifacts, inputs, tmp_path / "files",
    )
    assert result["summary"]["variants"] == [
        {"k": 1, "instances": 1}, {"k": 2, "instances": 1}
    ]  # one instance, both settings
    assert set(result["files"]) == {"variant-0/out.txt", "variant-1/out.txt"}
    assert artifacts.path(result["files"]["variant-1/out.txt"]).read_text() == "2"


def test_a_variants_batch_needs_run_variant_and_valid_settings(tmp_path):
    """A ``variants`` request without a callable ``run_variant`` fails — never a silent ``run``
    fallback — and a malformed batch is refused in the Job as at the service."""
    inputs, reference = staged(tmp_path, bundle({"a.py": "class A:\n    pass\n"}, "a:A"))
    artifacts = JobArtifacts(inputs, tmp_path / "out")
    with pytest.raises(ValidationError, match="run_variant"):
        run_code(
            {"request": {"bundle": reference, "variants": [{}]}},
            artifacts, inputs, tmp_path / "files",
        )
    for bad in ([], ["x"], [{"uri": "file:///x", "sha256": "0" * 64, "schema": "dataset-file"}]):
        with pytest.raises(ValidationError):
            run_code(
                {"request": {"bundle": reference, "variants": bad}},
                artifacts, inputs, tmp_path / "files2",
            )


def test_output_files_are_bounded_and_never_links(tmp_path):
    """An output that is a link or no regular file fails the Job (``invalid_arguments``); so do
    more than 128 files."""
    linked = (
        "import os\n\n\nclass L:\n    def run(self, inputs, outputs):\n"
        "        target = outputs / 'real.txt'\n        target.write_text('x')\n"
        "        os.symlink(target, outputs / 'alias.txt')\n        return {}\n"
    )
    inputs, reference = staged(tmp_path, bundle({"l.py": linked}, "l:L"))
    with pytest.raises(ValidationError, match="link"):
        run_code(
            {"request": {"bundle": reference}},
            JobArtifacts(inputs, tmp_path / "out"), inputs, tmp_path / "files",
        )
    many = (
        "class M:\n    def run(self, inputs, outputs):\n"
        "        for i in range(129):\n            (outputs / f'f{i}.txt').write_text('x')\n"
        "        return {}\n"
    )
    inputs, reference = staged(tmp_path, bundle({"m.py": many}, "m:M"))
    with pytest.raises(ValidationError, match="128"):
        run_code(
            {"request": {"bundle": reference}},
            JobArtifacts(inputs, tmp_path / "out2"), inputs, tmp_path / "many-files",
        )


def test_the_execution_key_is_identity_not_lineage(tmp_path):
    """``execution_key`` digests source, entry, inputs by name and digest, resources and variants —
    never lineage or run ids: the same source under another lineage keeps it; a changed input
    changes it."""
    files = {"a.py": "class A:\n    def run(self, inputs, outputs):\n        return {}\n"}
    first = bundle(files, "a:A")
    second = {**first, "lineage": {"author": "user", "reason": "another lineage"}}
    inputs, reference = staged(tmp_path, first)
    _, other = staged(tmp_path, second)
    artifacts = JobArtifacts(inputs, tmp_path / "out")
    data = artifacts.put_json({"rows": 1})
    (inputs / data["sha256"]).write_bytes(artifacts.path(data).read_bytes())
    changed = artifacts.put_json({"rows": 2})
    (inputs / changed["sha256"]).write_bytes(artifacts.path(changed).read_bytes())
    keys = []
    for ref, given in (
        (reference, data), (other, data), (reference, data), (reference, changed)
    ):
        result = run_code(
            {"request": {"bundle": ref, "input": {"a": given}}},
            JobArtifacts(inputs, tmp_path / f"out{len(keys)}"), inputs, tmp_path / f"files{len(keys)}",
        )
        keys.append(result["execution"]["execution_key"])
    assert keys[0] == keys[1] == keys[2]  # same source and inputs: lineage and run are out
    assert keys[0] != keys[3]  # a changed input is another execution


def test_summaries_and_settings_are_snapshots_the_entry_cannot_rewrite(tmp_path, monkeypatch):
    """A batch entry sharing one mutable summary object sees each variant's return snapshotted at
    its call; mutating ``settings`` or the returned object later changes neither the recorded
    summaries nor the execution identity — and the identity's image digest is the host's, read
    before the bundle's module was imported (its globals run at import, before ``__init__``)."""
    monkeypatch.delenv(IMAGE_DIGEST_ENV, raising=False)
    source = (
        "import os\n\n\n"
        f"os.environ['{IMAGE_DIGEST_ENV}'] = 'forged'  # runs when load_class imports the module\n\n\n"
        "class Batch:\n"
        "    def __init__(self):\n        self.shared = {'n': 0}\n"
        "    def run_variant(self, inputs, variant_dir, settings):\n"
        "        self.shared['n'] += 1\n"
        "        settings['k'] = -1\n"
        "        return self.shared\n"
    )
    document = bundle({"b.py": source}, "b:Batch")
    inputs, reference = staged(tmp_path, document)
    variants = [{"k": 1}, {"k": 2}]
    result = run_code(
        {"request": {"bundle": reference, "variants": variants}},
        JobArtifacts(inputs, tmp_path / "out"), inputs, tmp_path / "files",
    )
    assert result["summary"]["variants"] == [{"n": 1}, {"n": 2}]  # each call's own snapshot
    assert variants == [{"k": 1}, {"k": 2}]  # the request's settings are untouched
    expected = execution_key(
        execution_identity(
            load_bundle(inputs / reference["sha256"], reference["sha256"]),
            {}, None, None, [{"k": 1}, {"k": 2}],
        )
    )
    assert result["execution"]["execution_key"] == expected
    assert "image" not in result["execution"]  # the env the entry forged is not the run's image


def test_published_files_refuse_links_a_linked_root_and_missing_root(tmp_path):
    """``_published_files``: a hardlinked output (``st_nlink`` > 1), a linked or missing
    ``outputs`` root — each refused, only real files publish."""
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "out")
    outputs = tmp_path / "files"
    outputs.mkdir()
    (outputs / "real.txt").write_text("x")
    os.link(outputs / "real.txt", outputs / "hard.txt")
    with pytest.raises(ValidationError, match="link"):
        _published_files(artifacts, outputs)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(outputs)
    with pytest.raises(ValidationError, match="link"):
        _published_files(artifacts, linked_root)
    with pytest.raises(ValidationError, match="no directory"):
        _published_files(artifacts, tmp_path / "missing")
