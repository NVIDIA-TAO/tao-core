# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op run`` / ``describe`` as the operation container contract (``khai.core.cv.container``, v2)
defines them, on the CPU fixtures: one Job in, result.json + manifest.json + operation.log out, every
output's sha256 in the manifest, idempotent by key; an unsupported payload is a typed usage error; the
worker decides only with the values its Job carries."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from support import job_values, mgd_datasets

import khai.core
from khai.core.cv.container import (
    CONTRACT_VERSION,
    LOG_FILE,
    MANIFEST_FILE,
    RESULT_FILE,
    Describe,
    Exit,
    JobRequest,
    Stage,
)
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema import CONTRACT_VERSION as CV_CONTRACT
from khai.core.cv.schema.packs import WORKER_MODULE, PackResult
from khai.core.cv.vocab import ComponentId
from khai.op.jobs.jobs import JobArtifacts

pytestmark = pytest.mark.integration
NATIVE = {"contract_version": 1, "operation": "profile", "model": "", "pack": "", "checkpoint": "",
          "config": {}, "output": "."}


def khai_op(*args):
    return subprocess.run([sys.executable, "-m", WORKER_MODULE, *args], capture_output=True, text=True)


class KhaiOpContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.artifacts = JobArtifacts(self.root / "store-inputs", self.root / "store")
        self.datasets = mgd_datasets(self.artifacts, self.root / "data")

    def tearDown(self):
        self.directory.cleanup()

    def stage(self):
        """Every stored object as a Job's input, by sha256 (what the host stages)."""
        inputs = self.root / f"inputs-{len(list(self.root.glob('inputs-*')))}"
        shutil.copytree(self.artifacts.root, inputs)
        return inputs

    def job_file(self, payload, payload_type=OPERATION_TYPE):
        request = {"operation": payload["operation"], "payload_type": payload_type, "payload": payload,
                   "plan_id": "plan_c", "project_id": "project_c", "run_id": "run_c",
                   "stage": Stage.PLANNING.value, "step_id": "profile", "idempotency_key": "k" * 64}
        path = self.root / f"job-{len(list(self.root.glob('job-*')))}.json"
        path.write_text(json.dumps(JobRequest.check(request, "job")))
        return path

    def test_run_writes_a_verifiable_manifest_and_is_idempotent_by_key(self):
        payload = {**NATIVE, "options": {"dataset": self.datasets["proxy"]}}
        outputs = self.root / "outputs"
        argv = ["run", "--job", str(self.job_file(payload)), "--inputs", str(self.stage()),
                "--outputs", str(outputs)]
        self.assertEqual(khai_op(*argv).returncode, Exit.SUCCEEDED)
        manifest = json.loads((outputs / MANIFEST_FILE).read_text())
        self.assertEqual((manifest["idempotency_key"], manifest["exit_code"]), ("k" * 64, 0))
        listed = {entry["path"]: entry for entry in manifest["files"]}
        self.assertTrue({RESULT_FILE, LOG_FILE} <= set(listed))
        for path, entry in listed.items():
            data = (outputs / path).read_bytes()
            self.assertEqual((hashlib.sha256(data).hexdigest(), len(data)),
                             (entry["sha256"], entry["size"]), path)
        result = PackResult.check(json.loads((outputs / RESULT_FILE).read_text()))
        profile = json.loads((outputs / result["report"]).read_text())
        self.assertEqual((profile["role"], profile["sample_count"], profile["format"]),
                         ("proxy", 2, "mgd.referring"))
        before = (outputs / MANIFEST_FILE).stat().st_mtime_ns
        self.assertEqual(khai_op(*argv).returncode, Exit.SUCCEEDED)   # the same key: not run again
        self.assertEqual((outputs / MANIFEST_FILE).stat().st_mtime_ns, before)

    def test_an_unsupported_payload_is_a_usage_error_with_a_typed_result(self):
        outputs = self.root / "outputs"
        job = self.job_file({**NATIVE, "options": {}}, "khai.other.v1")
        argv = ["run", "--job", str(job), "--inputs", str(self.root), "--outputs", str(outputs)]
        self.assertEqual(khai_op(*argv).returncode, Exit.USAGE)
        self.assertEqual(json.loads((outputs / RESULT_FILE).read_text())["error"]["code"],
                         "invalid_arguments")
        self.assertTrue((outputs / MANIFEST_FILE).is_file())

    def test_describe_lists_the_contract_verbs_and_the_dataset_services(self):
        document = Describe.parse(json.loads(khai_op("describe").stdout))
        self.assertEqual((document.container_contract, set(document.verbs)),
                         (CONTRACT_VERSION, {"run", "idle", "check", "describe"}))
        services = {"probe", "profile", "snapshot", "check_disjoint", "check_embeddings",
                    "evaluate", "train"}
        self.assertTrue(services <= set(document.operations))
        self.assertEqual(document.capabilities["exit_codes"]["40"], "not ready (see the check results)")
        versions = document.capabilities["versions"]                # the host's preflight compares these
        self.assertEqual((versions["khai.core"], versions["cv_contract"]),
                         (khai.core.__version__, CV_CONTRACT))

    def component_job(self, component, request, values):
        """``khai-op run`` of one component Job carrying the decision ``values``."""
        payload = {**NATIVE, "options": {"component": str(component), "request": request,
                                         "task_profiles": [], **values.get("options", {})}}
        outputs = self.root / f"outputs-{len(list(self.root.glob('outputs-*')))}"
        argv = ["run", "--job", str(self.job_file(payload)), "--inputs", str(self.stage()),
                "--outputs", str(outputs)]
        return khai_op(*argv).returncode, json.loads((outputs / RESULT_FILE).read_text()), outputs

    def test_the_worker_decides_with_the_jobs_values_and_fails_typed_without_them(self):
        values = job_values({"planner": {"plan": {"reuse_identity": "image_id"}},
                             "methods": {"quantize": {"default": "ptq_fp16"}}})
        pool = {"schema_version": 1, "pool": self.datasets["mining_pool"], "exclude": []}
        code, result, outputs = self.component_job(ComponentId.POOL_CHECKER, pool, values)
        self.assertEqual(code, Exit.SUCCEEDED, result)
        report = json.loads((outputs / result["report"]).read_text())
        self.assertEqual(report["identity_policy"], "image_id")
        code, result, _ = self.component_job(ComponentId.QUANTIZER, {}, values)
        self.assertEqual((code, result["error"]["code"]), (Exit.NOT_IMPLEMENTED, "not_implemented"))
        # the Job's method, not the image default:
        self.assertIn("ptq_fp16", result["error"]["message"])
        for component, request in ((ComponentId.POOL_CHECKER, pool), (ComponentId.QUANTIZER, {})):
            with self.subTest(component=component):
                # no decision values: no fallback
                code, result, _ = self.component_job(component, request, {})
                self.assertEqual((code, result["error"]["code"]), (Exit.USAGE, "invalid_arguments"))
                self.assertIn("the host resolves it", result["error"]["message"])


if __name__ == "__main__":
    unittest.main()
