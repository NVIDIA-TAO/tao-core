# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dataset services as Jobs (probe, profile, snapshot, check_disjoint, check_embeddings) on the
CPU fixtures, through the operation client and the local backend; and the host's check of every output
against the Job's manifest. Every Job runs through ComputeController (``compute_jobs``)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pytest
from compute_jobs import CV_IMAGE, NO_CV_IMAGE, ComputeJobs, compute_site
from cv_support import POLICY, local_defaults, mgd_datasets

from khai.core.cv.container import RESULT_FILE, Stage
from khai.harness.cv.runner.operations import (
    DatasetOperations,
    OperationClient,
    OperationFailed,
    OperationScope,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders

pytestmark = pytest.mark.integration
SCOPE = OperationScope("plan_ops", 1, "run_ops", Stage.PLANNING)


def tampering(argv, folder):
    """``khai-op run`` on the worker, then one output changed after its manifest was written (a
    corrupted worker disk)."""
    script = f'"$@"; code=$?; printf " " >> {folder}/outputs/{RESULT_FILE}; exit $code'
    return ("sh", "-c", script, "sh", *argv)


@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
class DatasetServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.providers = WorkspaceProviders(cls.root / "state", defaults=local_defaults())
        cls.datasets = mgd_datasets(cls.providers, cls.root / "data")
        client = OperationClient(compute_site(cls.root), cls.providers, local_defaults())
        cls.services = DatasetOperations(client, SCOPE)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_probe_reads_a_location_where_the_data_is(self):
        profile = self.services.probe(str(self.root / "data" / "proxy"))
        self.assertEqual(
            (profile["reachable"], profile["format"], profile["sample_count"]), (True, "khai", 2)
        )
        self.assertFalse(self.services.probe(str(self.root / "missing"))["reachable"])

    def test_probe_reads_the_location_each_time_and_its_listing_follows_its_files(self):
        location = self.root / "probed"
        shutil.copytree(self.root / "data" / "proxy", location)
        first = self.services.probe(str(location))
        # Unchanged files
        self.assertEqual(self.services.probe(str(location))["listing"], first["listing"])
        (location / "annotations.jsonl").write_text("")  # rewritten
        changed = self.services.probe(str(location))
        self.assertNotEqual(changed["listing"], first["listing"])
        self.assertLess(changed["size_bytes"], first["size_bytes"])  # read again, not reused

    def test_snapshot_makes_a_location_a_verified_snapshot_in_the_runners_cache(self):
        kind = {"role": "mining_pool", "format": "mgd.referring"}
        made = self.services.snapshot(str(self.root / "data" / "mining_pool"), kind)
        self.assertTrue(os.path.exists(self.providers.artifacts.path(made["dataset"])))
        self.providers.artifacts.verify_tree(made["dataset"])  # every file came back by digest
        self.assertEqual(made["profile"], self.services.profile(made["dataset"]))
        self.assertEqual((made["profile"]["role"], made["profile"]["sample_count"]), ("mining_pool", 2))

    def test_check_disjoint_profiles_every_role_and_checks_the_format(self):
        roles = {role: self.datasets[role] for role in ("proxy", "mining_pool", "benchmark")}
        profiles = self.services.check_disjoint(roles, "mgd.referring")
        self.assertEqual(
            {role: profile["role"] for role, profile in profiles.items()}, {role: role for role in roles}
        )
        # The profile Job's facts
        self.assertEqual(profiles["proxy"], self.services.profile(roles["proxy"]))
        with self.assertRaises(OperationFailed) as raised:
            self.services.check_disjoint(roles, "segformer.semantic")
        self.assertEqual(raised.exception.code, "incompatible_dataset")

    def test_check_embeddings_needs_every_row_in_the_pinned_space(self):
        refs = (self.datasets["proxy"], self.datasets["mining_pool"])
        self.assertEqual(self.services.check_embeddings(refs, POLICY["embedding_space"])["datasets"], 2)
        with self.assertRaises(OperationFailed):
            self.services.check_embeddings(refs, "another-space")

    def test_a_tampered_output_is_refused(self):
        site = ComputeJobs(self.root, argv=tampering).site
        services = DatasetOperations(OperationClient(site, self.providers, local_defaults()), SCOPE)
        with self.assertRaisesRegex(OperationFailed, "does not match its sha256"):
            services.profile(self.datasets["proxy"])


if __name__ == "__main__":
    unittest.main()
