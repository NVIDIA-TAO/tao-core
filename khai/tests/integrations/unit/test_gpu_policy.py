# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check worker-side policy independently of the gateway and the optional OpenShell SDK."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from khai.core.contracts.jobs import BindMount, ContainerSpec, ResourceRequirements
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.script_jobs import _requests
from khai.integrations.compute.target_jobs import _profile
from khai.integrations.compute.workers import gpu_policy
from khai.integrations.compute.workers.openshell import OpenShellLaunchPolicy
from khai.integrations.sandbox.gpu_launcher import launcher_argv
from khai.integrations.storage.local_datasets import DirectoryRef
from khai.integrations.storage.script_artifacts import ScriptStorage

DEVICE = "GPU-11111111-2222-3333-4444-555555555555"
OTHER = "GPU-21111111-2222-3333-4444-555555555555"
SCRIPT = "registry/test@sha256:" + "a" * 64
MANAGED = "registry/train@sha256:" + "b" * 64
TARGET = "registry/target@sha256:" + "c" * 64


@pytest.fixture
def policy(tmp_path):
    roots = (tmp_path / "jobs", tmp_path / "data")
    for root in roots:
        root.mkdir()
    return gpu_policy.OpenShellGpuLaunchPolicy(
        gpu_devices={"2": DEVICE}, script_image=SCRIPT, script_root=tmp_path / "scripts",
        images=(MANAGED,), mount_roots=roots,
    )


def test_inventory_verifies_exact_device_every_time(policy, monkeypatch):
    first = f"0, {OTHER}, A100, 40960"
    row = f"2, {DEVICE}, H100, 81920"
    rows = [first, row]

    def inventory(command, **kwargs):
        assert command[0] == "nvidia-smi" and kwargs["timeout"] > 0
        return SimpleNamespace(stdout="\n".join(rows))

    monkeypatch.setattr(gpu_policy.subprocess, "run", inventory)
    assert policy.check_inventory() == (GpuInfo(index=2, uuid=DEVICE, name="H100", memory_mib=81920),)
    for changed in ([first], [first, first, row], [row, row], [row.replace(DEVICE, OTHER)],
                    [row, row.replace("2,", "3,")], ["corrupt"], [row.replace("2,", "02,")]):
        rows[:] = changed
        with pytest.raises(ProviderError) as error:
            policy.check_inventory()
        assert error.value.code == "gpu_inventory_mismatch"


def _ref(path):
    stat = path.stat()
    return DirectoryRef(str(path), stat.st_dev, stat.st_ino)


def test_only_the_exact_supervisor_can_read_the_private_command(policy):
    registration = WorkerRegistration(
        worker_id="gpu", target_id="target", instance_id="1", runtime="openshell-gpu",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        gpus=(GpuInfo(index=2, name="H100", uuid=DEVICE),),
    )
    storage = ScriptStorage(policy.script_root)
    workspace = storage.workspace("alice")
    command = storage.command("alice", "print('secret')")
    source = BindMount(source=str(command), target="/khai-command")
    scratch = BindMount(source=str(workspace), target="/sandbox/work", read_only=False)
    argv = launcher_argv("python", (), _ref(workspace), _ref(command), 10, openshell=True)
    project, job = _requests(registration, SCRIPT, 2, (scratch, source), argv, 10, "script-1")
    policy.validate(project.container)
    policy.validate_job(job.container)
    assert "secret" not in str(job.to_dict())
    another = storage.command("bob", "pass")
    for invalid in (
        replace(job.container, argv=argv[:-2] + ("print('oops')", argv[-1])),
        replace(job.container, argv=argv[:-1] + (json.dumps({**json.loads(argv[-1]), "timeout": 601}),)),
        replace(job.container, mounts=(scratch, replace(source, read_only=False))),
        replace(job.container, mounts=(scratch, replace(source, source=str(another)))),
        replace(job.container, workdir="/sandbox"),
        replace(job.container, environment={**job.container.environment, "LD_PRELOAD": "x"}),
        replace(job.container, docker_options={**job.container.docker_options, "privileged": True}),
        replace(job.container, image=MANAGED), replace(job.container, resources=ResourceRequirements()),
        replace(job.container, credentials=("TOKEN",)),
        project.container,
    ):
        with pytest.raises(ValidationError):
            policy.validate_job(invalid)
    command.rename(command.with_suffix(".old"))
    command.mkdir()
    with pytest.raises(ValidationError):
        policy.validate_job(job.container)


def test_managed_jobs_have_fixed_mounts_and_literal_paths(policy, tmp_path):
    jobs, data = policy.mount_roots
    rw = BindMount(source=str(jobs), target="/khai/jobs", read_only=False)
    ro = BindMount(source=str(data), target="/khai/data")
    idle = ContainerSpec(
        image=MANAGED, argv=("khai-op", "idle"), resources=ResourceRequirements(gpu_devices=("2",)),
        mounts=(rw, ro),
        environment={"CUDA_VISIBLE_DEVICES": "0", "KHAI_IMAGE_DIGEST": MANAGED.split("@")[1]},
        docker_options={"init": True, "shm_size": "8g"},
    )
    policy.validate(idle)
    root = "/khai/jobs/run-1"
    job = replace(idle, argv=(
        "khai-op", "run", "--job", root + "/job.json", "--inputs", root + "/inputs",
        "--outputs", root + "/outputs",
    ))
    policy.validate_job(job)
    for invalid in (
        idle, replace(job, argv=("bash", "-c", "true")),
        replace(job, argv=(*job.argv[:-1], "/khai/jobs/other/outputs")),
        replace(job, argv=tuple(s.replace("run-1", "..") for s in job.argv)),
        replace(job, mounts=(replace(rw, source=str(data)), ro)),
        replace(job, mounts=(rw, replace(ro, read_only=False))),
        replace(job, mounts=(rw, replace(ro, source=str(tmp_path)))),
        replace(job, mounts=(rw, replace(ro, target="/usr"))),
        replace(job, data_dir_mount="/khai/transfers"), replace(job, image=SCRIPT),
        replace(job, resources=ResourceRequirements(gpu_devices=("all",))),
        replace(job, docker_options={"init": True, "network_mode": "host"}),
    ):
        with pytest.raises(ValidationError):
            policy.validate_job(invalid)
    data.rename(tmp_path / "elsewhere")
    data.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValidationError):
        policy.validate_job(job)
    with pytest.raises(ValidationError):
        replace(policy, script_root=jobs / "nested")


def test_target_policy_requires_explicit_pinned_images_and_exact_inventory(policy):
    for images in (("tag:latest",), (TARGET, TARGET), (MANAGED, TARGET), [TARGET]):
        with pytest.raises(ValidationError):
            OpenShellLaunchPolicy(image=SCRIPT, target_images=images)
        with pytest.raises(ValidationError):
            replace(policy, target_images=images)
    with pytest.raises(ValidationError):
        gpu_policy.OpenShellGpuLaunchPolicy(gpu_devices={}, target_images=(TARGET,))
    cpu = OpenShellLaunchPolicy(image=SCRIPT, target_images=(TARGET,))
    gpu = replace(policy, target_images=(TARGET,))
    digest = "1" * 64
    gpu.validate(_profile(TARGET, 2, digest))
    for worker, device in ((cpu, 2), (gpu, 1)):
        with pytest.raises(ValidationError):
            worker.validate(_profile(TARGET, device, digest))
        for wrong_image in (SCRIPT, MANAGED):
            with pytest.raises(ValidationError):
                worker.validate(_profile(wrong_image, None, digest))


@pytest.mark.parametrize("gpu", [False, True])
def test_target_grant_never_approves_arbitrary_jobs_or_external_mounts(policy, gpu):
    worker = replace(policy, target_images=(TARGET,)) if gpu else OpenShellLaunchPolicy(
        image=SCRIPT, target_images=(TARGET,),
    )
    digest = "2" * 64
    profile = _profile(TARGET, None, digest)
    launcher = replace(profile, argv=("khai-target", digest))
    worker.validate(profile)
    worker.validate_job(launcher)
    bind = BindMount(source=str(policy.mount_roots[0]), target="/khai/jobs", read_only=False)
    for invalid in (
        profile, replace(launcher, credentials=("TOKEN",)), replace(launcher, mounts=(bind,)),
        replace(launcher, argv=("python3",)), replace(launcher, argv=("khai-target", "3" * 64)),
        replace(launcher, docker_options={**launcher.docker_options, "openshell_cpu": 1}),
        replace(launcher, docker_options={**launcher.docker_options, "user": "root"}),
        replace(launcher, environment={"PATH": "/tmp"}), replace(launcher, image=MANAGED),
    ):
        with pytest.raises(ValidationError):
            worker.validate_job(invalid)
