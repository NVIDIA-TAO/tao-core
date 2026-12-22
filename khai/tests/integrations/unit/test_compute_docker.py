# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker adapter semantics using an injected Engine API, without running containers."""

from dataclasses import replace

import pytest

from khai.core.contracts.jobs import BindMount, ContainerSpec, ResourceRequirements
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.workers.docker import DockerRuntime, image_registry

IMAGE = "registry.example.invalid/team/cv@sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
ENDPOINT = "unix:///var/run/docker.sock"


class FakeAPIError(Exception):
    def __init__(self, status_code: int):
        super().__init__("unredacted provider diagnostic")
        self.status_code = status_code


class FakeSDKError(Exception):
    pass


class Output:
    def __init__(self, chunks=(), failure=None):
        self.chunks = iter(chunks)
        self.failure = failure
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            if self.failure is not None:
                raise self.failure
            raise

    def close(self):
        self.closed = True


class Engine:
    def __init__(self):
        self.calls = []
        self.failures = {}
        self.os = "linux"
        self.image = {"Id": IMAGE_ID, "Os": "linux", "RepoDigests": [IMAGE]}
        self.container = {
            "Id": "container-1",
            "Image": IMAGE_ID,
            "Config": {"Image": IMAGE, "Labels": {"khai.profile": "fingerprint"}},
            "State": {"Running": True},
        }
        self.execution = {
            "Running": False,
            "ExitCode": 0,
            "Pid": 0,
            "ContainerID": "container-1",
        }
        self.output = Output((b"stdout", b"stderr"))
        self.create_reply = {"Id": "container-1", "Warnings": []}
        self.closed = False

    def _call(self, method, *args, **kwargs):
        self.calls.append((method, args, kwargs))
        if method in self.failures:
            raise self.failures[method]

    def info(self):
        self._call("info")
        return {"OSType": self.os}

    def inspect_image(self, image):
        self._call("inspect_image", image)
        return self.image

    def inspect_container(self, identity):
        self._call("inspect_container", identity)
        return self.container

    def create_host_config(self, **kwargs):
        self._call("create_host_config", **kwargs)
        return {"host_options": kwargs}

    def create_container(self, **kwargs):
        self._call("create_container", **kwargs)
        return self.create_reply

    def start(self, identity):
        self._call("start", identity)

    def stop(self, identity, **kwargs):
        self._call("stop", identity, **kwargs)

    def remove_container(self, identity, **kwargs):
        self._call("remove_container", identity, **kwargs)

    def exec_create(self, identity, **kwargs):
        self._call("exec_create", identity, **kwargs)
        return {"Id": "exec-1"}

    def exec_start(self, identity, **kwargs):
        self._call("exec_start", identity, **kwargs)
        return self.output

    def exec_inspect(self, identity):
        self._call("exec_inspect", identity)
        return self.execution

    def reload_config(self):
        self._call("reload_config")

    def inspect_distribution(self, image):
        self._call("inspect_distribution", image)
        return {"Descriptor": {"digest": "sha256:" + "a" * 64}}

    def close(self):
        self._call("close")
        self.closed = True


def runtime(engine):
    return DockerRuntime(ENDPOINT, client=engine, api_errors=(FakeAPIError,), sdk_errors=(FakeSDKError,))


def profile():
    return ContainerSpec(
        image=IMAGE,
        argv=("/app/start-worker-environment", "--config", "/config/start.json"),
        mounts=(BindMount(source="/srv/datasets", target="/inputs"),),
        environment={"MODE": "cv"},
        workdir="/workspace",
        resources=ResourceRequirements(cpu_millis=1500, memory_bytes=1024**3, gpu_devices=("GPU-123",)),
    )


def test_create_preserves_explicit_startup_profile_without_pull_or_shell():
    engine = Engine()
    adapter = runtime(engine)
    assert adapter.create_container(profile(), "khai-project-1", {"khai.profile": "fp"}) == "container-1"
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host == {
        "auto_remove": False,
        "restart_policy": {"Name": "no"},
        "mounts": [{"Type": "bind", "Source": "/srv/datasets", "Target": "/inputs", "ReadOnly": True}],
        "nano_cpus": 1_500_000_000,
        "mem_limit": 1024**3,
        "device_requests": [{"Driver": "nvidia", "Capabilities": [["gpu"]], "DeviceIDs": ["GPU-123"]}],
        "extra_hosts": {"host.docker.internal": "host-gateway"},  # the worker's machine
    }
    launch = next(kwargs for method, _, kwargs in engine.calls if method == "create_container")
    assert launch["image"] == IMAGE
    assert launch["entrypoint"] == ["/app/start-worker-environment"]
    assert launch["command"] == ["--config", "/config/start.json"]
    assert launch["environment"] == {"MODE": "cv"}
    assert launch["working_dir"] == "/workspace"
    assert launch["stdin_open"] is False and launch["tty"] is False
    assert launch["labels"] == {"khai.profile": "fp"}
    assert [name for name, _, _ in engine.calls] == [
        "info",
        "inspect_image",
        "create_host_config",
        "create_container",
    ]


def test_no_implicit_gpu_or_resource_limits():
    engine = Engine()
    adapter = runtime(engine)
    adapter.create_container(replace(profile(), resources=ResourceRequirements()), "project", {})
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert "device_requests" not in host
    assert "nano_cpus" not in host and "mem_limit" not in host


def script_profile(**options):
    return replace(profile(), docker_options={
        "isolated_script": True, "user": "1000:1000", "read_only": True,
        "network_mode": "none", "ipc_mode": "private", **options,
    })


def test_isolated_script_restricts_resources_and_privileges():
    engine = Engine()
    runtime(engine).create_container(script_profile(), "gpu-script", {})
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host["cap_drop"] == ["ALL"] and host["security_opt"] == ["no-new-privileges:true"]
    assert host["pids_limit"] == 256 and host["read_only"] and host["network_mode"] == "none"
    assert host["tmpfs"] == {"/tmp": "rw,nosuid,nodev,size=512m,mode=1777"}
    assert "extra_hosts" not in host and "isolated_script" not in host
    launch = next(kwargs for method, _, kwargs in engine.calls if method == "create_container")
    assert launch["user"] == "1000:1000" and launch["healthcheck"] == {"Test": ["NONE"]}


@pytest.mark.parametrize("options", [
    {"isolated_script": 1}, {"isolated_script": False}, {"user": "root"}, {"user": "1000:0"},
    {"network_mode": "bridge"}, {"ipc_mode": "shareable"}, {"read_only": False},
])
def test_script_profiles_refuse_weaker_settings(options):
    engine = Engine()
    with pytest.raises(ValidationError):
        runtime(engine).create_container(script_profile(**options), "gpu-script", {})
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_isolated_scripts_cannot_consult_registry_or_add_writable_volumes():
    engine = Engine()
    adapter = runtime(engine)
    engine.failures["inspect_image"] = FakeAPIError(404)
    spec = replace(script_profile(), resources=ResourceRequirements())
    for operation in (adapter.check_ready, adapter.check_pull_access, adapter.pull_image):
        with pytest.raises(CapabilityError) as error:
            operation(spec)
        assert error.value.code == "script_image_missing"
    engine.failures.clear()
    engine.image["Config"] = {"Volumes": {"/another": {}}}
    with pytest.raises(CapabilityError) as error:
        adapter.create_container(spec, "gpu-script", {})
    assert error.value.code == "script_image_volumes"
    assert {name for name, _, _ in engine.calls} == {"info", "inspect_image"}


def test_all_gpus_is_an_explicit_request():
    engine = Engine()
    runtime(engine).create_container(
        replace(profile(), resources=ResourceRequirements(gpu_devices=("all",))), "project", {}
    )
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host["device_requests"] == [{"Driver": "nvidia", "Capabilities": [["gpu"]], "Count": -1}]


@pytest.mark.parametrize(
    "image_patch,code",
    [
        ({"RepoDigests": ["other@sha256:" + "c" * 64]}, "image_digest_mismatch"),
        ({"Os": "windows"}, "unsupported_image_os"),
    ],
)
def test_unqualified_image_fails_before_mutation(image_patch, code):
    engine = Engine()
    engine.image.update(image_patch)
    with pytest.raises(CapabilityError) as error:
        runtime(engine).create_container(profile(), "project", {})
    assert error.value.code == code
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_missing_image_is_not_pulled():
    engine = Engine()
    engine.failures["inspect_image"] = FakeAPIError(404)
    with pytest.raises(CapabilityError) as error:
        runtime(engine).create_container(profile(), "project", {})
    assert error.value.code == "container_image_missing"
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_tagged_digest_reference_matches_loaded_manifest_digest():
    engine = Engine()
    tagged = IMAGE.replace("cv@", "cv:release@")
    assert (
        runtime(engine).create_container(replace(profile(), image=tagged), "project", {})
        == "container-1"
    )


def test_unsupported_engine_is_closed():
    engine = Engine()
    engine.os = "windows"
    with pytest.raises(CapabilityError, match="Linux"):
        runtime(engine)
    assert engine.closed


def test_failed_engine_probe_closes_client_and_sanitizes_error():
    engine = Engine()
    engine.failures["info"] = OSError("secret endpoint detail")
    with pytest.raises(ProviderError) as error:
        runtime(engine)
    assert error.value.code == "docker_transport_error"
    assert "secret" not in str(error.value)
    assert engine.closed


@pytest.mark.parametrize(
    "endpoint",
    [
        "tcp://localhost:2375",
        "https://engine.example",
        "unix://host/run/docker.sock",
        "unix:///",
        "unix:///run/docker.sock?credential=secret",
        "unix:///run/docker.sock#fragment",
    ],
)
def test_only_explicit_target_local_unix_endpoint(endpoint):
    engine = Engine()
    with pytest.raises(ValidationError):
        DockerRuntime(endpoint, client=engine)
    assert engine.calls == []


@pytest.mark.parametrize("timeout", [0, -1, 301, True, 1.5])
def test_invalid_timeout_rejected_before_engine_call(timeout):
    engine = Engine()
    with pytest.raises(ValidationError):
        DockerRuntime(ENDPOINT, timeout_seconds=timeout, client=engine)
    assert engine.calls == []


def test_container_inspection_preserves_identity_and_immutable_labels():
    engine = Engine()
    observed = runtime(engine).inspect_container("project")
    assert observed.container_id == "container-1"
    assert observed.image_id == IMAGE_ID
    assert observed.image_reference == IMAGE
    assert observed.running
    engine.container["Config"]["Labels"]["khai.profile"] = "changed"
    assert observed.labels["khai.profile"] == "fingerprint"
    with pytest.raises(TypeError):
        observed.labels["mutate"] = "no"


def test_only_inspect_container_404_means_absent():
    engine = Engine()
    adapter = runtime(engine)
    engine.failures["inspect_container"] = FakeAPIError(404)
    assert adapter.inspect_container("project") is None
    for failure in (FakeAPIError(403), FakeAPIError(500), OSError("secret")):
        engine.failures["inspect_container"] = failure
        with pytest.raises(ProviderError):
            adapter.inspect_container("project")


def test_malformed_empty_labels_are_not_accepted_as_an_empty_mapping():
    engine = Engine()
    engine.container["Config"]["Labels"] = []
    with pytest.raises(ProviderError) as error:
        runtime(engine).inspect_container("project")
    assert error.value.code == "docker_invalid_response"


@pytest.mark.parametrize(
    "failure,expected",
    [
        (FakeAPIError(409), "docker_api_rejected"),
        (FakeAPIError(500), "docker_outcome_unknown"),
        (OSError("private socket detail"), "docker_outcome_unknown"),
        (FakeSDKError("private SDK detail"), "docker_configuration_error"),
    ],
)
def test_mutation_failures_are_safe_and_not_retried(failure, expected):
    engine = Engine()
    adapter = runtime(engine)
    engine.failures["start"] = failure
    with pytest.raises(ProviderError) as error:
        adapter.start_container("container-1")
    assert error.value.code == expected
    assert "private" not in str(error.value) and "unredacted" not in str(error.value)
    assert [name for name, _, _ in engine.calls].count("start") == 1
    assert error.value.info.retryable is False


def test_container_stop_requests_project_termination_but_does_not_report_terminal():
    engine = Engine()
    adapter = runtime(engine)
    assert adapter.stop_container("container-1", timeout_seconds=7) is None
    assert engine.calls[-1] == ("stop", ("container-1",), {"timeout": 7})
    assert adapter.inspect_container("container-1").running  # caller must verify it stopped


@pytest.mark.parametrize(
    "operation,method", [("stop_container", "stop"), ("remove_container", "remove_container")]
)
def test_cleanup_404_requires_reinspection_to_confirm_absence(operation, method):
    engine = Engine()
    adapter = runtime(engine)
    engine.failures[method] = FakeAPIError(404)
    engine.failures["inspect_container"] = FakeAPIError(404)
    assert getattr(adapter, operation)("container-1") is None
    assert [(name, args) for name, args, _ in engine.calls[-2:]] == [
        (method, ("container-1",)),
        ("inspect_container", ("container-1",)),
    ]


@pytest.mark.parametrize(
    "operation,method", [("stop_container", "stop"), ("remove_container", "remove_container")]
)
def test_cleanup_404_does_not_claim_absence_when_container_is_still_visible(operation, method):
    engine = Engine()
    adapter = runtime(engine)
    engine.failures[method] = FakeAPIError(404)
    with pytest.raises(ProviderError) as error:
        getattr(adapter, operation)("container-1")
    assert error.value.code == "docker_cleanup_pending"
    assert error.value.info.retryable is True
    assert error.value.info.details == {"status_code": 404}
    assert [name for name, _, _ in engine.calls].count(method) == 1
    assert "unredacted" not in str(error.value)


@pytest.mark.parametrize(
    "operation,method", [("stop_container", "stop"), ("remove_container", "remove_container")]
)
def test_cleanup_404_does_not_hide_failed_confirmation(operation, method):
    engine = Engine()
    adapter = runtime(engine)
    engine.failures[method] = FakeAPIError(404)
    engine.failures["inspect_container"] = OSError("private engine detail")
    with pytest.raises(ProviderError) as error:
        getattr(adapter, operation)("container-1")
    assert error.value.code == "docker_transport_error"
    assert error.value.info.retryable is True
    assert "private" not in str(error.value)


def test_remove_409_is_retryable_without_repeating_or_forcing_removal():
    engine = Engine()
    adapter = runtime(engine)
    engine.failures["remove_container"] = FakeAPIError(409)
    with pytest.raises(ProviderError) as error:
        adapter.remove_container("container-1")
    assert error.value.code == "docker_cleanup_pending"
    assert error.value.info.retryable is True
    assert error.value.info.details == {"status_code": 409}
    assert engine.calls[-1] == ("remove_container", ("container-1",), {"force": False, "v": False})
    assert [name for name, _, _ in engine.calls].count("remove_container") == 1
    assert "unredacted" not in str(error.value)


@pytest.mark.parametrize(
    "operation,method,status",
    [
        ("stop_container", "stop", 403),
        ("stop_container", "stop", 409),
        ("remove_container", "remove_container", 403),
    ],
)
def test_other_cleanup_rejections_are_not_mislabeled_as_transient(operation, method, status):
    engine = Engine()
    adapter = runtime(engine)
    engine.failures[method] = FakeAPIError(status)
    with pytest.raises(ProviderError) as error:
        getattr(adapter, operation)("container-1")
    assert error.value.code == "docker_api_rejected"
    assert error.value.info.retryable is False
    assert [name for name, _, _ in engine.calls] == ["info", method]


def test_job_command_is_literal_exec_inside_existing_container():
    engine = Engine()
    adapter = runtime(engine)
    spec = replace(profile(), argv=("python", "-m", "cv.operation", "literal; $(touch nope)"))
    assert adapter.create_exec("container-1", spec) == "exec-1"
    assert engine.calls[-1] == (
        "exec_create",
        ("container-1",),
        {
            "cmd": list(spec.argv),
            "environment": {"MODE": "cv"},
            "workdir": "/workspace",
            "stdout": True,
            "stderr": True,
            "stdin": False,
            "tty": False,
            "privileged": False,
        },
    )
    assert not any(name in ("create_container", "start", "stop") for name, _, _ in engine.calls)


def test_an_operation_gets_its_credential_values_in_its_exec_environment_only():
    engine = Engine()
    adapter = runtime(engine)
    spec = replace(profile(), credentials=("KHAI_LLM_API_KEY",))
    assert adapter.create_exec("container-1", spec, {"KHAI_LLM_API_KEY": "secret-value"}) == "exec-1"
    name, arguments, options = engine.calls[-1]
    assert (name, arguments) == ("exec_create", ("container-1",))
    assert options["environment"] == {"MODE": "cv", "KHAI_LLM_API_KEY": "secret-value"}
    assert spec.environment == {"MODE": "cv"}


@pytest.mark.parametrize(
    "credentials,secrets",
    [
        (("KHAI_LLM_API_KEY",), None),
        (("KHAI_LLM_API_KEY",), {"KHAI_LLM_API_KEY": ""}),
        (("KHAI_LLM_API_KEY",), {"OTHER_KEY": "secret-value"}),
        ((), {"KHAI_LLM_API_KEY": "secret-value"}),
    ],
)
def test_an_operation_needs_exactly_one_value_for_each_of_its_credentials(credentials, secrets):
    engine = Engine()
    with pytest.raises(ValidationError) as error:
        runtime(engine).create_exec("container-1", replace(profile(), credentials=credentials), secrets)
    assert error.value.code == "invalid_job_credentials"
    assert "secret-value" not in str(error.value.info.to_dict())
    assert not any(name == "exec_create" for name, _, _ in engine.calls)


def test_exec_start_is_called_before_return_and_output_is_bounded_then_closed():
    engine = Engine()
    engine.output = Output((b"x" * 150000, b"done"))
    stream = runtime(engine).start_exec("exec-1")
    assert engine.calls[-1] == (
        "exec_start",
        ("exec-1",),
        {
            "detach": False,
            "tty": False,
            "stream": True,
            "demux": False,
        },
    )
    chunks = list(stream)
    assert max(map(len, chunks)) <= 65536
    assert b"".join(chunks) == b"x" * 150000 + b"done"
    assert engine.output.closed


def test_stream_can_be_closed_before_first_read_without_cancelling_job():
    engine = Engine()
    stream = runtime(engine).start_exec("exec-1")
    stream.close()
    stream.close()
    assert list(stream) == []
    assert engine.output.closed
    assert not any(name == "stop" for name, _, _ in engine.calls)


def test_stream_failure_is_sanitized_and_closes_connection():
    engine = Engine()
    engine.output = Output((b"partial",), OSError("unredacted private stream error"))
    stream = runtime(engine).start_exec("exec-1")
    assert next(stream) == b"partial"
    with pytest.raises(ProviderError) as error:
        next(stream)
    assert error.value.code == "docker_stream_lost"
    assert "private" not in str(error.value)
    assert engine.output.closed


def test_unexpected_programming_error_is_not_hidden_as_transport():
    engine = Engine()
    adapter = runtime(engine)
    engine.failures["start"] = AssertionError("programming bug")
    with pytest.raises(AssertionError):
        adapter.start_container("container-1")


def test_exec_inspection_does_not_turn_never_started_zero_into_success():
    observed = runtime(Engine()).inspect_exec("exec-1")
    assert observed.running is False and observed.exit_code == 0 and observed.pid == 0
    assert observed.container_id == "container-1"
    # The worker's persisted start evidence, not this adapter, determines success.
    assert not hasattr(observed, "succeeded")


@pytest.mark.parametrize(
    "patch",
    [
        {"Running": "false"},
        {"ExitCode": False},
        {"Pid": -1},
        {"ContainerID": None},
    ],
)
def test_malformed_exec_observations_never_become_terminal(patch):
    engine = Engine()
    engine.execution.update(patch)
    with pytest.raises(ProviderError) as error:
        runtime(engine).inspect_exec("exec-1")
    assert error.value.code == "docker_invalid_response"


def test_create_warning_does_not_expose_raw_provider_diagnostic():
    engine = Engine()
    engine.create_reply["Warnings"] = ["private daemon information"]
    with pytest.raises(ProviderError) as error:
        runtime(engine).create_container(profile(), "project", {})
    assert error.value.code == "docker_configuration_warning"
    assert "private" not in str(error.value)


def test_readiness_probes_explicit_gpu_request_without_container_mutation():
    calls = []
    engine = Engine()
    engine.info = lambda: {
        "OSType": "linux",
        "Runtimes": {"nvidia": {"path": "nvidia-container-runtime"}},
    }

    def probe(argv):
        calls.append(argv)
        return "0, GPU-123, 580.95.05\n" if argv[0] == "nvidia-smi" else "1.18.0"

    runtime = DockerRuntime(ENDPOINT, client=engine, gpu_probe=probe)
    assert calls == []  # Constructing a CPU-capable adapter needs no NVIDIA stack.
    runtime.check_ready(profile())
    assert len(calls) == 2
    assert [name for name, _, _ in engine.calls] == ["inspect_image"]


def test_readiness_rechecks_docker_access():
    engine = Engine()
    provider = runtime(engine)
    engine.failures["info"] = OSError("private socket error")
    with pytest.raises(ProviderError) as error:
        provider.check_ready(profile())
    assert error.value.code == "docker_transport_error"
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_missing_image_readiness_is_actionable_and_retryable():
    engine = Engine()
    provider = runtime(engine)
    profile_cpu = replace(profile(), resources=ResourceRequirements())
    engine.failures["inspect_image"] = FakeAPIError(404)
    with pytest.raises(CapabilityError) as error:
        provider.check_ready(profile_cpu)
    assert error.value.code == "container_image_missing"
    assert not any(name == "create_container" for name, _, _ in engine.calls)
    del engine.failures["inspect_image"]
    provider.check_ready(profile_cpu)


def test_explicit_image_pull_uses_sdk_and_revalidates_pinned_content():
    engine = Engine()
    engine.failures["inspect_image"] = FakeAPIError(404)

    def pull(image, **kwargs):
        engine._call("pull", image, **kwargs)
        del engine.failures["inspect_image"]
        return iter(({"status": "Downloading"}, {"status": "Complete"}))

    engine.pull = pull
    adapter = runtime(engine)
    adapter.pull_image(replace(profile(), resources=ResourceRequirements()))
    assert [name for name, _, _ in engine.calls].count("pull") == 1
    assert engine.calls[-1][0] == "inspect_image"
    adapter.pull_image(replace(profile(), resources=ResourceRequirements()))
    assert [name for name, _, _ in engine.calls].count("pull") == 1


def test_pull_failure_is_sanitized_and_never_creates_container():
    engine = Engine()
    engine.failures["inspect_image"] = FakeAPIError(404)
    engine.pull = lambda *args, **kwargs: iter(({"errorDetail": {"message": "private registry token"}},))
    with pytest.raises(ProviderError) as error:
        runtime(engine).pull_image(replace(profile(), resources=ResourceRequirements()))
    assert error.value.code == "image_pull_failed"
    assert "private" not in str(error.value)
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_docker_options_are_normalized_for_sdk_without_overriding_owned_fields():
    engine = Engine()
    options = {
        "shm_size": 1024**3,
        "ipc_mode": "private",
        "network_mode": "bridge",
        "init": True,
        "ulimits": [{"name": "memlock", "soft": -1, "hard": -1}],
        "user": "1000:1000",
    }
    runtime(engine).create_container(replace(profile(), docker_options=options), "project", {})
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host["shm_size"] == 1024**3
    assert host["ulimits"] == [{"Name": "memlock", "Soft": -1, "Hard": -1}]
    assert host["auto_remove"] is False
    assert host["restart_policy"] == {"Name": "no"}
    launch = next(kwargs for method, _, kwargs in engine.calls if method == "create_container")
    assert launch["user"] == "1000:1000"


@pytest.mark.parametrize(
    "option",
    [
        "privileged",
        "mounts",
        "volumes",
        "devices",
        "device_requests",
        "image",
        "command",
        "labels",
        "auto_remove",
        "restart_policy",
    ],
)
def test_docker_options_cannot_bypass_ownership_or_mount_confinement(option):
    engine = Engine()
    with pytest.raises(ValidationError):
        runtime(engine).create_container(
            replace(profile(), docker_options={option: True}), "project", {}
        )
    assert not any(name == "create_container" for name, _, _ in engine.calls)


@pytest.mark.parametrize(
    "options",
    [
        {"shm_size": -1},
        {"init": "true"},
        {"ipc_mode": "container:other"},
        {"ipc_mode": "host"},
        {"network_mode": "host"},
        {"network_mode": " bad network "},
        {"network_mode": "container:other"},
        {"ulimits": [{"name": "nofile", "soft": 100, "hard": 10}]},
        {"cap_drop": ["CHOWN"]},
        {"cap_drop": "ALL"},
        {"cap_add": ["CHOWN"]},  # only given back to a container that drops them all
        {"cap_drop": ["ALL"], "cap_add": ["SYS_ADMIN"]},
        {"cap_drop": ["ALL"], "cap_add": ["CHOWN", "CHOWN"]},
        {"security_opt": ["seccomp=unconfined"]},
        {"security_opt": ["no-new-privileges:true", "apparmor=unconfined"]},
        {"pids_limit": 0},
        {"pids_limit": -1},
        {"pids_limit": True},
    ],
)
def test_invalid_sdk_option_values_are_rejected(options):
    engine = Engine()
    with pytest.raises(ValidationError):
        runtime(engine).create_container(replace(profile(), docker_options=options), "project", {})
    assert not any(name == "create_container" for name, _, _ in engine.calls)


def test_a_container_can_ask_for_fewer_rights_never_for_more():
    engine = Engine()
    options = {
        "cap_drop": ["ALL"],
        "cap_add": ["CHOWN", "SETUID"],
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": 16384,
    }
    runtime(engine).create_container(replace(profile(), docker_options=options), "project", {})
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert {name: host[name] for name in options} == options


def test_the_free_gpu_check_reads_the_memory_in_use_and_touches_no_container():
    engine, calls = Engine(), []

    def probe(argv):
        calls.append(argv)
        return "0, GPU-123, 40000\n1, GPU-456, 15\n"

    adapter = DockerRuntime(ENDPOINT, client=engine, gpu_probe=probe)
    before = list(engine.calls)
    adapter.check_gpus_free(("1",))
    with pytest.raises(ConflictError) as error:
        adapter.check_gpus_free(("0",))
    assert error.value.code == "gpu_in_use"
    adapter.check_gpus_free(())
    assert len(calls) == 2
    assert engine.calls == before


def test_container_cleanup_uses_sdk_without_force_or_image_pruning():
    engine = Engine()
    engine.remove_container = lambda *args, **kwargs: engine._call("remove_container", *args, **kwargs)
    runtime(engine).remove_container("container-1")
    assert engine.calls[-1] == ("remove_container", ("container-1",), {"force": False, "v": False})


@pytest.mark.parametrize(
    "size,expected", [("2g", 2 * 1024**3), ("128MB", 128 * 1024**2), ("1024", 1024)]
)
def test_sdk_shared_memory_size_input_accepts_units(size, expected):
    engine = Engine()
    runtime(engine).create_container(
        replace(profile(), docker_options={"shm_size": size}), "project", {}
    )
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host["shm_size"] == expected


@pytest.mark.parametrize(
    "ulimits",
    [
        [{"name": "nofile\\x00", "soft": 1, "hard": 2}],
        [{"name": "nofile", "soft": 1, "hard": 2}, {"name": "nofile", "soft": 2, "hard": 3}],
    ],
)
def test_ulimit_names_are_valid_and_unique(ulimits):
    engine = Engine()
    with pytest.raises(ValidationError):
        runtime(engine).create_container(
            replace(profile(), docker_options={"ulimits": ulimits}), "project", {}
        )
    assert not any(name == "create_container" for name, _, _ in engine.calls)


@pytest.mark.parametrize("network", ["bridge", "none", "project_data-network.1"])
def test_allowed_isolated_or_named_docker_networks(network):
    engine = Engine()
    runtime(engine).create_container(
        replace(profile(), docker_options={"network_mode": network}), "project", {}
    )
    host = next(kwargs for method, _, kwargs in engine.calls if method == "create_host_config")
    assert host["network_mode"] == network
    # Only a container with a network resolves the worker's machine.
    expected = None if network == "none" else {"host.docker.internal": "host-gateway"}
    assert host.get("extra_hosts") == expected


def test_container_exit_observation_and_bounded_diagnostic_tail():
    engine = Engine()
    engine.container["State"] = {
        "Running": False,
        "ExitCode": 137,
        "OOMKilled": True,
        "Error": "engine note",
    }
    output = Output((b"a" * 65536, b"tail"))
    engine.logs = lambda *args, **kwargs: output
    adapter = runtime(engine)
    observation = adapter.inspect_container("container-1")
    assert observation.exit_code == 137 and observation.oom_killed is True
    assert observation.error == "engine note"
    assert adapter.container_logs("container-1", max_bytes=8) == b"aaaatail"
    assert output.closed


def _api_error(status, explanation=None):
    """An engine API error as the SDK raises it, with the daemon's own wording when it has one."""
    error = FakeAPIError(status)
    error.explanation = explanation
    return error


def _missing_image_engine():
    """An engine that does not hold the pinned image: it would have to pull it."""
    engine = Engine()
    engine.failures["inspect_image"] = FakeAPIError(404)
    return engine


def _pull_access_error(engine, image=IMAGE):
    with pytest.raises((CapabilityError, ProviderError)) as raised:
        runtime(engine).check_pull_access(replace(profile(), image=image))
    return raised.value


def test_an_image_already_here_needs_no_registry_login():
    """Nothing is pulled, so nothing is asked of the registry: a worker without a login still runs it."""
    engine = Engine()
    engine.failures["inspect_distribution"] = _api_error(403)
    runtime(engine).check_pull_access(profile())
    assert [call[0] for call in engine.calls if call[0] != "info"] == ["inspect_image"]


def test_a_held_image_that_does_not_match_its_pin_keeps_its_own_error():
    engine = Engine()
    engine.image = {**engine.image, "RepoDigests": ["registry.example.invalid/team/cv@sha256:" + "c" * 64]}
    assert _pull_access_error(engine).code == "image_digest_mismatch"
    assert "inspect_distribution" not in [call[0] for call in engine.calls]


def test_pull_access_of_a_missing_image_reads_the_login_again_then_asks_the_registry_without_pulling():
    """A login made after the worker started counts: the SDK keeps logins in memory until reloaded."""
    engine = _missing_image_engine()
    runtime(engine).check_pull_access(profile())
    asked = [call[0] for call in engine.calls if call[0] != "info"]
    assert asked == ["inspect_image", "reload_config", "inspect_distribution"]


@pytest.mark.parametrize(
    "failure",
    [
        _api_error(401, 'Head "https://registry.example.invalid/v2/team/cv/manifests/x": unauthorized'),
        _api_error(403, "errors:\ndenied: requested access to the resource is denied"),
        _api_error(500, "unauthorized: authentication required"),
    ],
    ids=["bad-login", "no-login", "refusal-as-daemon-error"],
)
def test_a_refused_registry_login_asks_the_user_to_log_in_on_the_worker_themselves(failure):
    engine = _missing_image_engine()
    engine.failures["inspect_distribution"] = failure
    error = _pull_access_error(engine)
    assert error.code == "registry_login_required"
    message = error.info.message
    assert "docker login registry.example.invalid" in message
    assert "KHAI never logs in for you" in message
    assert "$oauthtoken" not in message  # only NGC's login takes an API key
    assert "unauthorized" not in message and "unredacted" not in message  # Docker's text is not passed on
    assert error.info.details["registry"] == "registry.example.invalid"


def test_an_ngc_login_names_its_api_key():
    engine = _missing_image_engine()
    engine.failures["inspect_distribution"] = _api_error(403)
    image = "nvcr.io/nvstaging/khai/khai-data-services:0.1.0.dev0@sha256:" + "a" * 64
    message = _pull_access_error(engine, image).info.message
    assert "docker login nvcr.io (user $oauthtoken, your NGC API key as the password)" in message


@pytest.mark.parametrize(
    "failure", [_api_error(404, "manifest unknown"), _api_error(500, "manifest unknown: manifest unknown")]
)
def test_an_image_the_registry_lacks_is_named(failure):
    engine = _missing_image_engine()
    engine.failures["inspect_distribution"] = failure
    error = _pull_access_error(engine)
    assert error.code == "image_not_in_registry"
    assert IMAGE in error.info.message


def test_a_registry_docker_cannot_reach_is_retryable_and_not_a_login_problem():
    engine = _missing_image_engine()
    engine.failures["inspect_distribution"] = _api_error(500, "dial tcp: lookup registry: no such host")
    error = _pull_access_error(engine)
    assert (error.code, error.info.retryable) == ("registry_unreachable", True)


def test_an_unreadable_login_file_and_a_lost_engine_are_reported():
    engine = _missing_image_engine()
    engine.failures["reload_config"] = FakeSDKError("invalid config file")
    error = _pull_access_error(engine)
    assert error.code == "docker_login_unreadable"
    assert "docker login registry.example.invalid" in error.info.message
    engine = _missing_image_engine()
    engine.failures["inspect_distribution"] = OSError("socket closed")
    assert _pull_access_error(engine).code == "docker_transport_error"


@pytest.mark.parametrize(
    ("image", "registry"),
    [
        ("nvcr.io/nvstaging/khai/khai-data-services:0.1.0.dev0", "nvcr.io"),
        ("localhost:5000/team/cv:1", "localhost:5000"),
        ("localhost/cv:1", "localhost"),
        ("registry:5000/cv", "registry:5000"),
        ("library/ubuntu:24.04", "docker.io"),
        ("ubuntu@sha256:" + "a" * 64, "docker.io"),
    ],
)
def test_the_registry_of_an_image_is_resolved_as_docker_does(image, registry):
    assert image_registry(image) == registry


# ---- an image by its tag or its digest, before a step needs it
TAG = "registry.example.invalid/team/cv:2.1"
REPOSITORY = TAG.rpartition(":")[0]
OLD, NEW = ("sha256:" + digit * 64 for digit in "ab")


class Registry(Engine):
    """An engine with a registry. ``offers``: the digest that each name has there now. ``held``: the images
    that the engine has, each by the names that lead to it. ``problem``: what a pull ends with."""

    def __init__(self, offers=None, held=None, problem=None):
        super().__init__()
        self.offers, self.held, self.problem = offers or {}, held or {}, problem

    def inspect_image(self, image):
        self._call("inspect_image", image)
        if image not in self.held:
            raise FakeAPIError(404)
        return self.held[image]

    def pull(self, image, **options):
        self._call("pull", image, **options)
        if isinstance(self.problem, Exception):
            raise self.problem
        if self.problem is not None:
            return iter(({"status": "Pulling fs layer"}, {"errorDetail": {"message": self.problem}}))
        name, digest = image.partition("@")[0].rpartition(":")[0], self.offers[image]
        self.held[image] = self.held[f"{name or image}@{digest}"] = held_as(f"{name or image}@{digest}")
        return iter(({"status": "Pulling"}, {"status": f"Digest: {digest}"}, {"status": "Status: done"}))

    def pulls(self):
        return [args[0] for name, args, _ in self.calls if name == "pull"]


def held_as(*digests, system="linux"):
    return {"Id": IMAGE_ID, "Os": system, "RepoDigests": list(digests)}


def refused_image(engine, image=TAG):
    with pytest.raises((CapabilityError, ProviderError)) as raised:
        runtime(engine).fetch_image(image)
    return raised.value


def test_a_tag_is_pulled_and_answered_with_its_digest():
    engine = Registry({TAG: OLD})
    assert runtime(engine).fetch_image(TAG) == f"{REPOSITORY}@{OLD}"
    assert "reload_config" in [call[0] for call in engine.calls]  # a login made since then counts


def test_a_tag_that_was_moved_gives_the_new_image():
    engine = Registry({TAG: OLD})
    adapter = runtime(engine)
    adapter.fetch_image(TAG)
    engine.offers[TAG] = NEW
    assert adapter.fetch_image(TAG) == f"{REPOSITORY}@{NEW}"
    assert engine.pulls() == [TAG, TAG]


def test_a_name_without_a_tag_means_the_latest_and_never_every_tag():
    engine = Registry({f"{REPOSITORY}:latest": OLD})
    assert runtime(engine).fetch_image(REPOSITORY) == f"{REPOSITORY}@{OLD}"
    assert engine.pulls() == [f"{REPOSITORY}:latest"]


@pytest.mark.parametrize("name", [f"{REPOSITORY}@{OLD}", f"{TAG}@{OLD}"])
def test_an_image_named_by_its_digest_is_pulled_only_when_it_is_missing(name):
    pinned = f"{REPOSITORY}@{OLD}"
    engine = Registry(held={pinned: held_as(pinned), name: held_as(pinned)})
    assert runtime(engine).fetch_image(name) == pinned
    assert engine.pulls() == []

    class Pinned(Registry):
        def pull(self, image, **options):
            self._call("pull", image, **options)
            self.held[image] = held_as(pinned)
            return iter(({"status": f"Digest: {OLD}"},))

    engine = Pinned()
    assert runtime(engine).fetch_image(name) == pinned
    assert engine.pulls() == [pinned]


UNREACHABLE = [
    _api_error(500, "dial tcp: lookup registry.example.invalid: no such host"),
    OSError("socket closed"),
]


@pytest.mark.parametrize("problem", UNREACHABLE)
def test_without_the_registry_the_image_that_the_tag_stood_for_last_is_used(caplog, problem):
    pinned = f"{REPOSITORY}@{OLD}"
    image = held_as("other.example/copy@" + NEW, pinned)
    assert runtime(Registry(held={TAG: image, pinned: image}, problem=problem)).fetch_image(TAG) == pinned
    assert "Using the one that this worker has: " + pinned in caplog.text


@pytest.mark.parametrize("problem", UNREACHABLE)
def test_without_the_registry_and_the_image_the_pull_can_be_tried_again(problem):
    error = refused_image(Registry(problem=problem))
    assert error.code in ("registry_unreachable", "image_pull_interrupted") and error.info.retryable


@pytest.mark.parametrize(
    "problem", [_api_error(404, "manifest unknown"), "manifest unknown", UNREACHABLE[0]], ids=str
)
def test_an_image_that_was_built_on_the_worker_has_to_be_pushed(problem):
    error = refused_image(Registry(held={TAG: held_as()}, problem=problem))
    assert error.code == "image_only_on_worker"
    assert TAG in error.info.message and "Push it to a registry" in error.info.message


def test_a_tag_that_the_registry_lost_is_an_error_even_if_the_worker_has_it():
    """The tag stands for nothing now, so an old image would only hide that."""
    image = held_as(f"{REPOSITORY}@{OLD}")
    error = refused_image(Registry(held={TAG: image}, problem=_api_error(404, "manifest unknown")))
    assert error.code == "image_not_in_registry"


@pytest.mark.parametrize(
    ("problem", "code"),
    [
        ("write /var/lib/docker/tmp/x: no space left on device", "worker_disk_full"),
        ("unauthorized: authentication required", "registry_login_required"),
        ("a layer is private-token-123", "image_pull_failed"),
        (_api_error(403, "denied"), "registry_login_required"),
    ],
)
def test_a_pull_that_fails_says_what_to_do_without_the_words_of_docker(problem, code):
    error = refused_image(Registry(problem=problem))
    assert error.code == code
    assert "private-token-123" not in error.info.message


def test_an_image_for_another_system_is_refused():
    pinned = f"{REPOSITORY}@{OLD}"
    engine = Registry(held={pinned: held_as(pinned, system="windows")})
    assert refused_image(engine, pinned).code == "unsupported_image_os"


def test_what_is_no_name_of_an_image_never_reaches_docker():
    engine = Registry()
    with pytest.raises(ValidationError):
        runtime(engine).fetch_image("--all")
    assert engine.pulls() == []
