# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""onboarding.sh and scripts/: run in a copy of the repository with stub docker/openshell/uv/python3/curl/systemctl.

The stubs record their arguments instead of building images or creating sandboxes, so these tests
check the answers → .env → commands path, not Docker or OpenShell themselves.
"""

import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from khai.apps.config.dotenv import parse_dotenv
from khai.harness.cv.site import CvConfig

ROOT = Path(__file__).resolve().parents[2]  # khai/: the folder onboarding.sh and scripts/ live in
# The uid of the image's user and the gear containers (lib/common.sh GATEWAY_UID): this account's, 1000 for root.
GATEWAY_UID = os.geteuid() or 1000
# System tools the scripts use; the PATH holds only these and the stubs, so a real docker or
# openshell on this machine is never reached.
SYSTEM_TOOLS = (
    "awk", "bash", "basename", "env", "cat", "chgrp", "chmod", "chown", "cp", "date", "dirname", "grep", "head", "id",
    "mkdir", "mktemp", "mv", "od", "rm", "seq", "sleep", "stat", "tail", "tee", "tr",
)
# Each stub logs one line per call: its name and arguments, separated by tabs.
STUB = """#!/bin/bash
printf '%s' "$(basename "$0")" >> "$STUB_LOG"
printf '\\t%s' "$@" >> "$STUB_LOG"
printf '\\n' >> "$STUB_LOG"
"""
# `docker image inspect` prints the uid the image was built for: GATEWAY_UID, as build_image.sh builds
# it, or STUB_IMAGE_UID when set (empty: an image from before the uid label).
IMAGE_UID = """
uid=$EUID; [ "$uid" != 0 ] || uid=1000
if [ "$1 $2" = "image inspect" ]; then echo "${STUB_IMAGE_UID-$uid}"; fi
"""
# No container and no state volume exist yet.
DOCKER = STUB + IMAGE_UID + """
case "$1 $2" in
  "container inspect" | "volume inspect") exit 1 ;;
esac
for argument in "$@"; do
  if [ "$previous" = --env-file ]; then cp "$argument" "$STUB_LOG.env-file"; fi
  previous=$argument
done
"""
OPENSHELL = STUB + """
case "$1 $2" in
  "--version ") echo "openshell 0.1.6" ;;
  "status ") echo "Version: 0.1.6" ;;
  "sandbox get")
    [ "$4" = --policy-only ] || exit 1
    if [ "$STUB_WEAK_POLICY" = yes ]; then echo 'landlock: {compatibility: best_effort}'
    else cat "$STUB_LOG.policy"; fi
    exit ;;
esac
for argument in "$@"; do
  if [ "$previous" = --policy ]; then cp "$argument" "$STUB_LOG.policy"; fi
  previous=$argument
done
"""
# The gateway exits at once: after `sandbox create`, `sandbox get` reports the sandbox in phase Error.
OPENSHELL_EXITED = STUB + """
case "$1 $2" in
  "sandbox get")
    grep -q $'^openshell\\tsandbox\\tcreate' "$STUB_LOG" || exit 1
    printf '  Name: khai-sandbox\\n  Phase: Error\\n  Exit Code: 1\\n' ;;
esac
"""
# The gateway exits at once: after `run`, its container has exited.
DOCKER_EXITED = STUB + IMAGE_UID + """
case "$1 $2" in
  "container inspect")
    grep -q $'^docker\\trun' "$STUB_LOG" || exit 1
    echo "exited (exit code 1)" ;;
esac
"""
# Nothing listens on the gateway's port.
CURL_REFUSED = STUB + "exit 7\n"
# Stand in for the gateway (`uv run --no-sync khai gateway serve`) under gateway_script.
GATEWAY_FAILS = """#!/bin/bash
echo starting
echo "error [invalid_log_setting]: Unknown log level" >&2
exit 3
"""
GATEWAY_RUNS = """#!/bin/bash
trap 'echo stopping; exit 0' TERM
echo ready
while :; do sleep 0.1; done
"""
# The khai console script that uv or pip installs into .venv/bin: records KHAI_ENV_FILE and its arguments.
CLI = """#!/bin/bash
printf 'khai\\tKHAI_ENV_FILE=%s' "$KHAI_ENV_FILE" >> "$STUB_LOG"
printf '\\t%s' "$@" >> "$STUB_LOG"
printf '\\n' >> "$STUB_LOG"
"""
# install_cli.sh runs uv in the checkout; `uv sync` installs the CLI into .venv.
UV = STUB + """
if [ "$1" = sync ]; then mkdir -p .venv/bin && cp "$STUB_CLI" .venv/bin/khai; fi
"""
# Stands in for python3 and for the .venv's python, which `-m venv` copies it to. `-c` prints
# STUB_PYTHON_VERSION (3.12 when unset) and fails below 3.10; `-m pip` works once the folder has pip,
# which `-m venv` and `-m ensurepip` add, and `-m pip install` installs the CLI beside it.
PYTHON = STUB + """
folder=$(dirname "$0")
case "$1 $2" in
  "-c "*) version=${STUB_PYTHON_VERSION:-3.12}; echo "$version"; [ "${version#3.}" -ge 10 ] ;;
  "-m venv") mkdir -p "$3/bin" && cp "$0" "$3/bin/python" && : >"$3/bin/pip" ;;
  "-m ensurepip") : >"$folder/pip" ;;
  "-m pip")
    [ -e "$folder/pip" ] || exit 1
    if [ "$3" = install ]; then cp "$STUB_CLI" "$folder/khai"; fi ;;
esac
"""
API_KEY = "sk-onboarding-secret"
# Stands in for integrations/compute/scripts/setup_worker.sh: records the settings it was run with
# (one per line, those of the last run) and exits with the status in its exit-status file, 0 when there is none.
SETUP_WORKER = """#!/bin/bash
printf 'setup_worker\\n' >> "$STUB_LOG"
: > "$STUB_LOG.worker"
for name in KHAI_TARGET_ROOT KHAI_HOST KHAI_HOST_PORT KHAI_HOST_TLS KHAI_HOST_CA_FILE KHAI_ALLOWED_MOUNT_ROOTS; do
  printf '%s=%s\\n' "$name" "${!name}" >> "$STUB_LOG.worker"
done
status_file="$(dirname "$0")/exit-status"
[ ! -f "$status_file" ] || exit "$(cat "$status_file")"
"""
BIND_MOUNTS = """[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true
"""


class OnboardingTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name) / "khai"
        self.copy_repository()
        self.bin = Path(holder.name) / "bin"
        self.bin.mkdir()
        for tool in SYSTEM_TOOLS:
            (self.bin / tool).symlink_to(shutil.which(tool))
        self.log = Path(holder.name) / "calls.log"
        self.cli = Path(holder.name) / "cli"
        self.cli.write_text(CLI, encoding="utf-8")
        self.cli.chmod(0o755)
        self.home = Path(holder.name) / "home"
        self.home.mkdir()
        self.work = self.home / ".khai" / "working_directory"  # the default working folder

    def copy_repository(self):
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        for name in ("onboarding.sh", ".env.example", "deploy/openshell/policy.yaml"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, self.root / name)
        self.setup_worker = self.root / "integrations/compute/scripts/setup_worker.sh"
        self.setup_worker.parent.mkdir(parents=True)
        self.setup_worker.write_text(SETUP_WORKER, encoding="utf-8")

    def stub(self, name, script=STUB):
        path = self.bin / name
        path.unlink(missing_ok=True)  # a system tool's symlink: replace it, never write through it
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def python_stub(self):
        """``python3`` for the scripts: this test's interpreter, so they read config.yaml with its PyYAML.
        Not a symlink: a venv's Python started through a link outside the venv runs as the base
        interpreter, without the venv's packages, and finds PyYAML only where the system has it."""
        self.stub("python3", f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')

    def install_stubs(self, *, openshell=True):
        self.stub("docker", DOCKER)
        self.stub("uv", UV)
        self.stub("curl")
        if openshell:
            self.stub("openshell", OPENSHELL)
            self.stub("systemctl")

    def environment(self):
        return {"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log), "STUB_CLI": str(self.cli)}

    def onboard(self, *answers, terminal=False):
        command = ["bash", str(self.root / "onboarding.sh")]
        if terminal:  # Bash displays read -p prompts only when stdin is a terminal.
            command = [shutil.which("script"), "-qe", "-c", "bash ./onboarding.sh", "/dev/null"]
        result = subprocess.run(
            command, cwd=self.root,
            input="\n".join(answers) + "\n",
            capture_output=True,
            check=False,
            text=True,
            env=self.environment(),
            timeout=30,
        )
        if (self.root / ".env").exists() and (path := self.settings().get("KHAI_MODEL_CREDENTIALS_FILE")):
            if Path(path).parent.match("/dev/shm/khai-model-keys.*"):
                self.addCleanup(shutil.rmtree, Path(path).parent, True)
        return result

    def inference_keys(self, settings):
        path = Path(settings["KHAI_MODEL_CREDENTIALS_FILE"])
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        if path.name == ".gateway-bootstrap.env":
            self.assertEqual(path.parent, Path(settings["KHAI_WORK_DIR"]))
        else:
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        self.assertNotIn(API_KEY, str(settings))
        return parse_dotenv(path.read_text())


    def script(self, *arguments, **variables):
        return subprocess.run(
            ["bash", str(self.root / "scripts" / arguments[0]), *arguments[1:]],
            capture_output=True,
            check=False,
            text=True,
            env={**self.environment(), **variables},
            timeout=30,
        )

    def gateway_script(self):
        """The script that starts the gateway in the image (lib/common.sh, gateway_script)."""
        return subprocess.run(
            ["bash", "-c", 'source "$1"; gateway_script', "-", str(self.root / "scripts/lib/common.sh")],
            capture_output=True,
            check=True,
            text=True,
            env=self.environment(),
        ).stdout

    def start_gateway_script(self, gateway, logs):
        """Run gateway_script as the image would, with GATEWAY standing in for the gateway."""
        self.stub("uv", gateway)
        process = subprocess.Popen(
            ["bash", "-c", self.gateway_script(), "khai-gateway", str(logs)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=self.environment(),
            start_new_session=True,
        )
        self.addCleanup(self.kill_process_group, process)
        return process

    @staticmethod
    def kill_process_group(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)  # the script and the stand-in gateway, if still running
        except ProcessLookupError:
            pass
        process.stdout.close()
        process.wait()

    def khai_command(self):
        return self.home / ".local" / "bin" / "khai"  # where install_cli.sh puts it without XDG_BIN_HOME

    def run_khai(self, command, *arguments, **variables):
        """Run the khai command the way a user would, from a folder without .env."""
        return subprocess.run(
            [str(command), *arguments],
            capture_output=True,
            check=False,
            text=True,
            cwd=self.home,
            env={**self.environment(), **variables},
            timeout=30,
        )

    def calls(self, tool):
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [line.split("\t")[1:] for line in lines if line.split("\t")[0] == tool]

    def settings(self):
        return parse_dotenv((self.root / ".env").read_text(encoding="utf-8"))

    def bind_mounts_on(self):
        config = self.home / ".config" / "openshell"
        config.mkdir(parents=True)
        (config / "gateway.toml").write_text(BIND_MOUNTS, encoding="utf-8")
        (config / "gateway.env").write_text(f"OPENSHELL_GATEWAY_CONFIG={config / 'gateway.toml'}\n", encoding="utf-8")

    def test_docker_mode_writes_env_runs_the_container_and_installs_the_cli(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "", "")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "docker")
        self.assertEqual(self.inference_keys(settings)["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(settings["KHAI_LLM_MODEL"], "gpt-test")
        self.assertEqual(settings["KHAI_LLM_BASE_URL"], "https://inference-api.nvidia.com/v1/")
        self.assertEqual(settings["KHAI_LLM_MAX_CONTEXT_TOKENS"], "1000000")  # .env.example's limits
        self.assertEqual(settings["KHAI_LLM_MAX_OUTPUT_TOKENS"], "16384")
        self.assertEqual(settings["KHAI_LLM_TIMEOUT_SECONDS"], "240")
        self.assertEqual(settings["KHAI_GATEWAY_PORT"], "8650")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "0.0.0.0")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2333")
        self.assertEqual(settings["KHAI_WORK_DIR"], str(self.work))
        self.assertNotIn("KHAI_CHAT_SYSTEM_PROMPT", settings)  # Intake's base prompt is in its code
        self.assertIn("# --- Worker listener", (self.root / ".env").read_text(encoding="utf-8"))
        self.assertEqual(stat.S_IMODE((self.root / ".env").stat().st_mode), 0o600)
        self.assertIn("/model", result.stdout)

        docker = self.calls("docker")
        build = ["build", "--build-arg", f"SANDBOX_UID={GATEWAY_UID}", "-t", "khai-gateway:v1.0"]
        self.assertIn([*build, "-f", f"{self.root}/Dockerfile", str(self.root)], docker)
        run = next(call for call in docker if call[0] == "run")
        self.assertEqual(run[:5], ["run", "--detach", "--name", "khai-gateway", "--network"])
        self.assertEqual(run[5], "host")
        # The working folder at the same path, written by the gateway with this account's group.
        self.assertIn(f"type=bind,src={self.work},dst={self.work}", run)
        self.assertEqual(run[run.index("--group-add") + 1], str(os.getgid()))
        # The gateway starts through gateway_script, with its logs in the working folder.
        self.assertEqual(run[run.index("--entrypoint") + 1], "bash")
        image = run.index("khai-gateway:v1.0")
        self.assertEqual(run[image + 1 :], ["-c", self.gateway_script(), "khai-gateway", f"{self.work}/logs/gateway"])
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))
        self.assertEqual(self.inference_keys(passed)["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(passed["KHAI_WORKER_LISTENER_PORT"], "2333")
        self.assertEqual(passed["KHAI_WORK_DIR"], str(self.work))
        self.assertEqual(passed["KHAI_DEPLOY_MODE"], "docker")
        self.assertFalse([key for key in passed if key.startswith(("KHAI_SANDBOX_", "KHAI_CONTAINER_"))])
        self.assertEqual(self.calls("uv"), [["sync", "--locked", "--inexact", "--extra", "apps"]])
        self.assertTrue(os.access(self.khai_command(), os.X_OK))
        self.assertIn("Chat:        khai session new", result.stdout)
        self.assertIn(
            f"Logs:        {self.work}/logs/gateway/, one per gateway start; 'scripts/container.sh logs' follows it.",
            result.stdout,
        )
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:8650/v1/user")
        self.assertNotIn(API_KEY, result.stdout + result.stderr)

    def network_defaults(self, **fields):
        template = self.root / ".env.example"
        lines = template.read_text().splitlines()
        template.write_text("\n".join(
            line.split("=", 1)[0] + "=" + fields[line.split("=", 1)[0]]
            if line.split("=", 1)[0] in fields else line for line in lines
        ) + "\n")

    def host_stubs(self, *, socket_pid=123):
        self.network_defaults(KHAI_GATEWAY_PORT="18650", KHAI_WORKER_LISTENER_PORT="12333")
        # No docker or openshell on PATH. Only this user's systemd and its sockets are simulated.
        self.stub("uv", UV)
        self.stub("systemctl", STUB + 'if [ "$2" = show ]; then echo 123; fi\n')
        self.stub("ss", STUB + f'echo \'LISTEN 0 128 127.0.0.1:18650 users:(("khai",pid={socket_pid},fd=4))\'\n')
        self.stub("curl")

    def test_host_gateway_uses_checkout_runtime_private_settings_and_user_systemd(self):
        self.host_stubs()
        result = self.onboard("", "n", "", "test-model", API_KEY, "", "n")  # Enter: host is the default
        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "host")
        self.assertEqual(self.inference_keys(settings)["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(settings["KHAI_LLM_MODEL"], "test-model")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "12333")
        unit = self.home / ".config/systemd/user/khai-gateway.service"
        self.assertIn(f"WorkingDirectory={self.root}/", unit.read_text())
        self.assertIn(".venv/bin/khai gateway serve", unit.read_text())
        unset = next(line for line in unit.read_text().splitlines() if line.startswith("UnsetEnvironment="))
        self.assertNotIn("KHAI_LLM_API_KEY", unset.removeprefix("UnsetEnvironment=").split())
        if shutil.which("systemd-analyze"):
            subprocess.run(["systemd-analyze", "--man=no", "verify", str(unit)], check=True, capture_output=True)
        self.assertNotIn(API_KEY, unit.read_text() + result.stdout + result.stderr + self.log.read_text())
        self.assertTrue((self.work / "data").is_dir())
        self.assertFalse(self.khai_command().exists())
        self.assertIn(["--user", "enable", unit.name], self.calls("systemctl"))
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:18650/v1/user")
        self.assertIn("KHAI_HOST_PORT=12333", result.stdout)

    def test_host_scratch_workspace_waits_for_the_probe_and_requires_only_the_chat_port(self):
        self.host_stubs()
        self.python_stub()
        self.stub("sleep")
        self.stub("ss", STUB + """
if [ "$(grep -c '^ss' "$STUB_LOG")" -gt 60 ]; then
    echo 'LISTEN 0 128 127.0.0.1:18650 users:(("khai",pid=123,fd=4))'
fi
""")
        self.work.mkdir(parents=True)
        (self.work / "config.yaml").write_text(
            "systemconfig: {KHAI_WORKER_LISTENER_ENABLED: false, KHAI_EXECUTION_MODE: scratch}\n"
        )
        (self.root / ".env").write_text(
            f"KHAI_WORK_DIR={self.work}\nKHAI_GATEWAY_PORT=18650\n"
            "KHAI_WORKER_LISTENER_PORT=12333\nKHAI_WORKER_LISTENER_ENABLED=true\n"
        )
        runtime = self.root / ".venv/bin"
        runtime.mkdir(parents=True)
        (runtime / "khai").symlink_to(self.cli)
        result = self.script("host.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls("ss")), 61)
        self.assertTrue(all("18650" in call[-1] for call in self.calls("ss")))

    def test_host_gateway_starts_before_its_local_worker_registers(self):
        self.network_defaults(KHAI_WORKER_LISTENER_ADDRESS="::")
        self.host_stubs()
        worker = self.home / "khai-worker"
        runtime = self.root / ".venv/bin"
        runtime.mkdir(parents=True)
        (runtime / "python").symlink_to(sys.executable)
        self.setup_worker.with_suffix(".py").write_text(
            "from pathlib import Path\nimport sys\n"
            "assert sys.argv[1] == '--claim-root'\n"
            "root = Path(sys.argv[2])\nroot.mkdir()\n(root / '.khai-setup-owner').touch()\n"
        )
        result = self.onboard("host", "y", "", "", "", "")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((worker / "data/data").is_dir())
        self.assertTrue(self.khai_command().is_file())
        self.assertIn("KHAI_HOST_PORT=12333", Path(f"{self.log}.worker").read_text())
        self.assertIn("KHAI_HOST=::1", Path(f"{self.log}.worker").read_text())
        self.assertEqual(self.worker_settings()["KHAI_HOST_TLS"], "false")
        log = self.log.read_text()
        self.assertLess(log.index("systemctl\t--user\tenable"), log.index("setup_worker"))

    def test_another_users_listening_gateway_does_not_count_as_ready(self):
        self.host_stubs(socket_pid=9123)
        self.stub("sleep")
        result = self.onboard("host", "n", "", "", "", "", "n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Check that both ports are free", result.stderr)
        self.assertEqual(self.calls("curl"), [])
        self.assertNotIn(["--user", "enable", "khai-gateway.service"], self.calls("systemctl"))

    def test_gateway_readiness_checks_ownership_of_the_worker_port_too(self):
        self.host_stubs()
        self.stub("ss", STUB + 'if [ "$3" = "sport = :18650" ]; then echo "pid=123,"; else echo "pid=987,"; fi\n')
        self.stub("sleep")
        result = self.onboard("host", "n", "", "", "", "", "n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sport = :12333", [call[-1] for call in self.calls("ss")])
        self.assertEqual(self.calls("curl"), [])

    def test_the_gateway_script_writes_a_log_per_start_and_exits_with_the_gateway(self):
        logs = self.work / "logs" / "gateway"  # missing: the script creates it

        gateway = self.start_gateway_script(GATEWAY_FAILS, logs)
        output, _ = gateway.communicate(timeout=30)

        self.assertEqual(gateway.returncode, 3)
        self.assertEqual(output, "starting\nerror [invalid_log_setting]: Unknown log level\n")  # the console
        [log] = logs.iterdir()
        self.assertRegex(log.name, r"^\d{8}T\d{6}Z\.log$")  # its start time, UTC
        self.assertEqual(log.read_text(encoding="utf-8"), output)

    def test_stopping_the_gateway_script_stops_the_gateway_and_logs_its_last_lines(self):
        logs = self.work / "logs" / "gateway"
        gateway = self.start_gateway_script(GATEWAY_RUNS, logs)
        deadline = time.monotonic() + 10
        while not any("ready" in log.read_text(encoding="utf-8") for log in logs.glob("*.log")):
            self.assertLess(time.monotonic(), deadline, "the gateway did not start")
            time.sleep(0.05)

        gateway.send_signal(signal.SIGTERM)  # as `openshell sandbox stop` or `docker stop` do
        gateway.communicate(timeout=15)

        self.assertEqual(gateway.returncode, 0)
        [log] = logs.glob("*.log")
        self.assertEqual(log.read_text(encoding="utf-8"), "ready\nstopping\n")

    def test_a_gateway_that_exits_in_the_sandbox_is_reported_with_the_end_of_its_log(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n").returncode, 0)
        self.log.unlink()
        self.stub("openshell", OPENSHELL_EXITED)
        self.stub("curl", CURL_REFUSED)
        logs = self.work / "logs" / "gateway"
        (logs / "20000101T000000Z.log").write_text("an earlier start\n", encoding="utf-8")
        log = logs / "29991231T235959Z.log"  # this start's
        log.write_text("starting\nerror [invalid_log_setting]: Unknown log level\n", encoding="utf-8")

        result = self.script("sandbox.sh", "create")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(self.calls("curl")), 1)  # no minute of waiting for a gateway that exited
        self.assertIn("Sandbox khai-sandbox:\n  Phase: Error\n  Exit Code: 1\n", result.stderr)
        self.assertIn(
            f"The gateway's last output ({log}):\n  starting\n  error [invalid_log_setting]: Unknown log level\n"
            f"Full log: {log}\n",
            result.stderr,
        )
        self.assertNotIn("an earlier start", result.stderr)
        self.assertIn("error: the gateway exited before it answered at http://127.0.0.1:8650/v1/user", result.stderr)

    def test_a_gateway_container_that_exits_is_reported_with_the_end_of_its_log(self):
        self.install_stubs(openshell=False)
        self.assertEqual(self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n").returncode, 0)
        self.log.unlink()
        self.stub("docker", DOCKER_EXITED)
        self.stub("curl", CURL_REFUSED)
        log = self.work / "logs" / "gateway" / "29991231T235959Z.log"
        log.write_text("error [invalid_log_setting]: Unknown log level\n", encoding="utf-8")

        result = self.script("container.sh", "run")

        self.assertEqual(result.returncode, 1)
        self.assertIn("Container khai-gateway: exited (exit code 1)\n", result.stderr)
        self.assertIn(f"  error [invalid_log_setting]: Unknown log level\nFull log: {log}\n", result.stderr)

    def test_sandbox_logs_follows_the_newest_gateway_log(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n").returncode, 0)
        self.stub("tail")
        logs = self.work / "logs" / "gateway"

        result = self.script("sandbox.sh", "logs")

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"no gateway log in {logs} yet", result.stderr)

        for name in ("20261117T090000Z.log", "20261118T081417Z.log"):
            (logs / name).write_text("...\n", encoding="utf-8")
        result = self.script("sandbox.sh", "logs")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls("tail"), [["-n", "100", "-f", str(logs / "20261118T081417Z.log")]])

    def test_env_values_reach_the_gateway_as_its_own_env_parser_reads_them(self):
        self.install_stubs(openshell=False)
        self.assertEqual(self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n").returncode, 0)
        lines = (
            "KHAI_LOG_LEVELS=khai.harness=DEBUG,uvicorn.access=WARNING   # per-logger levels\n"
            'KHAI_TEST_QUOTED="kept # inside quotes"\n'
            "KHAI_TEST_HASH=no#comment\n"
        )
        with (self.root / ".env").open("a", encoding="utf-8") as env:
            env.write(lines)

        self.assertEqual(self.script("container.sh", "run").returncode, 0)

        expected = parse_dotenv(lines)
        self.assertEqual(expected["KHAI_LOG_LEVELS"], "khai.harness=DEBUG,uvicorn.access=WARNING")
        env_file = Path(f"{self.log}.env-file").read_text(encoding="utf-8")
        passed = dict(line.split("=", 1) for line in env_file.splitlines())  # Docker reads values verbatim
        self.assertEqual({key: passed[key] for key in expected}, expected)

    def test_the_khai_command_runs_this_checkout_with_its_env_file_from_any_folder(self):
        self.install_stubs(openshell=False)
        checkout = self.root.parent / "it's a \"checkout\" $HOME" / "khai"  # quoted in the command
        checkout.parent.mkdir()
        self.root = self.root.rename(checkout)

        result = self.script("install_cli.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls("uv"), [["sync", "--locked", "--inexact", "--extra", "apps"]])
        command = self.khai_command()
        self.assertTrue(os.access(command, os.X_OK))
        self.assertIn(f"{command.parent} is not on PATH yet", result.stdout)
        self.assertEqual(self.run_khai(command, "session", "list").returncode, 0)
        # An env file named in the environment wins.
        self.assertEqual(self.run_khai(command, "session", "show", "abc", KHAI_ENV_FILE="/srv/other.env").returncode, 0)
        self.assertEqual(
            self.calls("khai"),
            [[f"KHAI_ENV_FILE={checkout}/.env", "session", "list"], ["KHAI_ENV_FILE=/srv/other.env", "session", "show", "abc"]],
        )

        # Run again with the command's folder on PATH: the script replaces its own command.
        result = self.script("install_cli.sh", PATH=f"{command.parent}:{self.bin}")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Installed the khai command: {command} (runs the CLI from any folder)", result.stdout)
        self.assertNotIn("was not written by this script", result.stderr)

    def test_without_uv_python_creates_the_venv_and_pip_installs_the_cli(self):
        self.stub("python3", PYTHON)
        folder = self.home / "bin"

        result = self.script("install_cli.sh", XDG_BIN_HOME=str(folder))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("uv is not installed; installing with Python and pip.", result.stdout)
        self.assertIn(["-m", "venv", str(self.root / ".venv")], self.calls("python3"))
        self.assertEqual(self.calls("python")[-1], ["-m", "pip", "install", "--disable-pip-version-check", "-e", ".[apps]"])
        self.assertIn("pip does not follow uv.lock", result.stderr)
        self.assertFalse(self.khai_command().exists())  # XDG_BIN_HOME instead of ~/.local/bin
        self.assertEqual(self.run_khai(folder / "khai", "session", "list").returncode, 0)
        self.assertEqual(self.calls("khai"), [[f"KHAI_ENV_FILE={self.root}/.env", "session", "list"]])

    def test_pip_can_be_chosen_over_uv_and_adds_pip_to_a_venv_made_by_uv(self):
        self.install_stubs(openshell=False)
        self.stub("python3", PYTHON)
        venv = self.root / ".venv" / "bin"
        venv.mkdir(parents=True)
        shutil.copy2(self.bin / "python3", venv / "python")  # as uv makes it: without pip

        result = self.script("install_cli.sh", "--pip")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls("uv"), [])
        self.assertEqual(self.calls("python3"), [])  # the existing .venv is kept
        self.assertEqual(
            [call[:3] for call in self.calls("python")][1:],
            [["-m", "pip", "--version"], ["-m", "ensurepip", "--upgrade"], ["-m", "pip", "install"]],
        )
        self.assertTrue(os.access(self.khai_command(), os.X_OK))

    def test_the_cli_needs_uv_or_python_3_10_or_later(self):
        result = self.script("install_cli.sh")

        self.assertEqual(result.returncode, 1)
        self.assertIn("python3 was not found; the CLI needs Python 3.10 or later", result.stderr)

        self.stub("python3", PYTHON)
        result = self.script("install_cli.sh", STUB_PYTHON_VERSION="3.9")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the CLI needs Python 3.10 or later; python3 is 3.9", result.stderr)
        self.assertFalse((self.root / ".venv").exists())
        self.assertFalse(self.khai_command().exists())

        result = self.script("install_cli.sh", "--uv")

        self.assertEqual(result.returncode, 1)
        self.assertIn("usage: scripts/install_cli.sh [--pip|--venv-only]", result.stderr)

    def test_a_khai_command_this_script_did_not_write_is_left_alone(self):
        self.install_stubs(openshell=False)
        command = self.khai_command()
        command.parent.mkdir(parents=True)
        command.write_text("#!/bin/sh\necho another khai\n", encoding="utf-8")

        result = self.script("install_cli.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(command.read_text(encoding="utf-8"), "#!/bin/sh\necho another khai\n")
        self.assertIn(f"{command} was not written by this script", result.stderr)

    def test_the_working_folder_is_prepared_for_the_gateway_a_local_worker_and_the_containers(self):
        self.network_defaults(KHAI_WORKER_LISTENER_PORT="2444")
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in (self.work, self.work / "data", self.work / "models", self.work / "logs", self.work / "logs/gateway"):
            mode = folder.stat().st_mode
            self.assertTrue(mode & stat.S_ISGID and mode & stat.S_IWGRP, (folder, oct(mode)))
            self.assertEqual(folder.stat().st_gid, os.getgid())
        self.assertFalse((self.work / "site.json").exists())  # only an admin writes one
        # Without one, the containers run as this account, as the gateway does.
        execution = CvConfig.load(self.work).gear_execution
        self.assertEqual(execution.container_user, f"{GATEWAY_UID}:{os.getgid()}")
        self.assertIn("KHAI_HOST=<address of this machine> KHAI_HOST_PORT=2444", result.stdout)

        (self.work / "site.json").write_text('{"cv_defaults": {}}\n', encoding="utf-8")
        self.assertEqual(self.script("container.sh", "run").returncode, 0)
        self.assertEqual((self.work / "site.json").read_text(encoding="utf-8"), '{"cv_defaults": {}}\n')  # kept

    def worker_settings(self):
        return parse_dotenv(Path(f"{self.log}.worker").read_text(encoding="utf-8"))

    def test_a_worker_on_this_machine_shares_its_data_folder_with_the_gateway(self):
        self.network_defaults(KHAI_WORKER_LISTENER_ADDRESS="10.1.2.3")
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "y", "", "gpt-test", API_KEY, "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        worker = self.home / "khai-worker"
        shared = str(worker / "data")
        self.assertEqual(
            self.worker_settings(),
            {
                "KHAI_TARGET_ROOT": str(worker),  # the worker's working directory
                "KHAI_HOST": "10.1.2.3",  # the forward of the sandbox's worker listener
                "KHAI_HOST_PORT": "2333",
                "KHAI_HOST_TLS": "false",
                "KHAI_HOST_CA_FILE": "",
                "KHAI_ALLOWED_MOUNT_ROOTS": "",
            },
        )
        self.assertEqual(self.settings()["KHAI_WORK_DIR"], shared)  # not asked: the worker's data folder
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        mounts = json.loads(create[create.index("--driver-config-json") + 1])["docker"]["mounts"]
        self.assertEqual(mounts, [
            {"type": "bind", "source": shared, "target": shared, "read_only": False},
        ])
        # Setup claims an empty folder, so the worker is installed before the gateway creates its files.
        order = [line.split("\t")[:3] for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertLess(order.index(["setup_worker"]), order.index(["openshell", "sandbox", "create"]))
        self.assertIn(f"GPU worker:  installed in {worker}, sharing {shared} with the gateway.", result.stdout)
        self.assertNotIn("another machine", result.stdout)

    def test_a_worker_on_this_machine_needs_no_login(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "y", "", "gpt-test", API_KEY, "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.home.rglob("worker-*")), [])  # neither a token nor keys
        self.assertNotIn("token", result.stdout)
        self.assertIn("khai worker list", result.stdout)

    def encrypted_channel(self):
        self.network_defaults(
            KHAI_WORKER_LISTENER_CERTIFICATE="channel.pem", KHAI_WORKER_LISTENER_KEY="channel.key"
        )

    def test_on_an_encrypted_channel_the_worker_here_keeps_the_certificate_that_it_has(self):
        self.install_stubs(openshell=False)
        self.encrypted_channel()
        worker = self.home / "khai-worker"
        worker.mkdir()
        (worker / "host-ca.pem").write_text("the copy of an earlier setup", encoding="ascii")

        result = self.onboard("n", "y", "", "gpt-test", API_KEY, "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        given = self.worker_settings()
        self.assertEqual((given["KHAI_HOST_TLS"], given["KHAI_HOST_CA_FILE"]), ("true", ""))
        settings = self.settings()
        self.assertEqual(settings["KHAI_WORKER_LISTENER_CERTIFICATE"], "channel.pem")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_KEY"], "channel.key")
        gateway = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))
        self.assertEqual(gateway["KHAI_WORKER_LISTENER_CERTIFICATE"], "channel.pem")

    def test_on_an_encrypted_channel_a_worker_here_needs_a_certificate(self):
        self.install_stubs(openshell=False)
        self.encrypted_channel()

        result = self.onboard("n", "y", "", "gpt-test", API_KEY, "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("run ./onboarding.sh again with KHAI_HOST_CA_FILE=<certificate>", result.stderr)
        self.assertFalse(Path(f"{self.log}.worker").exists())

    def test_on_an_encrypted_channel_the_command_for_another_machine_names_the_certificate(self):
        self.install_stubs(openshell=False)
        self.encrypted_channel()

        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "KHAI_HOST_PORT=2333 KHAI_HOST_TLS=true KHAI_HOST_CA_FILE=<certificate>"
            " bash khai/integrations/compute/scripts/setup_worker.sh",
            result.stdout,
        )

    def test_a_worker_on_a_listener_of_every_interface_dials_loopback(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "", "", "gpt-test", API_KEY, "n")  # Enter installs the local worker

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.worker_settings()
        self.assertEqual((settings["KHAI_HOST"], settings["KHAI_HOST_PORT"]), ("127.0.0.1", "2333"))
        run = next(call for call in self.calls("docker") if call[0] == "run")
        shared = self.home / "khai-worker" / "data"
        self.assertIn(f"type=bind,src={shared},dst={shared}", run)

    def test_a_failed_worker_setup_stops_before_the_gateway_is_built(self):
        self.install_stubs(openshell=False)
        (self.setup_worker.parent / "exit-status").write_text("1", encoding="utf-8")

        result = self.onboard("n", "y", "", "gpt-test", API_KEY, "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the worker setup stopped", result.stderr)
        self.assertIn("run ./onboarding.sh again", result.stderr)
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])
        self.assertFalse((self.home / "khai-worker" / "data").exists())  # a new run finds the folder as it was

    def test_without_a_worker_here_the_command_for_another_machine_is_printed(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(Path(f"{self.log}.worker").exists())
        self.assertIn(
            "KHAI_TARGET_ROOT=$HOME/khai-worker KHAI_HOST=<address of this machine> KHAI_HOST_PORT=2333"
            " bash khai/integrations/compute/scripts/setup_worker.sh",
            result.stdout,
        )
        self.assertIn("Every machine that reaches port 2333 can register as a worker", result.stdout)
        self.assertIn("the gateway sends it the files of a plan", result.stdout)

    def test_the_working_folder_must_be_absolute_and_outside_this_checkout(self):
        self.install_stubs(openshell=False)

        chosen = self.home / "work"
        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "relative/work", str(self.root.parent), "/srv/a,b", f"{chosen}/", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("relative/work is not an absolute path", result.stderr)
        self.assertIn(f"{self.root.parent} is a folder holding this checkout", result.stderr)
        self.assertIn("/srv/a,b is a path with a quote, backslash, comma or colon", result.stderr)
        self.assertEqual(self.settings()["KHAI_WORK_DIR"], str(chosen))
        self.assertTrue((chosen / "data").is_dir())

    def test_restart_uses_workspace_ports_and_replaces_old_openshell_forwards(self):
        self.install_stubs()
        self.python_stub()
        self.work.mkdir(parents=True)
        (self.root / ".env").write_text(
            f"KHAI_WORK_DIR={self.work}\nKHAI_SANDBOX_NAME=test\n"
            "KHAI_SANDBOX_POLICY_FILE=deploy/openshell/policy.yaml\nKHAI_GATEWAY_PORT=8650\n"
            "KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1\nKHAI_WORKER_LISTENER_PORT=2333\n"
        )
        (self.work / "config.yaml").write_text(
            "systemconfig: {KHAI_GATEWAY_PORT: 9123, KHAI_WORKER_LISTENER_ADDRESS: '::1', "
            "KHAI_WORKER_LISTENER_PORT: 2444}\n"
        )
        (self.work / ".gateway-address.env").write_text("KHAI_GATEWAY_PORT=8650\nKHAI_WORKER_LISTENER_PORT=2333\n")
        result = self.script("sandbox.sh", "start")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.calls("openshell")
        for old in ("8650", "2333"):
            self.assertIn(["forward", "stop", old, "test"], commands)
        for new in ("127.0.0.1:9123", "[::1]:2444"):
            self.assertIn(["forward", "start", new, "test", "-d"], commands)

    def worker_gateway(self, *, saved=False, gpu=False):
        self.install_stubs()
        self.python_stub()
        self.work.mkdir(parents=True)
        settings = {
            "KHAI_CPU_WORKER_ID": "cpu-worker",
            "KHAI_CPU_TARGET_ID": "cpu-target",
            "KHAI_CPU_WORKER_SHA256": "d" * 64,
            "KHAI_CPU_IMAGE": "registry.invalid/cpu@sha256:" + "c" * 64,
            "KHAI_CPU_TLS_CA": str(self.work / "ca.pem"),
            "KHAI_CPU_TLS_KEY": str(self.work / "gateway.key"),
            "KHAI_CPU_TLS_CERT": str(self.work / "gateway.pem"),
            "KHAI_EXECUTION_MODE": "openshell-cpu",
        }
        if gpu:
            self.work.chmod(0o700)
            settings = {key.replace("_CPU_", "_GPU_"): value for key, value in settings.items()}
            settings.update(
                KHAI_EXECUTION_MODE="openshell-gpu",
                KHAI_CV_ENABLED="false",
                KHAI_GPU_WORKER_ID="gpu-worker",
                KHAI_GPU_TARGET_ID="gpu-target",
                KHAI_GPU_MAP=json.dumps({"2": "GPU-11111111-2222-3333-4444-555555555555"}),
                KHAI_EXECUTION_GPU_ROOT=str(self.work / "gpu-scripts"),
                KHAI_EXECUTION_GPU_IMAGE=settings.pop("KHAI_GPU_IMAGE"),
            )
        for name in ("ca.pem", "gateway.pem", "gateway.key"):
            (self.work / name).write_text("test-credentials-never-log")
            (self.work / name).chmod(0o600)
        initial = (
            f"KHAI_WORK_DIR={self.work}\nKHAI_SANDBOX_NAME=test\nKHAI_DEPLOY_MODE=openshell\n"
            "KHAI_SANDBOX_POLICY_FILE=deploy/openshell/policy.yaml\nKHAI_GATEWAY_PORT=8650\n"
            "KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1\nKHAI_WORKER_LISTENER_PORT=2333\nKHAI_CV_ENABLED=false\n"
        )
        if saved:
            initial += "KHAI_EXECUTION_MODE=auto\n"
            (self.work / "config.yaml").write_text(yaml.safe_dump({"systemconfig": settings}))
        else:
            initial += "".join(f"{name}={value}\n" for name, value in settings.items())
        (self.root / ".env").write_text(initial)
        return settings

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_saved_openshell_gpu_passes_devices_and_pinned_image_and_requires_hard_landlock(self):
        settings = self.worker_gateway(saved=True, gpu=True)
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        passed = dict(create[i + 1].split("=", 1) for i, word in enumerate(create) if word == "--env")
        self.assertEqual({key: passed[key] for key in settings}, settings)
        self.assertNotIn("test-credentials-never-log", self.log.read_text() + result.stdout + result.stderr)
        policy = yaml.safe_load(Path(f"{self.log}.policy").read_text())
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")
        self.assertIn(str(self.work), policy["filesystem_policy"]["read_write"])
        result = self.script("sandbox.sh", "start", STUB_WEAK_POLICY="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("hard_requirement", result.stderr)
        self.assertNotIn(["sandbox", "start", "test"], self.calls("openshell"))

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_unified_openshell_launcher_preserves_pins_and_checks_routes_before_replacement(self):
        from test_unified_gateway import _env, _inventory, _write

        self.worker_gateway(saved=True)
        self.work.chmod(0o700)
        inventory = _inventory(self.work)
        settings = _env(self.work)
        settings.pop("KHAI_CV_KNOWLEDGE")
        config = self.work / "config.yaml"

        def create(**changes):
            config.write_text(yaml.safe_dump({"systemconfig": {**settings, **changes}}))
            return self.script("sandbox.sh", "create", PYTHONPATH=str(ROOT.parent))

        for field, value in (
            ("KHAI_EXECUTION_TLS_KEY", "private-never-print"), ("KHAI_CV_ENABLED", "true"),
            ("KHAI_EXECUTION_GPU_ROOT", str(self.work)), ("KHAI_EXECUTION_GPU_IMAGE", "image:latest"),
            ("KHAI_EXECUTION_TARGET_ROOT", "/legacy"), ("KHAI_WORKER_LISTENER_ENABLED", "false"),
        ):
            result = create(**{field: value})
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("private-never-print", result.stdout + result.stderr)
        inventory["workers"]["edge"]["certificate_sha256"] = "b" * 64
        _write(self.work, inventory)
        self.assertNotEqual(create().returncode, 0)
        self.assertEqual(self.calls("openshell"), [])
        _inventory(self.work)
        result = create()
        self.assertEqual(result.returncode, 0, result.stderr)
        call = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        passed = dict(call[i + 1].split("=", 1) for i, word in enumerate(call) if word == "--env")
        self.assertEqual({key: passed[key] for key in settings}, settings)
        self.assertNotIn("b" * 64, str(call))
        self.assertEqual(stat.S_IMODE(self.work.stat().st_mode), 0o700)
        self.assertFalse((self.work / "site.json").exists())
        policy = yaml.safe_load(Path(f"{self.log}.policy").read_text())
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")
        with (self.root / ".env").open("a") as env:
            env.write("KHAI_EXECUTION_MODE=openshell\n")
        self.assertNotEqual(create(KHAI_EXECUTION_MODE="auto").returncode, 0)
        self.assertEqual(sum(c[:2] == ["sandbox", "create"] for c in self.calls("openshell")), 1)

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_trusted_ws_launcher_keeps_enrollment_and_hard_landlock(self):
        from test_unified_gateway import _inventory, _write, _ws_env

        self.worker_gateway(saved=True)
        self.work.chmod(0o700)
        settings = _ws_env(self.work)
        config = self.work / "config.yaml"
        inventory = _inventory(self.work)

        def create(**changes):
            config.write_text(yaml.safe_dump({"systemconfig": {**settings, **changes}}))
            return self.script("sandbox.sh", "create", PYTHONPATH=str(ROOT.parent))

        self.assertNotEqual(create().returncode, 0)  # pinned inventory
        for worker in inventory["workers"].values():
            worker.pop("certificate_sha256")
        _write(self.work, inventory)
        for field, value in (
            ("KHAI_WORKER_TRANSPORT", "unknown"), ("KHAI_WORKER_TRANSPORT", "mtls"),
            ("KHAI_EXECUTION_TLS_KEY", "/private-never-log"), ("KHAI_CPU_WORKER_SHA256", "a" * 64),
        ):
            result = create(**{field: value})
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("private-never-log", result.stdout + result.stderr)
        self.assertEqual(self.calls("openshell"), [])
        result = create()
        self.assertEqual(result.returncode, 0, result.stderr)
        call = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        self.assertIn("KHAI_WORKER_TRANSPORT=ws", call)
        self.assertNotIn("_TLS_", str(call))
        policy = yaml.safe_load(Path(f"{self.log}.policy").read_text())
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")
        with (self.root / ".env").open("a") as env:
            env.write("KHAI_WORKER_TRANSPORT=mtls\n")
        self.assertNotEqual(create().returncode, 0)
        self.assertEqual(sum(c[:2] == ["sandbox", "create"] for c in self.calls("openshell")), 1)

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_ws_launcher_keeps_gpu_selection_and_target_enrollment(self):
        from test_openshell_targets import _env, _inventory

        settings = self.worker_gateway(gpu=True, saved=True)
        config = self.work / "config.yaml"

        def create():
            selected = {k: v for k, v in settings.items() if "_TLS_" not in k and not k.endswith("_SHA256")}
            selected["KHAI_WORKER_TRANSPORT"] = "ws"
            config.write_text(yaml.safe_dump({"systemconfig": selected}))
            return self.script("sandbox.sh", "create", PYTHONPATH=str(ROOT.parent))

        result = create()
        self.assertEqual(result.returncode, 0, result.stderr)
        root = self.work / "targets"
        inventory = _inventory(root)
        settings = _env(root)
        self.assertNotEqual(create().returncode, 0)
        for member in inventory["workers"].values():
            member.pop("certificate_sha256")
        (root / "targets.json").write_text(json.dumps(inventory))
        result = create()
        self.assertEqual(result.returncode, 0, result.stderr)
        created = [call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"]]
        self.assertEqual(len(created), 2)
        self.assertIn("KHAI_GPU_MAP=", str(created[0]))
        for call in created:
            self.assertIn("KHAI_WORKER_TRANSPORT=ws", call)
            self.assertNotIn("_TLS_", str(call))

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_openshell_targets_preserve_private_inventory_and_reject_invalid_launch(self):
        from test_openshell_targets import _env, _inventory

        self.worker_gateway(saved=True)
        self.work.chmod(0o700)
        root = self.work / "targets"
        _inventory(root)
        settings = _env(root)
        config = self.work / "config.yaml"

        def create(**changes):
            config.write_text(yaml.safe_dump({"systemconfig": {**settings, **changes}}))
            return self.script("sandbox.sh", "create", PYTHONPATH=str(ROOT.parent))

        for field, value in (
            ("KHAI_TARGET_TLS_KEY", "key-never-log"), ("KHAI_CV_ENABLED", "true"),
            ("KHAI_WORKER_LISTENER_ENABLED", "false"), ("KHAI_GPU_WORKER_ID", "another"),
            ("KHAI_EXECUTION_TARGET_ROOT", str(self.work.parent)),
        ):
            result = create(**{field: value})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(field, result.stderr)
            self.assertNotIn("key-never-log", result.stderr)
        inventory = root / "targets.json"
        original = inventory.read_text()
        inventory.write_text(original.replace("khai.targets.v3", "khai.targets.v2"))
        result = create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("v3 inventory", result.stderr)
        self.assertEqual(self.calls("openshell"), [])
        inventory.write_text(original)
        result = create()
        self.assertEqual(result.returncode, 0, result.stderr)
        call = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        passed = dict(call[i + 1].split("=", 1) for i, word in enumerate(call) if word == "--env")
        self.assertEqual({key: passed[key] for key in settings}, settings)
        self.assertNotIn("b" * 64, str(call))
        self.assertEqual(stat.S_IMODE(self.work.stat().st_mode), 0o700)
        policy = yaml.safe_load(Path(f"{self.log}.policy").read_text())
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_gpu_grants_keep_workspace_private_without_initializing_cv(self):
        self.worker_gateway(gpu=True)
        self.work.rename(self.work.with_name("previous"))
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in (self.work, self.work / "logs/gateway"):
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        for name in ("data", "models"):
            self.assertFalse((self.work / name).exists())
        self.assertFalse((self.work / "site.json").exists())
        result = self.script("sandbox.sh", "start")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(stat.S_IMODE(self.work.stat().st_mode), 0o700)
        self.work.chmod(0o770)
        for command in ("create", "start"):
            result = self.script("sandbox.sh", command)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("0700", result.stderr)
        self.assertEqual(self.calls("openshell").count(["sandbox", "start", "test"]), 1)
        self.assertEqual(sum(call[:2] == ["sandbox", "create"] for call in self.calls("openshell")), 1)

    def test_openshell_gpu_rejects_invalid_settings_and_workspace_downgrades_before_creation(self):
        self.worker_gateway(gpu=True)
        for key, value in (
            ("KHAI_GPU_TLS_KEY", "secret-never-log"),
            ("KHAI_CPU_WORKER_ID", "cpu-worker"),
            ("KHAI_GPU_MAP", '{"0":"all"}'),
            ("KHAI_GPU_MAP", '{"0":"GPU-11111111-2222-3333-4444-555555555555",'
                             '"0":"GPU-22222222-2222-3333-4444-555555555555"}'),
            ("KHAI_WORKER_LISTENER_ENABLED", "false"),
            ("KHAI_EXECUTION_GPU_ROOT", str(self.work / ".." / "outside")),
            ("KHAI_EXECUTION_GPU_IMAGE", ""),
            ("KHAI_EXECUTION_MODE", "scratch"),
        ):
            with self.subTest(key=key):
                (self.work / "config.yaml").write_text(yaml.safe_dump({"systemconfig": {key: value}}))
                result = self.script("sandbox.sh", "create")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(key, result.stderr)
                self.assertNotIn("secret-never-log", result.stdout + result.stderr)
                self.assertEqual(self.calls("openshell"), [])

    def test_dedicated_script_worker_cannot_replace_a_managed_workflow_worker(self):
        self.worker_gateway(gpu=True)
        (self.work / "config.yaml").write_text(yaml.safe_dump({"systemconfig": {"KHAI_CV_ENABLED": "true"}}))
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("KHAI_CV_ENABLED", result.stderr)
        self.assertFalse((self.work / "site.json").exists())
        self.assertEqual(self.calls("openshell"), [])

    def test_openshell_cpu_requires_hard_landlock_and_keeps_key_contents_private(self):
        settings = self.worker_gateway()
        policy_file = self.root / "deploy/openshell/policy.yaml"
        original = policy_file.read_text()
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.calls("openshell")
        create = next(call for call in commands if call[:2] == ["sandbox", "create"])
        passed = dict(create[i + 1].split("=", 1) for i, word in enumerate(create) if word == "--env")
        self.assertEqual({key: passed[key] for key in settings}, settings)
        self.assertEqual(passed["KHAI_DEPLOY_MODE"], "openshell")
        self.assertNotIn("test-credentials-never-log", self.log.read_text() + result.stdout + result.stderr)
        policy = yaml.safe_load(Path(f"{self.log}.policy").read_text())
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")
        self.assertIn(str(self.work), policy["filesystem_policy"]["read_write"])
        self.assertEqual(policy["process"]["run_as_group"], str(os.getgid()))
        self.assertEqual(policy_file.read_text(), original)
        self.assertIn(["sandbox", "get", "test", "--policy-only"], commands)
        result = self.script("sandbox.sh", "start")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_saved_openshell_cpu_requires_verified_policy_before_any_forward(self):
        settings = self.worker_gateway(saved=True)
        result = self.script("sandbox.sh", "create", STUB_WEAK_POLICY="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("hard_requirement", result.stderr)
        commands = self.calls("openshell")
        create = next(call for call in commands if call[:2] == ["sandbox", "create"])
        self.assertIn("KHAI_EXECUTION_MODE=openshell-cpu", create)
        self.assertIn(f"KHAI_CPU_TLS_KEY={settings['KHAI_CPU_TLS_KEY']}", create)
        self.assertIn(["sandbox", "stop", "test"], commands)
        self.assertFalse([call for call in commands if call[:2] == ["forward", "start"]])
        result = self.script("sandbox.sh", "start", STUB_WEAK_POLICY="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(["sandbox", "start", "test"], self.calls("openshell"))

    def test_workspace_cannot_silently_downgrade_explicit_cpu_execution(self):
        self.worker_gateway()
        (self.work / "config.yaml").write_text("systemconfig: {KHAI_EXECUTION_MODE: scratch}\n")
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config.yaml", result.stderr)
        self.assertEqual(self.calls("openshell"), [])

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_saved_cpu_session_preserves_private_workspace_on_create_and_restart(self):
        settings = self.worker_gateway(saved=True)
        self.work.chmod(0o700)
        settings["KHAI_CPU_WORKSPACE"] = "session"
        (self.work / "config.yaml").write_text(yaml.safe_dump({"systemconfig": settings}))
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        self.assertIn("KHAI_CPU_WORKSPACE=session", create)
        for folder in (self.work, self.work / "logs/gateway"):
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertFalse((self.work / "data").exists())
        self.assertFalse((self.work / "site.json").exists())
        result = self.script("sandbox.sh", "start")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.work.chmod(0o770)
        result = self.script("sandbox.sh", "start")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("0700", result.stderr)
        self.assertEqual(self.calls("openshell").count(["sandbox", "start", "test"]), 1)

    @unittest.skipIf(os.geteuid() == 0, "OpenShell runs as an unprivileged account")
    def test_cpu_session_creates_private_workspace_and_refuses_links(self):
        self.worker_gateway()
        with (self.root / ".env").open("a") as env:
            env.write("KHAI_CPU_WORKSPACE=session\n")
        self.work.rename(self.work.with_name("previous"))
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(stat.S_IMODE(self.work.stat().st_mode), 0o700)
        prior = self.work.rename(self.work.with_name("prior"))
        self.work.symlink_to(prior)
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("0700", result.stderr)
        self.assertEqual(sum(call[:2] == ["sandbox", "create"] for call in self.calls("openshell")), 1)

    def test_cpu_session_refuses_unsafe_roots_and_saved_mode_changes_before_creation(self):
        self.worker_gateway()
        with (self.root / ".env").open("a") as env:
            env.write("KHAI_CPU_WORKSPACE=session\n")
        self.work.chmod(0o750)
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("0700", result.stderr)
        self.assertEqual(stat.S_IMODE(self.work.stat().st_mode), 0o750)
        self.work.chmod(0o700)
        (self.work / "config.yaml").write_text("systemconfig: {KHAI_CPU_WORKSPACE: disposable}\n")
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("KHAI_CPU_WORKSPACE=session", result.stderr)
        self.assertEqual(self.calls("openshell"), [])

    def test_openshell_cpu_refuses_inline_tls_key_before_sandbox_creation(self):
        self.worker_gateway()
        with (self.root / ".env").open("a") as env:
            env.write("KHAI_CPU_TLS_KEY=secret-never-forward\n")
        result = self.script("sandbox.sh", "create")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("KHAI_CPU_TLS_KEY", result.stderr)
        self.assertNotIn("secret-never-forward", result.stdout + result.stderr)
        self.assertEqual(self.calls("openshell"), [])

    def test_openshell_mode_creates_the_sandbox_with_both_forwards(self):
        self.network_defaults(KHAI_WORKER_LISTENER_ADDRESS="10.1.2.3")
        self.install_stubs()

        result = self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "y", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "openshell")
        self.assertEqual(settings["KHAI_SANDBOX_NAME"], "khai-sandbox")
        self.assertEqual(settings["KHAI_SANDBOX_POLICY_FILE"], "deploy/openshell/policy.yaml")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "10.1.2.3")

        openshell = self.calls("openshell")
        create = next(call for call in openshell if call[:2] == ["sandbox", "create"])
        self.assertEqual(create[2:7], ["--name", "khai-sandbox", "--from", "khai-gateway:v1.0", "--policy"])
        command = create.index("--")
        self.assertEqual(create[command - 1], "--detach")
        # The gateway starts through gateway_script, with its logs in the working folder.
        self.assertEqual(
            create[command + 1 :], ["bash", "-c", self.gateway_script(), "khai-gateway", f"{self.work}/logs/gateway"]
        )
        passed = dict(create[index + 1].split("=", 1) for index, word in enumerate(create) if word == "--env")
        # Inside the sandbox the listener binds every interface; the forward binds the chosen one.
        self.assertEqual(passed["KHAI_WORKER_LISTENER_ADDRESS"], "10.1.2.3")
        self.assertEqual(self.inference_keys(passed)["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(passed["KHAI_WORK_DIR"], str(self.work))
        self.assertNotIn("KHAI_SANDBOX_NAME", passed)
        forwards = [call[2] for call in openshell if call[:2] == ["forward", "start"]]
        self.assertEqual(forwards, ["127.0.0.1:8650", "10.1.2.3:2333"])
        self.assertEqual(self.calls("uv"), [])
        self.assertIn("scripts/sandbox.sh", result.stdout)

        # The working folder, mounted read-write and writable under the sandbox's copy of the policy.
        config = json.loads(create[create.index("--driver-config-json") + 1])
        work = str(self.work)
        self.assertEqual(
            config["docker"]["mounts"], [
                {"type": "bind", "source": work, "target": work, "read_only": False},
            ]
        )
        policy = Path(f"{self.log}.policy").read_text(encoding="utf-8")
        self.assertEqual(yaml.safe_load(policy)["landlock"]["compatibility"], "best_effort")
        self.assertIn(f"  read_write:\n    - {work}   # the working folder", policy)
        self.assertIn(f'  run_as_group: "{os.getgid()}"', policy)
        self.assertNotIn(work, (self.root / "deploy/openshell/policy.yaml").read_text(encoding="utf-8"))
        self.assertFalse(Path(create[7]).exists())  # the copy is removed after the sandbox is created

        # Host bind mounts were switched on, as asked.
        gateway = self.home / ".config" / "openshell"
        self.assertIn("enable_bind_mounts = true", (gateway / "gateway.toml").read_text(encoding="utf-8"))
        self.assertIn(f"OPENSHELL_GATEWAY_CONFIG={gateway / 'gateway.toml'}", (gateway / "gateway.env").read_text(encoding="utf-8"))
        self.assertEqual(self.calls("systemctl"), [["--user", "restart", "openshell-gateway"]])
        self.assertIn("unsafe operator override", result.stdout)

    def test_declining_host_bind_mounts_stops_before_the_image_is_built(self):
        self.install_stubs()

        result = self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot mount the working folder without host bind mounts", result.stderr)
        self.assertFalse((self.home / ".config" / "openshell" / "gateway.toml").exists())
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])
        self.assertEqual(self.calls("systemctl"), [])

    def test_an_openshell_config_of_its_own_is_left_for_you_to_change(self):
        self.install_stubs()
        config = self.home / ".config" / "openshell" / "gateway.toml"
        config.parent.mkdir(parents=True)
        config.write_text("[openshell]\nversion = 2\n", encoding="utf-8")

        result = self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "")

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"the OpenShell gateway has its own config ({config})", result.stderr)
        self.assertEqual(config.read_text(encoding="utf-8"), "[openshell]\nversion = 2\n")
        self.assertEqual(self.calls("systemctl"), [])

    def test_bind_mounts_already_on_are_not_asked_about(self):
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The OpenShell gateway lets sandboxes mount host folders.", result.stdout)
        self.assertEqual(self.calls("systemctl"), [])

    def test_sandbox_mounts_become_same_path_bind_mounts_and_stay_out_of_the_gateway(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n").returncode, 0)
        with (self.root / ".env").open("a", encoding="utf-8") as env:
            env.write(f"KHAI_SANDBOX_MOUNTS=/srv/khai,{self.work},/srv/mirror:ro\n")
        self.log.unlink()

        result = self.script("sandbox.sh", "create")

        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        config = json.loads(create[create.index("--driver-config-json") + 1])
        work = str(self.work)
        self.assertEqual(
            config,
            {
                "docker": {
                    "mounts": [  # the working folder once, read-write, ahead of the other folders
                        {"type": "bind", "source": work, "target": work, "read_only": False},
                        {"type": "bind", "source": "/srv/khai", "target": "/srv/khai", "read_only": False},
                        {"type": "bind", "source": "/srv/mirror", "target": "/srv/mirror", "read_only": True},
                    ]
                }
            },
        )
        passed = [create[index + 1] for index, word in enumerate(create) if word == "--env"]
        self.assertFalse([value for value in passed if value.startswith("KHAI_SANDBOX_MOUNTS=")])

    def test_an_image_built_for_another_uid_is_refused(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n").returncode, 0)
        self.log.unlink()
        other = str(GATEWAY_UID + 1)

        sandbox = self.script("sandbox.sh", "create", STUB_IMAGE_UID=other)
        container = self.script("container.sh", "run", STUB_IMAGE_UID=other)

        for result in (sandbox, container):
            self.assertEqual(result.returncode, 1)
            self.assertIn(
                f"error: image khai-gateway:v1.0 runs the gateway as uid {other}, not as this account"
                f" (uid {GATEWAY_UID}); rebuild it with scripts/build_image.sh",
                result.stderr,
            )
        self.assertFalse([call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"]])
        self.assertFalse([call for call in self.calls("docker") if call[0] == "run"])

        # An image built before the uid label runs the gateway as uid 1000.
        result = self.script("sandbox.sh", "create", STUB_IMAGE_UID="")
        if GATEWAY_UID == 1000:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertIn(f"runs the gateway as uid 1000, not as this account (uid {GATEWAY_UID})", result.stderr)

    def test_a_policy_listing_the_folder_keeps_one_entry_and_one_without_the_sections_is_refused(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", "", "gpt-test", API_KEY, "", "", "", "n").returncode, 0)
        listed = self.root / "listed.yaml"
        listed.write_text(
            "filesystem_policy:\n  read_write:\n"
            f"    - {self.work}   # shared\n    - /tmp\nprocess:\n  run_as_user: sandbox\n  run_as_group: sandbox\n",
            encoding="utf-8",
        )
        with (self.root / ".env").open("a", encoding="utf-8") as env:
            env.write(f"KHAI_SANDBOX_POLICY_FILE={listed}\n")

        self.assertEqual(self.script("sandbox.sh", "create").returncode, 0)
        policy = Path(f"{self.log}.policy").read_text(encoding="utf-8")
        self.assertEqual(policy.count(str(self.work)), 1)
        self.assertIn(f'  run_as_group: "{os.getgid()}"', policy)

        listed.write_text("filesystem_policy:\n  read_only:\n    - /usr\n", encoding="utf-8")
        result = self.script("sandbox.sh", "create")
        self.assertEqual(result.returncode, 1)
        self.assertIn("has no filesystem_policy.read_write list or process.run_as_group", result.stderr)

    def test_running_again_offers_the_current_settings_and_keeps_a_backup(self):
        self.network_defaults(KHAI_WORKER_LISTENER_PORT="2444")
        self.install_stubs(openshell=False)
        chosen = str(self.home / "work")
        self.assertEqual(self.onboard("n", "n", "", "gpt-test", API_KEY, chosen, "n").returncode, 0)
        env = self.root / ".env"
        text = env.read_text(encoding="utf-8")
        text = text.replace("KHAI_LLM_MAX_CONTEXT_TOKENS=1000000", "KHAI_LLM_MAX_CONTEXT_TOKENS=16000")
        text = text.replace("KHAI_LLM_MAX_OUTPUT_TOKENS=16384", "KHAI_LLM_MAX_OUTPUT_TOKENS=512")
        text = text.replace("KHAI_LLM_TIMEOUT_SECONDS=240", "KHAI_LLM_TIMEOUT_SECONDS=90")
        env.write_text(text.rstrip("\n") + "\nKHAI_SANDBOX_MOUNTS=/srv/mirror:ro\n", encoding="utf-8")

        result = self.onboard("n", "n", "", "", "", "", "n", terminal=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[gpt-test] (skip to keep the current value)", result.stdout)
        self.assertIn("Harness LLM API key (skip to keep the current value)", result.stdout)
        self.assertNotIn(API_KEY, result.stdout + result.stderr)
        settings = self.settings()
        self.assertEqual((self.inference_keys(settings)["KHAI_LLM_API_KEY"], settings["KHAI_LLM_MODEL"]), (API_KEY, "gpt-test"))
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(settings["KHAI_LLM_MAX_CONTEXT_TOKENS"], "16000")
        self.assertEqual(settings["KHAI_LLM_MAX_OUTPUT_TOKENS"], "512")
        self.assertEqual(settings["KHAI_LLM_TIMEOUT_SECONDS"], "90")
        self.assertEqual(settings["KHAI_WORK_DIR"], chosen)
        self.assertEqual(settings["KHAI_SANDBOX_MOUNTS"], "/srv/mirror:ro")
        backups = list(self.root.glob(".env.backup-*"))
        self.assertEqual(len(backups), 1)
        previous = parse_dotenv(backups[0].read_text())
        self.assertNotIn(API_KEY, backups[0].read_text())
        self.assertEqual({**previous, "KHAI_MODEL_CREDENTIALS_FILE": settings["KHAI_MODEL_CREDENTIALS_FILE"]}, settings)

    def test_repeat_prompts_show_live_public_settings_and_keep_credentials_hidden(self):
        self.install_stubs(openshell=False)
        self.python_stub()
        # Model source keys from an older .env: the first run stages them with the harness key.
        (self.root / ".env").write_text("NGC_API_KEY=bootstrap-ngc-key\nHF_TOKEN=bootstrap-hf-token\n")
        first = self.onboard("docker", "n", "", "bootstrap-chat", API_KEY, "", "n")
        self.assertEqual(first.returncode, 0, first.stderr)
        staged = self.inference_keys(self.settings())
        self.assertEqual((staged["NGC_API_KEY"], staged["HF_TOKEN"]), ("bootstrap-ngc-key", "bootstrap-hf-token"))
        config = self.work / "config.yaml"
        user = {
            "KHAI_LLM_BASE_URL": "https://chat.example/v1", "KHAI_LLM_MODEL": "current-chat",
            "KHAI_DEFT_BASE_URL": "http://plan.example/v1", "KHAI_DEFT_MODEL": "current-plan",
            "KHAI_LLM_API_KEY": "saved-chat-key", "KHAI_DEFT_API_KEY": "saved-plan-key",
            "NGC_API_KEY": "saved-ngc-key", "HF_TOKEN": "",
        }
        saved = json.dumps({"userconfig": user})
        config.write_text(saved)

        # Enter everywhere but the GPU worker question, whose default installs one.
        result = self.onboard("", "n", *([""] * 4), "n", terminal=True)

        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        hint = "(skip to keep the current value)"
        for label, value in (
            ("Gateway deployment (host, openshell, docker)", "docker"),
            ("Harness OpenAI-compatible endpoint", user["KHAI_LLM_BASE_URL"]),
            ("Harness model (Intake and CV agent)", "current-chat"),
            ("(KHAI_WORK_DIR)", self.work),
        ):
            self.assertIn(f"{label} [{value}] {hint}", output)
        self.assertIn(f"Harness LLM API key {hint}", output)
        for unasked in ("Plan supervisor", "(NGC_API_KEY)", "(HF_TOKEN)"):
            self.assertNotIn(unasked, output)
        for secret in (API_KEY, "bootstrap-ngc-key", "bootstrap-hf-token",
                       "saved-chat-key", "saved-plan-key", "saved-ngc-key", "bootstrap-chat"):
            self.assertNotIn(secret, output)
        self.assertNotIn("No NGC API key", output)  # the workspace has one
        # The workspace keeps its own plan profile; .env starts the plan profile on the harness's.
        self.assertEqual(config.read_text(), saved)
        self.assertIn("Existing config.yaml settings take precedence", output)
        settings = self.settings()
        self.assertEqual(settings["KHAI_MODEL_CREDENTIALS_FILE"], "")
        for role in ("LLM", "DEFT"):
            self.assertEqual(settings[f"KHAI_{role}_BASE_URL"], user["KHAI_LLM_BASE_URL"])
            self.assertEqual(settings[f"KHAI_{role}_MODEL"], user["KHAI_LLM_MODEL"])

    def test_docker_can_rotate_one_injected_key_without_losing_the_other(self):
        self.install_stubs(openshell=False)
        configured = self.onboard("n", "n", "", "chat", API_KEY, "", "n")  # the plan key starts as the harness's
        self.assertEqual(configured.returncode, 0, configured.stderr)
        result = self.script("container.sh", "run", KHAI_DEFT_API_KEY="new-plan-key")
        self.assertEqual(result.returncode, 0, result.stderr)
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text())
        path = Path(passed["KHAI_MODEL_CREDENTIALS_FILE"])
        self.assertEqual(path.parent, self.work)
        self.assertEqual(self.inference_keys(passed), {"KHAI_LLM_API_KEY": API_KEY, "KHAI_DEFT_API_KEY": "new-plan-key"})
        self.assertNotIn("new-plan-key", self.log.read_text() + str(passed))

    def test_onboarding_migrates_legacy_keys_without_copying_them_to_a_backup(self):
        self.install_stubs(openshell=False)
        (self.root / ".env").write_text(
            "KHAI_LLM_MODEL=chat\nKHAI_LLM_BASE_URL=https://chat.example/v1\n"
            "export KHAI_LLM_API_KEY_ENV = MY_CHAT_KEY\n  MY_CHAT_KEY = old-chat-secret\n"
            "KHAI_VLM_MODEL=vision\nKHAI_VLM_BASE_URL=https://deft.example/v1\n"
            "export KHAI_VLM_API_KEY=old-vision-secret\n"
        )
        result = self.onboard("n", "n", "", "", "", "", "n")
        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        # The legacy VLM profile is dropped: the plan profile starts on the harness endpoint, model and key.
        self.assertEqual((settings["KHAI_DEFT_BASE_URL"], settings["KHAI_DEFT_MODEL"]), ("https://chat.example/v1", "chat"))
        self.assertEqual(self.inference_keys(settings), {
            "MY_CHAT_KEY": "old-chat-secret", "KHAI_DEFT_API_KEY": "old-chat-secret",
        })
        saved = [(self.root / ".env"), *self.root.glob(".env.backup-*"), Path(f"{self.log}.env-file"), self.log]
        self.assertEqual(len(saved), 4)
        for secret in ("old-chat-secret", "old-vision-secret"):
            self.assertNotIn(secret, result.stdout + result.stderr)
            self.assertTrue(all(secret not in file.read_text() for file in saved))

    def test_the_model_source_keys_are_not_asked_and_ones_already_given_reach_the_gateway_unprinted(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", "", "gpt-test", API_KEY, "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.settings()["NGC_API_KEY"], self.settings()["HF_TOKEN"]), ("", ""))
        self.assertNotIn("NGC_API_KEY", self.inference_keys(self.settings()))
        self.assertIn("No NGC API key yet: the GPU smoke test and other ngc:// model downloads need one", result.stdout)
        self.assertIn("/ngc_api and /hugging_face", result.stdout)

        # Keys an older .env holds are carried over: staged privately, never written to .env or its backup.
        env = self.root / ".env"
        text = env.read_text(encoding="utf-8")
        text = text.replace("NGC_API_KEY=\n", "NGC_API_KEY=nvapi-ngc-secret\n").replace("HF_TOKEN=\n", "HF_TOKEN=hf-secret\n")
        env.write_text(text, encoding="utf-8")

        result = self.onboard("n", "n", "", "", "", "", "n")  # Enter keeps every answer

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual((settings["NGC_API_KEY"], settings["HF_TOKEN"]), ("", ""))
        self.assertEqual(self.inference_keys(settings)["KHAI_LLM_API_KEY"], API_KEY)
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))  # the gateway's settings
        keys = self.inference_keys(passed)
        self.assertEqual((keys["NGC_API_KEY"], keys["HF_TOKEN"]), ("nvapi-ngc-secret", "hf-secret"))
        self.assertNotIn("No NGC API key", result.stdout)
        saved = [env, *self.root.glob(".env.backup-*"), Path(f"{self.log}.env-file"), self.log]
        for secret in ("nvapi-ngc-secret", "hf-secret"):
            self.assertNotIn(secret, result.stdout + result.stderr)
            self.assertTrue(all(secret not in file.read_text() for file in saved))

        # And again: the staged keys are kept.
        self.assertEqual(self.onboard("n", "n", "", "", "", "", "n").returncode, 0)
        keys = self.inference_keys(self.settings())
        self.assertEqual((keys["NGC_API_KEY"], keys["HF_TOKEN"]), ("nvapi-ngc-secret", "hf-secret"))

    def test_the_plan_supervisor_uses_the_harness_endpoint_model_and_key_without_asking(self):
        self.install_stubs(openshell=False)
        url, key = "http://10.0.0.5:8000/v1", "vlm-onboarding-secret"

        result = self.onboard("n", "n", url, "qwen3-vl", key, "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The plan supervisor and Astra use this model too.", result.stdout)
        self.assertIn("/model", result.stdout)
        settings = self.settings()
        self.assertNotIn("KHAI_DEFT_ALLOW_HTTP", settings)
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))  # the gateway's settings
        for values in (settings, passed):
            for role in ("LLM", "DEFT"):
                self.assertEqual((values[f"KHAI_{role}_BASE_URL"], values[f"KHAI_{role}_MODEL"]), (url, "qwen3-vl"))
        self.assertEqual(self.inference_keys(passed), {"KHAI_LLM_API_KEY": key, "KHAI_DEFT_API_KEY": key})
        for file in (self.root / ".env", Path(f"{self.log}.env-file"), self.log):
            self.assertNotIn(key, file.read_text())
        self.assertNotIn(key, result.stdout + result.stderr)

        # Without a harness key the plan profile has none either.
        result = self.onboard("n", "n", "https://keyless.example/v1", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEFT_BASE_URL"], "https://keyless.example/v1")
        self.assertEqual(settings["KHAI_MODEL_CREDENTIALS_FILE"], "")

    def test_settings_starts_with_the_harness_endpoint_then_model_and_hidden_key(self):
        self.install_stubs(openshell=False)
        for answers, prompt in (
            ((), "Harness OpenAI-compatible endpoint"),
            (("",), "Harness model (Intake and CV agent)"),
            (("", ""), "Harness LLM API key"),
            # Neither the plan supervisor's profile nor the model source keys are asked.
            (("", "", ""), "Gateway working folder on this machine, shared with the gateway and a local worker (KHAI_WORK_DIR)"),
        ):
            with self.subTest(prompt=prompt):
                result = self.onboard("n", "n", *answers)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"no answer for: {prompt}\n", result.stderr)

    def test_enter_configures_both_profiles_on_fresh_and_previously_disabled_setups(self):
        self.install_stubs(openshell=False)
        for existing in (False, True):
            with self.subTest(existing=existing):
                if existing:
                    (self.root / ".env").write_text(
                        "KHAI_LLM_BASE_URL=\nKHAI_LLM_MODEL=\nKHAI_DEFT_BASE_URL=\nKHAI_DEFT_MODEL=\n"
                    )
                result = self.onboard("n", "n", "", "", "", "", "n", terminal=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                if not existing:
                    self.assertNotIn("skip to keep the current value", result.stdout)
                    # A fresh setup offers a host gateway and a GPU worker on this machine.
                    self.assertIn("Gateway deployment (host, openshell, docker) [host]:", result.stdout)
                    self.assertIn("Install a GPU worker on this machine (needs Ubuntu, Docker and passwordless sudo)? [Y/n]", result.stdout)
                settings = self.settings()
                for role in ("LLM", "DEFT"):
                    self.assertEqual(settings[f"KHAI_{role}_BASE_URL"], "https://inference-api.nvidia.com/v1/")
                    self.assertEqual(settings[f"KHAI_{role}_MODEL"], "azure/openai/gpt-6-astra")

    def test_switching_endpoints_with_empty_keys_does_not_reuse_the_previous_keys(self):
        self.install_stubs(openshell=False)
        (self.root / ".env").write_text(
            "KHAI_LLM_BASE_URL=https://old-chat.example/v1\nKHAI_LLM_API_KEY=old-chat-secret\n"
            "KHAI_DEFT_BASE_URL=https://old-plan.example/v1\nKHAI_DEFT_API_KEY=old-plan-secret\n"
        )
        result = self.onboard("n", "n", "https://new-chat.example/v1", "", "", "", "n")
        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_LLM_BASE_URL"], "https://new-chat.example/v1")
        self.assertEqual(settings["KHAI_DEFT_BASE_URL"], "https://new-chat.example/v1")
        self.assertEqual(settings["KHAI_MODEL_CREDENTIALS_FILE"], "")

    def test_declining_the_openshell_install_stops_before_anything_is_built(self):
        self.install_stubs(openshell=False)

        result = self.onboard("y", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the sandbox needs OpenShell", result.stderr)
        self.assertFalse((self.root / ".env").exists())
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])

    def test_running_out_of_answers_fails_instead_of_looping(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", "", "gpt-test", API_KEY)

        self.assertEqual(result.returncode, 1)
        self.assertIn("no answer for", result.stderr)
        self.assertFalse((self.root / ".env").exists())

    def test_every_script_is_valid_bash(self):
        for script in [ROOT / "onboarding.sh", *sorted((ROOT / "scripts").rglob("*.sh"))]:
            with self.subTest(script=script.name):
                subprocess.run(["bash", "-n", str(script)], check=True)
                if script.parent.name == "scripts" or script.name == "onboarding.sh":
                    self.assertTrue(os.access(script, os.X_OK), f"{script} is not executable")


if __name__ == "__main__":
    unittest.main()
