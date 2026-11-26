# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""onboarding.sh and scripts/: run in a copy of the repository with stub docker/openshell/uv/python3/curl/systemctl.

The stubs record their arguments instead of building images or creating sandboxes, so these tests
check the answers → .env → commands path, not Docker or OpenShell themselves.
"""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from khai.apps.config.dotenv import parse_dotenv

ROOT = Path(__file__).resolve().parents[2]  # khai/: the folder onboarding.sh and scripts/ live in
# The uid of the image's user and the gear containers (lib/common.sh GATEWAY_UID): this account's, 1000 for root.
GATEWAY_UID = os.geteuid() or 1000
# System tools the scripts use; the PATH holds only these and the stubs, so a real docker or
# openshell on this machine is never reached.
SYSTEM_TOOLS = (
    "awk", "bash", "basename", "env", "cat", "chgrp", "chmod", "cp", "date", "dirname", "grep", "head", "id",
    "mkdir", "mktemp", "mv", "rm", "seq", "sleep", "tail", "tee",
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
  "sandbox get") exit 1 ;;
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
# (one per line) and exits with the status in its exit-status file, 0 when there is none.
SETUP_WORKER = """#!/bin/bash
printf 'setup_worker\\n' >> "$STUB_LOG"
for name in KHAI_TARGET_ROOT KHAI_HOST KHAI_HOST_PORT KHAI_ALLOWED_MOUNT_ROOTS; do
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

    def install_stubs(self, *, openshell=True):
        self.stub("docker", DOCKER)
        self.stub("uv", UV)
        self.stub("curl")
        if openshell:
            self.stub("openshell", OPENSHELL)
            self.stub("systemctl")

    def environment(self):
        return {"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log), "STUB_CLI": str(self.cli)}

    def onboard(self, *answers):
        return subprocess.run(
            ["bash", str(self.root / "onboarding.sh")],
            input="\n".join(answers) + "\n",
            capture_output=True,
            check=False,
            text=True,
            env=self.environment(),
            timeout=30,
        )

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

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "abc", "", "", "2444", "", "")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "docker")
        self.assertEqual(settings["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(settings["KHAI_LLM_MODEL"], "gpt-test")
        self.assertEqual(settings["KHAI_LLM_BASE_URL"], "https://api.openai.com/v1")
        self.assertEqual(settings["KHAI_LLM_MAX_CONTEXT_TOKENS"], "128000")  # .env.example's limits
        self.assertEqual(settings["KHAI_LLM_MAX_OUTPUT_TOKENS"], "1024")
        self.assertEqual(settings["KHAI_GATEWAY_PORT"], "8650")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "0.0.0.0")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(settings["KHAI_WORK_DIR"], str(self.work))
        self.assertNotIn("KHAI_CHAT_SYSTEM_PROMPT", settings)  # Intake's base prompt is in its code
        self.assertIn("# --- Worker listener", (self.root / ".env").read_text(encoding="utf-8"))
        self.assertEqual(stat.S_IMODE((self.root / ".env").stat().st_mode), 0o600)
        self.assertIn("abc is not a port number", result.stderr)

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
        self.assertEqual(passed["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(passed["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(passed["KHAI_WORK_DIR"], str(self.work))
        self.assertFalse([key for key in passed if key.startswith(("KHAI_DEPLOY_", "KHAI_SANDBOX_", "KHAI_CONTAINER_"))])
        self.assertEqual(self.calls("uv"), [["sync", "--locked", "--inexact", "--extra", "apps"]])
        self.assertTrue(os.access(self.khai_command(), os.X_OK))
        self.assertIn("Chat:        khai session new", result.stdout)
        self.assertIn(
            f"Logs:        {self.work}/logs/gateway/, one per gateway start; 'scripts/container.sh logs' follows it.",
            result.stdout,
        )
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:8650/v1/user")
        self.assertNotIn(API_KEY, result.stdout + result.stderr)

    def host_stubs(self, *, socket_pid=123):
        # No docker or openshell on PATH. Only this user's systemd and its sockets are simulated.
        self.stub("uv", UV)
        self.stub("systemctl", STUB + 'if [ "$2" = show ]; then echo 123; fi\n')
        self.stub("ss", STUB + f'echo \'LISTEN 0 128 127.0.0.1:18650 users:(("khai",pid={socket_pid},fd=4))\'\n')
        self.stub("curl")

    def test_host_gateway_uses_checkout_runtime_private_settings_and_user_systemd(self):
        self.host_stubs()
        result = self.onboard("host", "n", API_KEY, "test-model", "", "", "", "", "18650", "", "12333", "", "n")
        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "host")
        self.assertEqual(settings["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(settings["KHAI_LLM_MODEL"], "test-model")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "12333")
        unit = self.home / ".config/systemd/user/khai-gateway.service"
        self.assertIn(f"WorkingDirectory={self.root}/", unit.read_text())
        self.assertIn(".venv/bin/khai gateway serve", unit.read_text())
        unset = next(line for line in unit.read_text().splitlines() if line.startswith("UnsetEnvironment="))
        self.assertIn("KHAI_LLM_API_KEY", unset.removeprefix("UnsetEnvironment=").split())
        if shutil.which("systemd-analyze"):
            subprocess.run(["systemd-analyze", "--man=no", "verify", str(unit)], check=True, capture_output=True)
        self.assertNotIn(API_KEY, unit.read_text() + result.stdout + result.stderr + self.log.read_text())
        self.assertTrue((self.work / "site.json").is_file())
        self.assertFalse(self.khai_command().exists())
        self.assertIn(["--user", "enable", unit.name], self.calls("systemctl"))
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:18650/v1/user")
        self.assertIn("KHAI_HOST_PORT=12333", result.stdout)

    def test_host_gateway_starts_before_its_local_worker_registers(self):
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
        result = self.onboard("host", "y", "", "", "", "", "", "18650", "::", "12333", "")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((worker / "data/site.json").is_file())
        self.assertTrue(self.khai_command().is_file())
        self.assertIn("KHAI_HOST_PORT=12333", Path(f"{self.log}.worker").read_text())
        self.assertIn("KHAI_HOST=::1", Path(f"{self.log}.worker").read_text())
        log = self.log.read_text()
        self.assertLess(log.index("systemctl\t--user\tenable"), log.index("setup_worker"))

    def test_another_users_listening_gateway_does_not_count_as_ready(self):
        self.host_stubs(socket_pid=9123)
        self.stub("sleep")
        result = self.onboard("host", "n", "", "", "", "", "", "18650", "", "12333", "", "n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Check that both ports are free", result.stderr)
        self.assertEqual(self.calls("curl"), [])
        self.assertNotIn(["--user", "enable", "khai-gateway.service"], self.calls("systemctl"))

    def test_gateway_readiness_checks_ownership_of_the_worker_port_too(self):
        self.host_stubs()
        self.stub("ss", STUB + 'if [ "$3" = "sport = :18650" ]; then echo "pid=123,"; else echo "pid=987,"; fi\n')
        self.stub("sleep")
        result = self.onboard("host", "n", "", "", "", "", "", "18650", "", "12333", "", "n")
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
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "2444", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in (self.work, self.work / "data", self.work / "models", self.work / "logs", self.work / "logs/gateway"):
            mode = folder.stat().st_mode
            self.assertTrue(mode & stat.S_ISGID and mode & stat.S_IWGRP, (folder, oct(mode)))
            self.assertEqual(folder.stat().st_gid, os.getgid())
        site = json.loads((self.work / "site.json").read_text(encoding="utf-8"))
        self.assertNotIn("bindings", site)  # the models are the built-in configurations, not the site's
        self.assertEqual(site["stores"]["data"], {"backend": "local", "root": "data"})
        # The containers run as this account, as the gateway does.
        self.assertEqual(site["data_gear"], {"execution": {"container_user": f"{GATEWAY_UID}:{os.getgid()}"}})
        self.assertIn("KHAI_HOST=<address of this machine> KHAI_HOST_PORT=2444", result.stdout)

        (self.work / "site.json").write_text('{"cv_defaults": {}}\n', encoding="utf-8")
        self.assertEqual(self.script("container.sh", "run").returncode, 0)
        self.assertEqual((self.work / "site.json").read_text(encoding="utf-8"), '{"cv_defaults": {}}\n')  # kept

    def worker_settings(self):
        return parse_dotenv(Path(f"{self.log}.worker").read_text(encoding="utf-8"))

    def test_a_worker_on_this_machine_shares_its_data_folder_with_the_gateway(self):
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "y", API_KEY, "gpt-test", "", "", "", "", "", "10.1.2.3", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        worker = self.home / "khai-worker"
        shared = str(worker / "data")
        self.assertEqual(
            self.worker_settings(),
            {
                "KHAI_TARGET_ROOT": str(worker),  # the worker's working directory
                "KHAI_HOST": "10.1.2.3",  # the forward of the sandbox's worker listener
                "KHAI_HOST_PORT": "2333",
                "KHAI_ALLOWED_MOUNT_ROOTS": "",
            },
        )
        self.assertEqual(self.settings()["KHAI_WORK_DIR"], shared)  # not asked: the worker's data folder
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        mounts = json.loads(create[create.index("--driver-config-json") + 1])["docker"]["mounts"]
        self.assertEqual(mounts, [{"type": "bind", "source": shared, "target": shared, "read_only": False}])
        # Setup claims an empty folder, so the worker is installed before the gateway creates its files.
        order = [line.split("\t")[:3] for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertLess(order.index(["setup_worker"]), order.index(["openshell", "sandbox", "create"]))
        self.assertIn(f"GPU worker:  installed in {worker}, sharing {shared} with the gateway.", result.stdout)
        self.assertNotIn("another machine", result.stdout)

    def test_a_worker_on_a_listener_of_every_interface_dials_loopback(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "y", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.worker_settings()
        self.assertEqual((settings["KHAI_HOST"], settings["KHAI_HOST_PORT"]), ("127.0.0.1", "2333"))
        run = next(call for call in self.calls("docker") if call[0] == "run")
        shared = self.home / "khai-worker" / "data"
        self.assertIn(f"type=bind,src={shared},dst={shared}", run)

    def test_a_failed_worker_setup_stops_before_the_gateway_is_built(self):
        self.install_stubs(openshell=False)
        (self.setup_worker.parent / "exit-status").write_text("1", encoding="utf-8")

        result = self.onboard("n", "y", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the worker setup stopped", result.stderr)
        self.assertIn("run ./onboarding.sh again", result.stderr)
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])
        self.assertFalse((self.home / "khai-worker" / "data").exists())  # a new run finds the folder as it was

    def test_without_a_worker_here_the_command_for_another_machine_is_printed(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(Path(f"{self.log}.worker").exists())
        self.assertIn(
            "KHAI_TARGET_ROOT=$HOME/khai-worker KHAI_HOST=<address of this machine> KHAI_HOST_PORT=2333"
            " bash khai/integrations/compute/scripts/setup_worker.sh",
            result.stdout,
        )
        self.assertIn("gear files reach it over S3", result.stdout)

    def test_the_working_folder_must_be_absolute_and_outside_this_checkout(self):
        self.install_stubs(openshell=False)

        chosen = self.home / "work"
        result = self.onboard(
            "n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "relative/work", str(self.root.parent), "/srv/a,b", f"{chosen}/", "n"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("relative/work is not an absolute path", result.stderr)
        self.assertIn(f"{self.root.parent} is a folder holding this checkout", result.stderr)
        self.assertIn("/srv/a,b is a path with a quote, backslash, comma or colon", result.stderr)
        self.assertEqual(self.settings()["KHAI_WORK_DIR"], str(chosen))
        self.assertTrue((chosen / "site.json").is_file())

    def test_openshell_mode_creates_the_sandbox_with_both_forwards(self):
        self.install_stubs()

        result = self.onboard(
            "y", "n", API_KEY, "gpt-test", "", "", "", "", "", "10.1.2.3", "", "", "", "", "y", "n"
        )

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
        self.assertEqual(passed["KHAI_WORKER_LISTENER_ADDRESS"], "0.0.0.0")
        self.assertEqual(passed["KHAI_LLM_API_KEY"], API_KEY)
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
            config["docker"]["mounts"], [{"type": "bind", "source": work, "target": work, "read_only": False}]
        )
        policy = Path(f"{self.log}.policy").read_text(encoding="utf-8")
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

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n")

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

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "")

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"the OpenShell gateway has its own config ({config})", result.stderr)
        self.assertEqual(config.read_text(encoding="utf-8"), "[openshell]\nversion = 2\n")
        self.assertEqual(self.calls("systemctl"), [])

    def test_bind_mounts_already_on_are_not_asked_about(self):
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The OpenShell gateway lets sandboxes mount host folders.", result.stdout)
        self.assertEqual(self.calls("systemctl"), [])

    def test_sandbox_mounts_become_same_path_bind_mounts_and_stay_out_of_the_gateway(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.install_stubs(openshell=False)
        chosen = str(self.home / "work")
        self.assertEqual(self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "2444", chosen, "n").returncode, 0)
        env = self.root / ".env"
        text = env.read_text(encoding="utf-8")
        text = text.replace("KHAI_LLM_MAX_CONTEXT_TOKENS=128000", "KHAI_LLM_MAX_CONTEXT_TOKENS=16000")
        text = text.replace("KHAI_LLM_MAX_OUTPUT_TOKENS=1024", "KHAI_LLM_MAX_OUTPUT_TOKENS=512")
        env.write_text(text.rstrip("\n") + "\nKHAI_SANDBOX_MOUNTS=/srv/mirror:ro\n", encoding="utf-8")

        result = self.onboard("n", "n", "", "", "", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual((settings["KHAI_LLM_API_KEY"], settings["KHAI_LLM_MODEL"]), (API_KEY, "gpt-test"))
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(settings["KHAI_LLM_MAX_CONTEXT_TOKENS"], "16000")
        self.assertEqual(settings["KHAI_LLM_MAX_OUTPUT_TOKENS"], "512")
        self.assertEqual(settings["KHAI_WORK_DIR"], chosen)
        self.assertEqual(settings["KHAI_SANDBOX_MOUNTS"], "/srv/mirror:ro")
        backups = list(self.root.glob(".env.backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(parse_dotenv(backups[0].read_text(encoding="utf-8")), settings)

    def test_the_model_source_keys_are_optional_and_reach_the_gateway_unprinted(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "", "n")  # both skipped

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.settings()["NGC_API_KEY"], self.settings()["HF_TOKEN"]), ("", ""))
        self.assertIn("warning: no NGC_API_KEY; a plan that downloads a model from NGC", result.stderr)
        self.assertIn("No HF_TOKEN: public Hugging Face models download without one", result.stdout)
        self.assertIn("Model keys:  NGC_API_KEY not set, HF_TOKEN not set;", result.stdout)
        site = json.loads((self.work / "site.json").read_text(encoding="utf-8"))
        self.assertNotIn("sources", site["stores"])  # the gateway reads the keys from .env, not the site

        # Run again with both keys; Enter keeps every other answer.
        result = self.onboard("n", "n", "", "", "", "", "nvapi-ngc-secret", "hf-secret", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual((settings["NGC_API_KEY"], settings["HF_TOKEN"]), ("nvapi-ngc-secret", "hf-secret"))
        self.assertEqual(settings["KHAI_LLM_API_KEY"], API_KEY)
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))  # the gateway's settings
        self.assertEqual((passed["NGC_API_KEY"], passed["HF_TOKEN"]), ("nvapi-ngc-secret", "hf-secret"))
        self.assertIn("Model keys:  NGC_API_KEY set, HF_TOKEN set;", result.stdout)
        self.assertNotIn("no NGC_API_KEY", result.stderr)
        for secret in ("nvapi-ngc-secret", "hf-secret"):
            self.assertNotIn(secret, result.stdout + result.stderr)

        # And again: Enter keeps the keys.
        self.assertEqual(self.onboard("n", "n", "", "", "", "", "", "", "", "", "", "", "n").returncode, 0)
        self.assertEqual((self.settings()["NGC_API_KEY"], self.settings()["HF_TOKEN"]), ("nvapi-ngc-secret", "hf-secret"))

    def test_the_gap_analysis_vlm_endpoint_model_and_key_are_asked_and_its_key_may_be_empty(self):
        self.install_stubs(openshell=False)
        url, key = "http://10.0.0.5:8000/v1", "vlm-onboarding-secret"

        # Plain HTTP needs a yes: declined, the endpoint is asked again. Then its model and its key.
        result = self.onboard("n", "n", API_KEY, "gpt-test", "", url, "n", url, "y", "qwen3-vl", "y", key, "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        names = ("KHAI_VLM_BASE_URL", "KHAI_VLM_MODEL", "KHAI_VLM_API_KEY", "KHAI_VLM_ALLOW_HTTP")
        self.assertEqual([self.settings()[name] for name in names], [url, "qwen3-vl", key, "true"])
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))  # the gateway's settings
        self.assertEqual([passed[name] for name in names], [url, "qwen3-vl", key, "true"])
        self.assertIn(f"Gap analysis VLM: qwen3-vl at {url}, KHAI_VLM_API_KEY set;", result.stdout)
        self.assertNotIn(key, result.stdout + result.stderr)

        # Again: Enter keeps the endpoint, its plain HTTP and its model; now it needs no key.
        result = self.onboard("n", "n", "", "", "", "", "", "", "n", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([self.settings()[name] for name in names], [url, "qwen3-vl", "", "true"])
        self.assertIn(f"No VLM key: the gap analysis asks {url} without one.", result.stdout)
        self.assertIn("KHAI_VLM_API_KEY not set;", result.stdout)

        # And again: none clears it, and the gap analysis asks the chat model's endpoint.
        result = self.onboard("n", "n", "", "", "", "none", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([self.settings()[name] for name in names], ["", "", "", "false"])
        self.assertIn("The gap analysis asks the chat model's endpoint (KHAI_LLM_BASE_URL).", result.stdout)
        self.assertNotIn("Gap analysis VLM:", result.stdout)

    def test_declining_the_openshell_install_stops_before_anything_is_built(self):
        self.install_stubs(openshell=False)

        result = self.onboard("y", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the sandbox needs OpenShell", result.stderr)
        self.assertFalse((self.root / ".env").exists())
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])

    def test_running_out_of_answers_fails_instead_of_looping(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "abc")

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
