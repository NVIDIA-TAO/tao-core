# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""onboarding.sh and scripts/: run in a copy of the repository with stub docker/openshell/uv/curl/systemctl.

The stubs record their arguments instead of building images or creating sandboxes, so these tests
check the answers → .env → commands path, not Docker or OpenShell themselves.
"""

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from khai.apps.config.dotenv import parse_dotenv

ROOT = Path(__file__).resolve().parents[2]  # khai/: the folder onboarding.sh and scripts/ live in
# System tools the scripts use; the PATH holds only these and the stubs, so a real docker or
# openshell on this machine is never reached.
SYSTEM_TOOLS = (
    "awk", "bash", "basename", "env", "cat", "chgrp", "chmod", "cp", "date", "dirname", "grep", "head", "id",
    "mkdir", "mktemp", "mv", "rm", "seq", "sleep",
)
# Each stub logs one line per call: its name and arguments, separated by tabs.
STUB = """#!/bin/bash
printf '%s' "$(basename "$0")" >> "$STUB_LOG"
printf '\\t%s' "$@" >> "$STUB_LOG"
printf '\\n' >> "$STUB_LOG"
"""
DOCKER = STUB + """
case "$1 $2" in
  "container inspect") exit 1 ;;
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
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def install_stubs(self, *, openshell=True):
        self.stub("docker", DOCKER)
        self.stub("uv")
        self.stub("curl")
        if openshell:
            self.stub("openshell", OPENSHELL)
            self.stub("systemctl")

    def environment(self):
        return {"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log)}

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

    def script(self, *arguments):
        return subprocess.run(
            ["bash", str(self.root / "scripts" / arguments[0]), *arguments[1:]],
            capture_output=True,
            check=False,
            text=True,
            env=self.environment(),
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

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "abc", "", "", "2444", "", "")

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
        self.assertIn(["build", "-t", "khai-gateway:v1.0", "-f", f"{self.root}/Dockerfile", str(self.root)], docker)
        run = next(call for call in docker if call[0] == "run")
        self.assertEqual(run[:5], ["run", "--detach", "--name", "khai-gateway", "--network"])
        self.assertEqual((run[5], run[-1]), ("host", "khai-gateway:v1.0"))
        # The working folder at the same path, written by the gateway with this account's group.
        self.assertIn(f"type=bind,src={self.work},dst={self.work}", run)
        self.assertEqual(run[run.index("--group-add") + 1], str(os.getgid()))
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))
        self.assertEqual(passed["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(passed["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(passed["KHAI_WORK_DIR"], str(self.work))
        self.assertFalse([key for key in passed if key.startswith(("KHAI_DEPLOY_", "KHAI_SANDBOX_", "KHAI_CONTAINER_"))])
        self.assertEqual(self.calls("uv"), [["sync", "--locked", "--inexact", "--extra", "apps"]])
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:8650/v1/user")
        self.assertNotIn(API_KEY, result.stdout + result.stderr)

    def test_the_working_folder_is_prepared_for_the_gateway_a_local_worker_and_the_containers(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "2444", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in (self.work, self.work / "data", self.work / "models"):
            mode = folder.stat().st_mode
            self.assertTrue(mode & stat.S_ISGID and mode & stat.S_IWGRP, (folder, oct(mode)))
            self.assertEqual(folder.stat().st_gid, os.getgid())
        site = json.loads((self.work / "site.json").read_text(encoding="utf-8"))
        self.assertNotIn("bindings", site)  # the models are the built-in configurations, not the site's
        self.assertEqual(site["stores"]["data"], {"backend": "local", "root": "data"})
        self.assertEqual(site["data_gear"], {"execution": {"container_user": f"1000:{os.getgid()}"}})
        self.assertIn("KHAI_HOST=<address of this machine> KHAI_HOST_PORT=2444", result.stdout)

        (self.work / "site.json").write_text('{"cv_defaults": {}}\n', encoding="utf-8")
        self.assertEqual(self.script("container.sh", "run").returncode, 0)
        self.assertEqual((self.work / "site.json").read_text(encoding="utf-8"), '{"cv_defaults": {}}\n')  # kept

    def worker_settings(self):
        return parse_dotenv(Path(f"{self.log}.worker").read_text(encoding="utf-8"))

    def test_a_worker_on_this_machine_shares_its_data_folder_with_the_gateway(self):
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "y", API_KEY, "gpt-test", "", "", "10.1.2.3", "", "", "", "n")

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

        result = self.onboard("n", "y", API_KEY, "gpt-test", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.worker_settings()
        self.assertEqual((settings["KHAI_HOST"], settings["KHAI_HOST_PORT"]), ("127.0.0.1", "2333"))
        run = next(call for call in self.calls("docker") if call[0] == "run")
        shared = self.home / "khai-worker" / "data"
        self.assertIn(f"type=bind,src={shared},dst={shared}", run)

    def test_a_failed_worker_setup_stops_before_the_gateway_is_built(self):
        self.install_stubs(openshell=False)
        (self.setup_worker.parent / "exit-status").write_text("1", encoding="utf-8")

        result = self.onboard("n", "y", API_KEY, "gpt-test", "", "", "", "", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the worker setup stopped", result.stderr)
        self.assertIn("run ./onboarding.sh again", result.stderr)
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])
        self.assertFalse((self.home / "khai-worker" / "data").exists())  # a new run finds the folder as it was

    def test_without_a_worker_here_the_command_for_another_machine_is_printed(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "", "", "n")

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
            "n", "n", API_KEY, "gpt-test", "", "", "", "", "relative/work", str(self.root.parent), "/srv/a,b", f"{chosen}/", "n"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("relative/work is not an absolute path", result.stderr)
        self.assertIn(f"{self.root.parent} is a folder holding this checkout", result.stderr)
        self.assertIn("/srv/a,b is a path with a quote, backslash, comma or colon", result.stderr)
        self.assertEqual(self.settings()["KHAI_WORK_DIR"], str(chosen))
        self.assertTrue((chosen / "site.json").is_file())

    def test_openshell_mode_creates_the_sandbox_with_both_forwards(self):
        self.install_stubs()

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "10.1.2.3", "", "", "", "", "y", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "openshell")
        self.assertEqual(settings["KHAI_SANDBOX_NAME"], "khai-sandbox")
        self.assertEqual(settings["KHAI_SANDBOX_POLICY_FILE"], "deploy/openshell/policy.yaml")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "10.1.2.3")

        openshell = self.calls("openshell")
        create = next(call for call in openshell if call[:2] == ["sandbox", "create"])
        self.assertEqual(create[2:7], ["--name", "khai-sandbox", "--from", "khai-gateway:v1.0", "--policy"])
        self.assertEqual(create[-8:], ["--detach", "--", "uv", "run", "--no-sync", "khai", "gateway", "serve"])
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

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n")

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

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "")

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"the OpenShell gateway has its own config ({config})", result.stderr)
        self.assertEqual(config.read_text(encoding="utf-8"), "[openshell]\nversion = 2\n")
        self.assertEqual(self.calls("systemctl"), [])

    def test_bind_mounts_already_on_are_not_asked_about(self):
        self.install_stubs()
        self.bind_mounts_on()

        result = self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("The OpenShell gateway lets sandboxes mount host folders.", result.stdout)
        self.assertEqual(self.calls("systemctl"), [])

    def test_sandbox_mounts_become_same_path_bind_mounts_and_stay_out_of_the_gateway(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n").returncode, 0)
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

    def test_a_policy_listing_the_folder_keeps_one_entry_and_one_without_the_sections_is_refused(self):
        self.install_stubs()
        self.bind_mounts_on()
        self.assertEqual(self.onboard("y", "n", API_KEY, "gpt-test", "", "", "", "", "", "", "", "n").returncode, 0)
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
        self.assertEqual(self.onboard("n", "n", API_KEY, "gpt-test", "", "", "", "2444", chosen, "n").returncode, 0)
        env = self.root / ".env"
        text = env.read_text(encoding="utf-8")
        text = text.replace("KHAI_LLM_MAX_CONTEXT_TOKENS=128000", "KHAI_LLM_MAX_CONTEXT_TOKENS=16000")
        text = text.replace("KHAI_LLM_MAX_OUTPUT_TOKENS=1024", "KHAI_LLM_MAX_OUTPUT_TOKENS=512")
        env.write_text(text.rstrip("\n") + "\nKHAI_SANDBOX_MOUNTS=/srv/mirror:ro\n", encoding="utf-8")

        result = self.onboard("n", "n", "", "", "", "", "", "", "", "n")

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

    def test_declining_the_openshell_install_stops_before_anything_is_built(self):
        self.install_stubs(openshell=False)

        result = self.onboard("y", "n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("the sandbox needs OpenShell", result.stderr)
        self.assertFalse((self.root / ".env").exists())
        self.assertEqual([call[0] for call in self.calls("docker")], ["info"])

    def test_running_out_of_answers_fails_instead_of_looping(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", "n", API_KEY, "gpt-test", "", "abc")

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
