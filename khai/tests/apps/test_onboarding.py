# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""onboarding.sh and scripts/: run in a copy of the repository with stub docker/openshell/uv/curl.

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
SYSTEM_TOOLS = ("bash", "basename", "env", "cat", "cp", "date", "dirname", "grep", "head", "id", "mkdir", "mktemp", "mv", "rm")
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
  "sandbox get") exit 1 ;;
esac
"""
API_KEY = "sk-onboarding-secret"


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

    def copy_repository(self):
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        for name in ("onboarding.sh", ".env.example", "deploy/openshell/policy.yaml"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, self.root / name)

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

    def onboard(self, *answers):
        environment = {"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log)}
        return subprocess.run(
            ["bash", str(self.root / "onboarding.sh")],
            input="\n".join(answers) + "\n",
            capture_output=True,
            check=False,
            text=True,
            env=environment,
            timeout=30,
        )

    def calls(self, tool):
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [line.split("\t")[1:] for line in lines if line.split("\t")[0] == tool]

    def settings(self):
        return parse_dotenv((self.root / ".env").read_text(encoding="utf-8"))

    def test_docker_mode_writes_env_runs_the_container_and_installs_the_cli(self):
        self.install_stubs(openshell=False)

        result = self.onboard("n", API_KEY, "gpt-test", "", "abc", "", "", "2444", "")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "docker")
        self.assertEqual(settings["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(settings["KHAI_LLM_MODEL"], "gpt-test")
        self.assertEqual(settings["KHAI_LLM_BASE_URL"], "https://api.openai.com/v1")
        self.assertNotIn("KHAI_LLM_MAX_CONTEXT_TOKENS", settings)
        self.assertNotIn("KHAI_LLM_MAX_OUTPUT_TOKENS", settings)
        self.assertEqual(settings["KHAI_GATEWAY_PORT"], "8650")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "0.0.0.0")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(settings["KHAI_CHAT_SYSTEM_PROMPT"][:23], "You are a helpful assis")
        self.assertIn("# --- Worker listener", (self.root / ".env").read_text(encoding="utf-8"))
        self.assertEqual(stat.S_IMODE((self.root / ".env").stat().st_mode), 0o600)
        self.assertIn("abc is not a port number", result.stderr)

        docker = self.calls("docker")
        self.assertIn(["build", "-t", "khai-gateway:v1.0", "-f", f"{self.root}/Dockerfile", str(self.root)], docker)
        run = next(call for call in docker if call[0] == "run")
        self.assertEqual(run[:5], ["run", "--detach", "--name", "khai-gateway", "--network"])
        self.assertEqual((run[5], run[-1]), ("host", "khai-gateway:v1.0"))
        passed = parse_dotenv(Path(f"{self.log}.env-file").read_text(encoding="utf-8"))
        self.assertEqual(passed["KHAI_LLM_API_KEY"], API_KEY)
        self.assertEqual(passed["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertFalse([key for key in passed if key.startswith(("KHAI_DEPLOY_", "KHAI_SANDBOX_", "KHAI_CONTAINER_"))])
        self.assertEqual(self.calls("uv"), [["sync", "--locked", "--inexact", "--extra", "apps"]])
        self.assertEqual(self.calls("curl")[0][-1], "http://127.0.0.1:8650/v1/user")
        self.assertNotIn(API_KEY, result.stdout + result.stderr)

    def test_openshell_mode_creates_the_sandbox_with_both_forwards(self):
        self.install_stubs()

        result = self.onboard("y", API_KEY, "gpt-test", "", "", "10.1.2.3", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual(settings["KHAI_DEPLOY_MODE"], "openshell")
        self.assertEqual(settings["KHAI_SANDBOX_NAME"], "khai-sandbox")
        self.assertEqual(settings["KHAI_SANDBOX_POLICY_FILE"], "deploy/openshell/policy.yaml")
        self.assertEqual(settings["KHAI_WORKER_LISTENER_ADDRESS"], "10.1.2.3")

        openshell = self.calls("openshell")
        create = next(call for call in openshell if call[:2] == ["sandbox", "create"])
        self.assertEqual(
            create[2:8],
            ["--name", "khai-sandbox", "--from", "khai-gateway:v1.0", "--policy", f"{self.root}/deploy/openshell/policy.yaml"],
        )
        self.assertEqual(create[-8:], ["--detach", "--", "uv", "run", "--no-sync", "khai", "gateway", "serve"])
        passed = dict(create[index + 1].split("=", 1) for index, word in enumerate(create) if word == "--env")
        # Inside the sandbox the listener binds every interface; the forward binds the chosen one.
        self.assertEqual(passed["KHAI_WORKER_LISTENER_ADDRESS"], "0.0.0.0")
        self.assertEqual(passed["KHAI_LLM_API_KEY"], API_KEY)
        self.assertNotIn("KHAI_SANDBOX_NAME", passed)
        forwards = [call[2] for call in openshell if call[:2] == ["forward", "start"]]
        self.assertEqual(forwards, ["127.0.0.1:8650", "10.1.2.3:2333"])
        self.assertEqual(self.calls("uv"), [])
        self.assertIn("scripts/sandbox.sh", result.stdout)

    def test_sandbox_mounts_become_same_path_bind_mounts_and_stay_out_of_the_gateway(self):
        self.install_stubs()
        self.assertEqual(self.onboard("y", API_KEY, "gpt-test", "", "", "", "", "", "", "n").returncode, 0)
        with (self.root / ".env").open("a", encoding="utf-8") as env:
            env.write("KHAI_SANDBOX_MOUNTS=/srv/khai,/srv/mirror:ro\n")
        self.log.unlink()

        result = subprocess.run(
            ["bash", str(self.root / "scripts/sandbox.sh"), "create"],
            capture_output=True,
            check=False,
            text=True,
            env={"PATH": str(self.bin), "HOME": str(self.home), "STUB_LOG": str(self.log)},
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in self.calls("openshell") if call[:2] == ["sandbox", "create"])
        config = json.loads(create[create.index("--driver-config-json") + 1])
        self.assertEqual(
            config,
            {
                "docker": {
                    "mounts": [
                        {"type": "bind", "source": "/srv/khai", "target": "/srv/khai", "read_only": False},
                        {"type": "bind", "source": "/srv/mirror", "target": "/srv/mirror", "read_only": True},
                    ]
                }
            },
        )
        passed = [create[index + 1] for index, word in enumerate(create) if word == "--env"]
        self.assertFalse([value for value in passed if value.startswith("KHAI_SANDBOX_MOUNTS=")])

    def test_running_again_offers_the_current_settings_and_keeps_a_backup(self):
        self.install_stubs(openshell=False)
        self.assertEqual(self.onboard("n", API_KEY, "gpt-test", "", "", "", "2444", "n").returncode, 0)
        with (self.root / ".env").open("a", encoding="utf-8") as stream:
            stream.write("\nKHAI_LLM_MAX_CONTEXT_TOKENS=16000\nKHAI_LLM_MAX_OUTPUT_TOKENS=512\n")

        result = self.onboard("n", "", "", "", "", "", "", "n")

        self.assertEqual(result.returncode, 0, result.stderr)
        settings = self.settings()
        self.assertEqual((settings["KHAI_LLM_API_KEY"], settings["KHAI_LLM_MODEL"]), (API_KEY, "gpt-test"))
        self.assertEqual(settings["KHAI_WORKER_LISTENER_PORT"], "2444")
        self.assertEqual(settings["KHAI_LLM_MAX_CONTEXT_TOKENS"], "16000")
        self.assertEqual(settings["KHAI_LLM_MAX_OUTPUT_TOKENS"], "512")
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

        result = self.onboard("n", API_KEY, "gpt-test", "", "abc")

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
