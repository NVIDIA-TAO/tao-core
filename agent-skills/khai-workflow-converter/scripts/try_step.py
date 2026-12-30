#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one step of type docker the way a KHAI worker runs it, without KHAI.

A program that works in your own shell can still fail in KHAI, because KHAI gives it less: no network, another user,
read-only inputs, no writable home folder, and the image's own entrypoint is not used. This script makes the same
conditions, fills in the command of the step card (skill.yaml), runs it, and checks the outputs that the card promises.

    python3 try_step.py my-pipeline/score --input rows=/data/rows.jsonl --with threshold=0.8 --out /tmp/try-score
    python3 try_step.py my-pipeline/choose --input scores=@/tmp/try-score/outputs/scores.json --out /tmp/try-choose

Values: a file or a folder is given by its path. A plain value is given as text (0.8, true, abc). A JSON value is given
as JSON text, or as @file. An input that you leave out is empty, as it is in KHAI when nothing gives it a value.

It needs Python 3.9 or newer, PyYAML and Docker. It is no replacement for "khai workflow check", which checks the whole
form of a card and how the steps fit together. try_workflow.py, beside this script, runs all steps of a workflow.yaml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("This script needs PyYAML: pip install pyyaml")

REFERENCE = re.compile(r"\$\{([^{}]*)\}")
SOURCES = ("inputs", "with", "plan", "loop", "skill", "step", "outputs")
KEEP_OPEN = "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done"
CAPABILITIES = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETGID", "SETUID")
INSIDE = "/khai/jobs/try"  # where the program finds its files
SHELL_WORDS = {"&&", "||", "|", ";", ">", ">>", "<", "2>&1", "&"}
UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
KINDS = {
    "string": (str,), "integer": (int,), "number": (int, float),
    "boolean": (bool,), "object": (dict,), "array": (list,),
}
NO_ANSWER = r"could not resolve|name resolution|name or service not known|network is unreachable|connection refused|max retries"
HINTS = (  # what the log says -> why that happens in KHAI
    (r"permission denied|read-only file system|permissionerror",
     "The program may write only to ${step.outputs}. HOME, the working folder of the image and the inputs are closed to "
     "it. Give it --out=${step.outputs}, and set env: {HOME: \"${step.outputs}\"} when a library wants a cache."),
    (r"getpwuid|no user exists for uid|cannot find name for user",
     "The program runs with a user number that the image does not know. Set env: {USER: khai, HOME: \"${step.outputs}\"}."),
    (r"no such file or directory|filenotfounderror",
     "The container has only the inputs of the card and the files of the skill (${skill.dir}). So this is a path of your "
     "own machine, a file that an earlier step left behind, or a file that is missing in the input itself."),
    (r"exec format error", "The image is made for another processor (x86 or ARM). Build a multi-arch image."),
    (r"out of memory", "The step needs more memory than this GPU or machine has."),
    (r"bus error|shared memory|shm", "Ask for more shared memory: requirements: {shm: 16g}."),
)


class Wrong(Exception):
    """Something that KHAI would refuse too, in words that say what to change."""


# ---- the card ----------------------------------------------------------------------------------------------
def read_card(folder: Path, step: str | None) -> dict:
    """The step of the skill in ``folder``."""
    file = folder / "skill.yaml"
    if not file.is_file():
        raise Wrong(f"{file} does not exist. Give the folder of a step, which has a skill.yaml")
    card = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(card, dict) or card.get("apiVersion") != "khai.skill/v1":
        raise Wrong(f"{file}: apiVersion must be khai.skill/v1")
    if card.get("name") != folder.name:
        raise Wrong(f"{file}: name must be the name of the folder, {folder.name}")
    if "steps" in card:
        if step not in card["steps"]:
            raise Wrong(f"{file} has several steps. Say which one with --step: {', '.join(card['steps'])}")
        card = card["steps"][step]
    return card


def check_docker(card: dict) -> None:
    """Refuse a card that cannot run here, or that KHAI would refuse."""
    task = card.get("task") or {}
    if task.get("type") != "docker":
        raise Wrong(f"This step has the type {task.get('type')}. Only a step of type docker can be tried here")
    if "command" not in task:
        raise Wrong("The step has no command. A job: is only for KHAI's own steps")
    if names := unread(card):
        raise Wrong(f"The task never reads the input {', '.join(names)}. KHAI refuses such a card. Use it in command or env")


def image_of(folder: Path, short: str) -> str:
    """The address of an image from the front matter of a master skill beside or above the step."""
    found = {}
    for place in [folder.parent, *sorted(folder.parent.iterdir()), *sorted(folder.parent.parent.iterdir())]:
        file = place / "SKILL.md"
        if place.is_dir() and file.is_file():
            parts = file.read_text(encoding="utf-8").split("---", 2)
            front = yaml.safe_load(parts[1]) if len(parts) == 3 and not parts[0].strip() else None
            address = ((front or {}).get("images") or {}).get(short)
            if address:
                found[address] = file
    if len(found) == 1:
        return next(iter(found))
    if found:
        raise Wrong(f"Several master skills name an image {short}: {', '.join(found)}. Say which one with --image")
    raise Wrong(f"No SKILL.md near this step has the image {short} under images:. Add it, or give --image")


# ---- values --------------------------------------------------------------------------------------------------
def put(plan: dict, name: str, value) -> None:
    """Save an answer of the user under its name, which can have a group: ``data.rows``."""
    *groups, last = name.split(".")
    for group in groups:
        plan = plan.setdefault(group, {})
    plan[last] = value


def pairs(items: list[str], option: str) -> dict[str, str]:
    """``name=value`` options as a mapping."""
    found = {}
    for item in items:
        name, equals, value = item.partition("=")
        if not equals:
            raise Wrong(f"{option} {item}: write {option} name=value")
        found[name] = value
    return found


def plain(text: str, kind: str, name: str):
    """A value of a ``type:`` from the command line."""
    if text.startswith("@"):
        text = Path(text[1:]).expanduser().read_text(encoding="utf-8")
    elif kind == "string":
        return text
    try:
        return json.loads(text)
    except ValueError:
        if kind == "json":
            return text
        raise Wrong(f"{name} takes {kind}, not {text[:60]!r}") from None


def problem(value, rule: dict) -> str | None:
    """What is wrong with ``value`` under the rule of a card."""
    kind = rule.get("type")
    if kind in KINDS and (not isinstance(value, KINDS[kind]) or (isinstance(value, bool) and kind != "boolean")):
        return f"must be {kind}, not {json.dumps(value)[:60]}"
    if "enum" in rule and value not in rule["enum"]:
        return f"must be one of {rule['enum']}, not {json.dumps(value)[:60]}"
    if "min" in rule and value < rule["min"]:
        return f"must be at least {rule['min']}, not {value}"
    if "max" in rule and value > rule["max"]:
        return f"must be at most {rule['max']}, not {value}"
    return None


def not_finite(value) -> bool:
    """Whether a JSON value has NaN or infinity in it, which KHAI refuses."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(map(not_finite, value.values()))
    return isinstance(value, list) and any(map(not_finite, value))


def look_up(value, path: list[str]):
    """The value at ``path``; None when there is none."""
    for part in path:
        value = value.get(part) if isinstance(value, dict) else None
    return value


class Files:
    """The folder of the try. ``inside``: its path as the program sees it."""

    def __init__(self, folder: Path, inside: str) -> None:
        self.folder, self.inside, self.mounts = folder, inside, []
        for name in ("inputs", "outputs"):
            (folder / name).mkdir(parents=True)

    def add(self, name: str, source: Path) -> str:
        """Put a file into the inputs folder; its path for the program."""
        target = self.folder / "inputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)  # without the right to execute, as in KHAI
            target.chmod(0o644)
        return f"{self.inside}/inputs/{name}"

    def document(self, name: str, value) -> str:
        """Write a JSON value into the inputs folder; its path for the program."""
        target = self.folder / "inputs" / name
        target.write_text(json.dumps(value, indent=1), encoding="utf-8")
        return f"{self.inside}/inputs/{name}"

    def stored(self, value, beside: Path):
        """A JSON output of an earlier try, with the files that it names (path and schema) as KHAI hands them on."""
        if isinstance(value, dict) and value.keys() == {"path", "schema"}:
            source = beside / value["path"]
            sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
            return {"uri": f"file://{self.add(sha256, source)}", "sha256": sha256, "schema": value["schema"]}
        if isinstance(value, dict):
            return {name: self.stored(child, beside) for name, child in value.items()}
        return [self.stored(child, beside) for child in value] if isinstance(value, list) else value


def read_inputs(card: dict, given: dict[str, str], files: Files, local: bool) -> dict:
    """What stands for each input in the command: a plain value, or a path. None: it is empty."""
    rules, found = card.get("inputs") or {}, {}
    if unknown := given.keys() - rules.keys():
        raise Wrong(f"The card has no input {', '.join(sorted(unknown))}. It has {', '.join(rules) or 'none'}")
    for name, rule in rules.items():
        if name not in given:
            if rule.get("required", True) is True:
                raise Wrong(f"The input {name} is required. In KHAI, a step whose required input is empty is skipped. "
                            f"Give --input {name}=…")
            found[name] = None
        elif "type" in rule:
            value = plain(given[name], rule["type"], f"The input {name}")
            if text := problem(value, rule):
                raise Wrong(f"The input {name} {text}")
            if given[name].startswith("@"):
                value = files.stored(value, Path(given[name][1:]).expanduser().resolve().parent)
            found[name] = files.document(f"inputs-{name}.json", value) if isinstance(value, (dict, list)) else value
        else:
            path = Path(given[name].removeprefix("@")).expanduser().resolve()
            if rule["format"] == "folder":
                if not path.is_dir():
                    raise Wrong(f"The input {name} takes a folder, and {path} is none")
                inside = str(path) if local else f"/khai/data/{name}"
                files.mounts.append((path, inside))
                found[name] = inside
            elif not path.is_file():
                raise Wrong(f"The input {name} takes a file, and {path} is none")
            else:
                found[name] = files.add(f"named/{name}/{path.name}", path)
    return found


def read_settings(card: dict, given: dict[str, str], plan: dict, files: Files) -> dict:
    """What stands for each setting in the command."""
    rules, found = card.get("params") or {}, {}
    if unknown := given.keys() - rules.keys():
        raise Wrong(f"The card has no setting {', '.join(sorted(unknown))}. It has {', '.join(rules) or 'none'}")
    for name, rule in rules.items():
        value = plain(given[name], rule["type"], f"The setting {name}") if name in given else rule.get("default")
        if isinstance(value, str) and (match := REFERENCE.fullmatch(value)):
            value = look_up({"plan": plan}, match[1].split("."))
        if value is None:
            if rule.get("required", True):
                raise Wrong(f"The setting {name} has no value and no default. KHAI ends such a step with bad_request. "
                            f"Give --with {name}=…")
        elif text := problem(value, rule):
            raise Wrong(f"The setting {name} {text}")
        found[name] = files.document(f"with-{name}.json", value) if isinstance(value, (dict, list)) else value
    return found


# ---- the command ----------------------------------------------------------------------------------------------
def fill(text: str, scope: dict) -> str | None:
    """One argument with its values. None: it is one empty reference, and KHAI leaves the argument out."""
    def value_of(path: str):
        source, *rest = path.split(".")
        if source not in SOURCES or not rest or not re.fullmatch(r"[A-Za-z0-9_.-]+", path):
            raise Wrong(f"${{{path}}}: a reference is a plain name such as ${{inputs.rows}}. There are no formulas")
        return look_up(scope.get(source), rest)

    def as_text(value) -> str:
        return value if isinstance(value, str) else json.dumps(value)

    if match := REFERENCE.fullmatch(text):
        value = value_of(match[1])
        return None if value is None else as_text(value)

    def inner(match) -> str:
        value = value_of(match[1])
        if value is None:
            raise Wrong(f"{match[0]} is empty, but the argument {text!r} needs it. KHAI ends such a step with bad_request. "
                        "Make the reference an argument of its own: KHAI leaves an empty one out")
        return as_text(value)
    return REFERENCE.sub(inner, text)


def unread(card: dict) -> list[str]:
    """The inputs that the program never gets."""
    task = json.dumps([card["task"]["command"], card["task"].get("env") or {}])
    return [name for name in card.get("inputs") or {} if not re.search(rf"\$\{{inputs\.{re.escape(name)}[.}}]", task)]


def seconds(value) -> int:
    """A duration of a card."""
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"([1-9][0-9]*)([smhd])", str(value))
    if not match:
        raise Wrong(f"timeout: {value} is no duration such as 90s, 30m or 2h")
    return int(match[1]) * UNITS[match[2]]


def server_environment(card: dict, servers: dict[str, str], local: bool) -> tuple[dict[str, str], list[str]]:
    """What the program is told about the servers of its card, and the names of the keys that it gets."""
    needs = card.get("requirements") or {}
    listed = needs.get("network") or "none"
    told, keys = {}, []
    for name in [] if listed == "none" else listed:
        if name not in servers:
            raise Wrong(f"The card calls the server {name}. Give --server {name}=<url>[,model=<model>][,key=<variable>]")
        url, *rest = servers[name].split(",")
        more = pairs(rest, "--server")
        prefix = name.upper().replace("-", "_")
        told[f"{prefix}_URL"] = url if local else re.sub(r"//(localhost|127\.0\.0\.1)", "//host.docker.internal", url)
        if "model" in more:
            told[f"{prefix}_MODEL"] = more["model"]
        if "key" in more and name in (needs.get("secrets") or []):
            if more["key"] not in os.environ:
                raise Wrong(f"The variable {more['key']} with the key of {name} is not set in this shell")
            told[f"{prefix}_KEY_ENV"] = more["key"]
            keys.append(more["key"])
    return told, keys


def gpus_for(card: dict, given: str | None) -> str | None:
    """The GPUs of this machine for the step, from the option --gpus."""
    wanted = (card.get("requirements") or {}).get("gpu")
    if not wanted:
        return None
    if not given:
        raise Wrong(f"The step asks for GPUs (gpu: {wanted}). Say which ones of this machine with --gpus 0, or try it without one "
                    "with --gpus none, when the program can do that")
    return None if given == "none" else given


def run_in_docker(card: dict, command: list[str], env: dict, keys: list[str], files: Files, options) -> tuple[int, str]:
    """Open the container, run the program in it, and remove it. The exit code and the log."""
    needs, name = card.get("requirements") or {}, f"khai-try-{uuid.uuid4().hex[:10]}"
    start = ["docker", "run", "-d", "--name", name, "--init", "--cap-drop", "ALL"]
    for capability in CAPABILITIES:
        start += ["--cap-add", capability]
    start += ["--security-opt", "no-new-privileges:true", "--pids-limit", "16384", "--shm-size", str(needs.get("shm", "8g"))]
    start += ["--user", options.user]
    alone = (needs.get("network") or "none") == "none"
    start += ["--network", "none"] if alone else ["--add-host", "host.docker.internal:host-gateway"]
    if needs.get("memory"):
        start += ["--memory", str(needs["memory"])]
    if needs.get("cpus"):
        start += ["--cpus", str(needs["cpus"])]
    if gpus := gpus_for(card, options.gpus):
        count = len(gpus.split(","))
        start += ["--gpus", f'"device={gpus}"', "-e", f"CUDA_VISIBLE_DEVICES={','.join(map(str, range(count)))}"]
    else:
        start += ["-e", "NVIDIA_VISIBLE_DEVICES=void"]
    start += ["-v", f"{files.folder}:{INSIDE}", "-v", f"{files.folder / 'inputs'}:{INSIDE}/inputs:ro"]
    for source, inside in files.mounts:
        start += ["-v", f"{source}:{inside}:ro"]
    opened = subprocess.run([*start, "--entrypoint", "sh", options.image, "-c", KEEP_OPEN], capture_output=True, text=True)
    if opened.returncode:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        why = ("Is the image not in its registry yet? Then build it here, and give its local name with --image"
               if re.search(r"unable to find image|pull access denied|manifest unknown", opened.stderr, re.IGNORECASE) else
               "The image needs sh and sleep, because KHAI opens the container first and starts the program in it afterwards")
        raise Wrong(f"The container does not open: {opened.stderr.strip()[-600:]}\n{why}")
    try:
        execute = ["docker", "exec"]
        for key, value in env.items():
            execute += ["-e", f"{key}={value}"]
        for key in keys:
            execute += ["-e", key]  # docker reads the value from this shell, so it is in no command line
        return watch([*execute, name, *command], seconds(card.get("timeout", "24h")), None, None, keys)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def run_here(card: dict, command: list[str], env: dict, keys: list[str], files: Files) -> tuple[int, str]:
    """Run the program as a process of this machine: it shows less, but needs no Docker."""
    kept = {name: os.environ[name] for name in ("PATH", "LANG", "LD_LIBRARY_PATH", *keys) if name in os.environ}
    return watch(command, seconds(card.get("timeout", "24h")), {**kept, **env}, files.folder, keys)


def watch(command: list[str], limit: int, env: dict | None, folder: Path | None, keys: list[str]) -> tuple[int, str]:
    """Run a program, show what it prints without the values of ``keys``, and stop it at the time limit."""
    lines, stopped, hidden = [], threading.Event(), [os.environ[name] for name in keys if os.environ[name]]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                   env=env, cwd=folder)
    except OSError as error:
        return 127, str(error)

    def stop() -> None:
        stopped.set()
        process.kill()

    timer = threading.Timer(limit, stop)
    timer.start()
    try:
        for line in process.stdout:
            for value in hidden:
                line = line.replace(value, "[masked]")
            print(f"  | {line.rstrip()}")
            lines.append(line)
        code = process.wait()
    finally:
        timer.cancel()
    if stopped.is_set():
        raise Wrong(f"The step ran longer than its timeout, {limit} seconds. KHAI stops such a step")
    return code, "".join(lines)


# ---- what came out -----------------------------------------------------------------------------------------------
def read_outputs(card: dict, folder: Path) -> tuple[dict, list[str]]:
    """The outputs of the card with what is wrong with them. A file with a format is shown by its path."""
    found, wrong = {}, []
    for name, rule in card["outputs"].items():
        if "path" not in rule:
            wrong.append(f"{name}: an output of a command needs a path: the file that the program writes for it")
            continue
        file = folder / rule["path"]
        if not file.resolve().is_relative_to(folder.resolve()):
            wrong.append(f"{name}: {rule['path']} leads out of the outputs folder")
        elif not file.is_file():
            what = "is a folder. An output is one file, so pack it into an archive" if file.is_dir() else "was not written"
            if rule.get("required", True):
                wrong.append(f"{name}: {rule['path']} {what}")
            found[name] = None
        elif "format" in rule and not rule["format"].startswith("khai."):
            found[name] = str(file)
        else:
            try:
                value = json.loads(file.read_text(encoding="utf-8"))
            except ValueError as error:
                wrong.append(f"{name}: {rule['path']} is no JSON ({error}). An output with a type is a JSON file")
                continue
            if value is None and rule.get("required", True):
                wrong.append(f"{name}: {rule['path']} holds null, which counts as missing")
            elif value is not None and (text := problem(value, rule)):
                wrong.append(f"{name}: {text}")
            elif not_finite(value):
                wrong.append(f"{name}: holds NaN or infinity, which KHAI refuses")
            wrong += [f"{name}: names the file {path}, which was not written" for path in named_files(value)
                      if not (folder / path).is_file()]
            found[name] = value
    return found, wrong


def named_files(value) -> list[str]:
    """The written files that a JSON output names."""
    if isinstance(value, dict) and value.keys() == {"path", "schema"}:
        return [str(value["path"])]
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [path for child in children for path in named_files(child)]


def hints(card: dict, log: str) -> list[str]:
    """Why the program may have failed, from what it has printed."""
    found = []
    if re.search(NO_ANSWER, log, re.IGNORECASE):
        listed = (card.get("requirements") or {}).get("network") or "none"
        found.append(
            "A step has no network. Put the file (weights, packages) into the image, or take it as an input. For a server, list it "
            "under requirements.network and try it with --server." if listed == "none" else
            f"The server {', '.join(listed)} does not answer at the address that you gave with --server. Does it run? localhost is "
            "this machine, and the server must listen on 0.0.0.0, not only on 127.0.0.1.")
    return found + [hint for pattern, hint in HINTS if re.search(pattern, log, re.IGNORECASE)]


def report(card: dict, folder: Path, code: int, log: str) -> tuple[int, dict]:
    """Say what the step gave. The exit code of this script, and the outputs."""
    if code:
        print(f"\nFAILED: the program ended with exit code {code}. In KHAI the step fails with program_error")
        for hint in hints(card, log):
            print(f"- {hint}")
        return 1, {}
    found, wrong = read_outputs(card, folder)
    print("\nOutputs:")
    for name, value in found.items():
        rule = card["outputs"][name]
        shown = "empty: a step that must have it is skipped" if value is None else json.dumps(value)[:200]
        print(f"- {name} ({rule.get('format') or rule.get('type')}): {shown}")
    kept = {rule.get("path") for rule in card["outputs"].values()} | {p for v in found.values() for p in named_files(v)}
    lost = sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())
    lost = [path for path in lost if path not in kept]
    if lost:
        print(f"Not an output, so gone when the step ends: {', '.join(lost[:8])}{' …' if len(lost) > 8 else ''}")
    for rule in card.get("stop_if") or []:
        value = look_up({"outputs": found}, REFERENCE.fullmatch(rule["value"])[1].split("."))
        if value == rule["equals"] and isinstance(value, bool) == isinstance(rule["equals"], bool):
            times = f", when it happens {rule['in_a_row']} times in a row" if "in_a_row" in rule else ""
            print(f"In a loop, no further round begins after this one: {rule['reason']}{times}")
    if wrong:
        print("\nFAILED: the program ended well, but the outputs do not fit (bad_output in KHAI):")
        print("\n".join(f"- {text}" for text in wrong))
        return 1, found
    print("\nOK: the step does what its card says")
    return 0, found


def run_step(folder: Path, card: dict, given: dict, settings: dict, plan: dict, round: int, out: Path, options) -> tuple[int, dict]:
    """Run one step of type docker in the new folder ``out``. ``options``: image, gpus, server, user, no_docker, show."""
    if not options.no_docker and not options.show:
        if gpus_for(card, options.gpus) is None and (card.get("requirements") or {}).get("gpu"):
            print("NOTE: the card asks for a GPU, and this try has none. It is a weaker test. Say so in your report")
    files = Files(out, str(out) if options.no_docker else INSIDE)
    scope = {
        "inputs": read_inputs(card, given, files, options.no_docker),
        "with": read_settings(card, settings, plan, files),
        "plan": plan,
        "loop": {"round": round},
        "step": {"inputs": f"{files.inside}/inputs", "outputs": f"{files.inside}/outputs"},
    }
    if "${skill.dir}" in json.dumps(card["task"]):
        for path in skill_files(folder):
            files.add("skill/" + "/".join(path.relative_to(folder).parts), path)
        scope["skill"] = {"dir": f"{files.inside}/inputs/skill"}
    command = [one for one in (fill(str(text), scope) for text in card["task"]["command"]) if one is not None]
    env = {name: fill(str(text), scope) for name, text in (card["task"].get("env") or {}).items()}
    told, keys = server_environment(card, pairs(options.server, "--server"), options.no_docker)
    env = {**told, **{name: value for name, value in env.items() if value is not None}}
    print(f"$ {shlex.join(command)}")
    if odd := [one for one in command if one in SHELL_WORDS or re.search(r"(?<!\\)\$[A-Za-z_]", one)]:
        print(f"NOTE: no shell reads this command, so the program gets {', '.join(odd)} as plain text. When you need a "
              "shell, write a small script and start it with bash or sh")
    if options.show:
        return 0, {}
    if options.no_docker:
        code, log = run_here(card, command, env, keys, files)
    else:
        code, log = run_in_docker(card, command, env, keys, files, options)
    (out / "log.txt").write_text(log, encoding="utf-8")
    return report(card, out / "outputs", code, log)


def skill_files(folder: Path) -> list[Path]:
    """The files of a skill that KHAI hands to its steps: no hidden ones, and no __pycache__."""
    return [path for path in sorted(folder.rglob("*")) if path.is_file()
            and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(folder).parts)]


def common_options(parser: argparse.ArgumentParser) -> None:
    """The options that say how this machine stands in for a worker."""
    parser.add_argument("--gpus", help="GPU ids of this machine, such as 0 or 0,1, or none")
    parser.add_argument("--server", action="append", default=[], metavar="NAME=URL[,model=M][,key=VARIABLE]")
    parser.add_argument("--user", default=f"{os.getuid()}:{os.getgid()}", help="user:group of the program (default: yours)")
    parser.add_argument("--no-docker", action="store_true", help="run programs as processes of this machine: a weaker test")


def main() -> int:
    """Read the options, run the step, and say how it went."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the folder of the step, with its skill.yaml")
    parser.add_argument("--step", help="which step, when skill.yaml has several under steps:")
    parser.add_argument("--input", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--with", dest="settings", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--plan", action="append", default=[], metavar="NAME=VALUE", help="an answer of the user, ${plan.NAME}")
    parser.add_argument("--round", type=int, default=1, help="${loop.round}")
    parser.add_argument("--image", help="the address of the image (default: from the master skill beside or above the step)")
    parser.add_argument("--out", type=Path, help="a new folder for this try (default: ./khai-try-<step>)")
    parser.add_argument("--show", action="store_true", help="only print the command")
    common_options(parser)
    options = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    try:
        folder = options.folder.resolve()
        card = read_card(folder, options.step)
        check_docker(card)
        out = (options.out or Path(f"khai-try-{options.step or folder.name}")).resolve()
        if out.exists() and any(out.iterdir()):
            raise Wrong(f"{out} is not empty. Give another folder with --out, so that old outputs do not hide a mistake")
        if options.gpus not in (None, "none") and not (card.get("requirements") or {}).get("gpu"):
            raise Wrong("The card asks for no GPU, so KHAI gives it none. Write requirements: {gpu: 1}")
        if not options.no_docker:
            options.image = options.image or image_of(folder, card["task"]["image"])
        plan = {}
        for name, value in pairs(options.plan, "--plan").items():
            put(plan, name, plain(value, "json", name))
        given, settings = pairs(options.input, "--input"), pairs(options.settings, "--with")
        return run_step(folder, card, given, settings, plan, options.round, out, options)[0]
    except Wrong as error:
        print(f"WRONG: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
