#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a whole workflow.yaml on this machine, one step after the other, without KHAI.

It reads the workflow file as KHAI's engine does: it hands the outputs of one step to the next, skips a step whose required
input is empty, repeats the loop, hands values from round to round, obeys stop_if, and collects what deliver names. Each
docker step runs under a worker's conditions (see try_step.py, which must be in the same folder).

    python3 try_workflow.py khai-skills/my-pipeline --plan data.rows=/data/rows.jsonl --plan rounds=2 --out /tmp/try

Agent steps: there is no language model here, so somebody has to answer in its place. The script stops at such a step, says
where the task is (task.json) and where the answer goes (answer.json). Write the answer, and start the same command again: it
goes on from there. Or give all answers at once, such as the choices from an old log:

    --answers answers.yaml        # review: [{lr: 0.1, note: first}, {lr: 0.05, note: second}], one for each round

Started again with the same --out, it runs only what has changed: a finished step with the same card, files and values is not
repeated. That is what KHAI does, too.

What it cannot show: a real agent, several steps at the same time, other machines and processors, the budget, retries.
Exit code: 0 all is well, 1 a step has failed, 2 something is wrong in the files, 3 an agent step waits for its answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import try_step
from try_step import REFERENCE, Wrong, look_up, pairs, plain, problem, put, yaml

WAITS = 3
RULE = {"type", "format"}  # what makes a mapping under asks a question, and not a group


class Waits(Exception):
    """An agent step needs an answer."""


class Failed(Exception):
    """A step has failed, and nothing says how to go on without it."""


def file_hash(path: Path) -> str:
    """What stands for a file or a folder when two tries are compared. A folder: its names, sizes and times."""
    if path.is_dir():
        listing = [(str(one.relative_to(path)), one.stat().st_size, one.stat().st_mtime_ns) for one in sorted(path.rglob("*"))]
        return hashlib.sha256(json.dumps(listing).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def whole(value) -> str | None:
    """The name in a text that is exactly one reference."""
    match = REFERENCE.fullmatch(value) if isinstance(value, str) else None
    return match[1] if match else None


def references(value) -> list[str]:
    """Every reference in a part of a file."""
    return REFERENCE.findall(json.dumps(value))


class Workflow:
    """The files of a pipeline: the master skill, its workflow.yaml and the cards that it uses."""

    def __init__(self, master: Path) -> None:
        self.master = master.resolve()
        self.front = self._front()
        file = self.master / "workflow.yaml"
        if not file.is_file():
            raise Wrong(f"{file} does not exist. Without it, KHAI's supervisor connects the steps for each plan. Write one plan by hand "
                        "to try the steps together")
        self.body = yaml.safe_load(file.read_text(encoding="utf-8"))
        self.steps = self.body.get("steps") or []
        self.asks = {name: rule for name, rule in self._questions(self.front.get("asks") or {})}
        self.cards, loops = {}, 0
        for step, in_loop in self.all_steps():
            for key in ("id", "uses"):
                if key not in step:
                    raise Wrong(f"A step in workflow.yaml has no {key}: {json.dumps(step)[:120]}")
            if step["id"] in self.cards:
                raise Wrong(f"Two steps have the id {step['id']}")
            self.cards[step["id"]] = (*self._card(step), in_loop)
        loops = sum("loop" in one for one in self.steps)
        if loops > 1:
            raise Wrong("A workflow file can have one loop")

    def _front(self) -> dict:
        file = self.master / "SKILL.md"
        parts = file.read_text(encoding="utf-8").split("---", 2) if file.is_file() else []
        if len(parts) != 3:
            raise Wrong(f"{file} must begin with YAML front matter: name, description, images, asks")
        return yaml.safe_load(parts[1])

    @staticmethod
    def _questions(asks: dict):
        for name, rule in asks.items():
            if isinstance(rule, dict) and not RULE & rule.keys():
                yield from ((f"{name}.{inner}", one) for inner, one in Workflow._questions(rule))
            elif isinstance(rule, dict):
                yield name, rule
            else:
                yield name, {"type": rule} if rule in {*try_step.KINDS, "json"} else {"format": rule}

    def all_steps(self):
        """Each step with whether it is in the loop."""
        for item in self.steps:
            if "loop" in item:
                yield from ((step, True) for step in item["loop"].get("steps") or [])
            else:
                yield item, False

    def _card(self, step: dict) -> tuple[Path, dict]:
        """The folder of the step's skill, and its card."""
        parts = step["uses"].split("/")
        for length in range(len(parts), 0, -1):
            folder = self.master.parent.joinpath(*parts[:length])
            if (folder / "skill.yaml").is_file() and len(parts) - length < 2:
                card = try_step.read_card(folder, parts[length] if length < len(parts) else None)
                for place, rules in (("inputs", "inputs"), ("with", "params")):
                    if unknown := (step.get(place) or {}).keys() - (card.get(rules) or {}).keys():
                        raise Wrong(f"{step['id']}: {step['uses']} has no {place} {', '.join(sorted(unknown))}")
                return folder, card
        raise Wrong(f"{step['id']}: there is no step card {step['uses']} below {self.master.parent}")

    # ---- the answers of the user -----------------------------------------------------------------------------
    def answers(self, given: dict[str, str]) -> dict:
        """The values of the plan: what the caller gives, or the defaults that KHAI would take."""
        rules, plan = self._asked(), {}
        if unknown := given.keys() - rules.keys():
            raise Wrong(f"No step reads the answer {', '.join(sorted(unknown))}. The questions are {', '.join(rules) or 'none'}")
        missing = []
        for name, rule in rules.items():
            if name not in given:
                value = rule.get("default")
                if value is None and rule.get("required", True):
                    missing.append(name)
            elif "format" in rule:
                value = str(Path(given[name]).expanduser().resolve())
                if not (Path(value).is_dir() if rule["format"] == "folder" else Path(value).is_file()):
                    raise Wrong(f"The answer {name}: there is no {'folder' if rule['format'] == 'folder' else 'file'} {value}")
            else:
                value = plain(given[name], rule.get("type", "json"), f"The answer {name}")
                if text := problem(value, rule):
                    raise Wrong(f"The answer {name} {text}")
            put(plan, name, value)
        if missing:
            raise Wrong(f"The user has to answer {', '.join(missing)}. Give --plan <name>=<value> for each")
        return plan

    def _asked(self) -> dict[str, dict]:
        """Every question with its rule, from asks or from the one card that reads the answer."""
        found = {}
        for step, _ in self.all_steps():
            card = self.cards[step["id"]][1]
            for place, rules in (("inputs", card.get("inputs") or {}), ("with", card.get("params") or {})):
                for name, value in (step.get(place) or {}).items():
                    for one in references(value):
                        rule = rules[name] if whole(value) == one else {"type": "json"}
                        if one.startswith("plan."):
                            found.setdefault(one[5:], rule)
            for one in references({key: value for key, value in card.items() if key != "steps"}):
                if one.startswith("plan."):
                    found.setdefault(one[5:], {"type": "json"})
        for item in self.steps:
            for one in references((item.get("loop") or {}).get("max_rounds")):
                found.setdefault(one[5:], {"type": "integer"})
        return {name: {**({} if RULE & self.asks.get(name, {}).keys() else rule), **self.asks.get(name, {}),
                       **({"default": rule["default"]} if "default" in rule and "default" not in self.asks.get(name, {}) else {})}
                for name, rule in found.items()}


class Run:
    """One try of a workflow. ``steps``: what each step has given, as the references read it."""

    def __init__(self, workflow: Workflow, plan: dict, answers: dict, options) -> None:
        self.workflow, self.plan, self.answers, self.options = workflow, plan, answers, options
        self.out: Path = options.out
        self.steps, self.vars, self.log, self.counts = {}, {}, [], {}

    # ---- values --------------------------------------------------------------------------------------------
    def value(self, text, round: int = 0):
        """A value of the file: a reference, a plain value, or a mapping with references in it."""
        if isinstance(text, dict):
            return {name: self.value(one, round) for name, one in text.items()}
        if isinstance(text, list):
            return [self.value(one, round) for one in text]
        scope = {"plan": self.plan, "steps": self.steps, "vars": self.vars, "loop": {"round": round}}
        if name := whole(text):
            source, *path = name.split(".")
            if source not in scope:
                raise Wrong(f"${{{name}}} is not known here. A pipeline has plan, steps, vars and loop")
            if source == "steps":
                self._known_output(name, path)
            if source == "vars" and path[0] not in self.vars:
                raise Wrong(f"${{{name}}}: the loop has no variable {path[0]}. It has {', '.join(self.vars) or 'none'}")
            return look_up(scope[source], path)
        return try_step.fill(text, {"plan": self.plan, "loop": {"round": round}}) if isinstance(text, str) else text

    def _known_output(self, name: str, path: list[str]) -> None:
        """Refuse a name that no card has: an empty value would only skip steps without a word."""
        if path[0] not in self.workflow.cards:
            raise Wrong(f"${{{name}}}: there is no step {path[0]}")
        outputs = self.workflow.cards[path[0]][1]["outputs"]
        if len(path) < 3 or path[1] != "outputs" or path[2] not in outputs:
            raise Wrong(f"${{{name}}}: write ${{steps.{path[0]}.outputs.<name>}}. Its outputs are {', '.join(outputs)}")
        if path[0] not in self.steps:
            raise Wrong(f"${{{name}}}: {path[0]} stands below the step that reads it")
        value = self.steps[path[0]]["outputs"].get(path[2])
        if len(path) > 3 and isinstance(value, dict) and look_up(value, path[3:]) is None:
            print(f"NOTE: ${{{name}}} is empty: the output has {', '.join(value) or 'nothing'}. Is this a spelling mistake?")

    # ---- the file --------------------------------------------------------------------------------------------
    def all(self) -> str:
        """Run everything. Why it has ended."""
        why, stopped = "every step has run", None
        for item in self.workflow.steps:
            if "loop" in item:
                why = self._loop(item["loop"], stopped)
            else:
                self._step(item, 0)
                stopped = stopped or self._stop(item, 0)
        return why

    def _loop(self, loop: dict, stopped: str | None) -> str:
        """Run the rounds. ``stopped``: the rule of a step before the loop that has fired."""
        self.vars = {name: self.value(rule["start"]) for name, rule in (loop.get("vars") or {}).items()}
        if stopped:
            print(f"\n=== No round runs: a step before the loop said so ({stopped})")
            for step in loop["steps"]:
                self.steps[step["id"]] = {"outputs": {}}
            return stopped
        most, failures = self.value(loop["max_rounds"]), 0
        for round in range(1, most + 1):
            for step in loop["steps"]:  # a round does not see the results of the one before
                self.steps.pop(step["id"], None)
            reason = None
            try:
                for step in loop["steps"]:
                    if reason:
                        self.steps[step["id"]] = {"outputs": {}}
                        self.log.append((step["id"], round, "not run: the loop has ended"))
                        continue
                    if round == most and self._nobody_reads(step, loop):
                        self.steps[step["id"]] = {"outputs": {}}
                        self.log.append((step["id"], round, "not asked: the last round, so nobody reads its answer"))
                        continue
                    self._step(step, round)
                    reason = self._stop(step, round)
            except Failed:
                failures += 1
                if failures > (loop.get("allow_failed") or 0):
                    raise
                print(f"\nRound {round} is left out (allow_failed: {loop['allow_failed']})")
                for step in loop["steps"]:
                    self.steps.setdefault(step["id"], {"outputs": {}})
                continue
            new = {name: self.value(rule["next"], round) for name, rule in (loop.get("vars") or {}).items()}
            self.vars = {name: self.vars[name] if value is None else value for name, value in new.items()}
            if new:
                print(f"\nRound {round} hands on: " + ", ".join(
                    f"{name} = {'nothing yet' if value is None else short(value)}" for name, value in self.vars.items()))
            if reason:
                return f"{reason}, in round {round}"
        return f"max_rounds: {most}"

    def _nobody_reads(self, step: dict, loop: dict) -> bool:
        """Whether an agent step of the last round works only for a next round. KHAI runs it, but here somebody would have to
        answer for nothing."""
        if self.workflow.cards[step["id"]][1]["task"]["type"] != "agent":
            return False
        mine = f"steps.{step['id']}."
        after = self.workflow.steps[[item.get("loop") is loop for item in self.workflow.steps].index(True) + 1:]
        read = references([loop["steps"], after, self.workflow.body.get("deliver")])
        fed = {f"vars.{name}" for name, rule in (loop.get("vars") or {}).items() if str(whole(rule["next"])).startswith(mine)}
        late = references([after, self.workflow.body.get("deliver")])
        return not any(one.startswith(mine) for one in read) and not fed & {".".join(one.split(".")[:2]) for one in late}

    def _stop(self, step: dict, round: int) -> str | None:
        """The reason of the first stop rule that fires after a step."""
        outputs, fired = self.steps[step["id"]]["outputs"], None
        if not outputs:
            return None
        for number, rule in enumerate(self.workflow.cards[step["id"]][1].get("stop_if") or []):
            value = look_up({"outputs": outputs}, whole(rule["value"]).split("."))
            holds = value == rule["equals"] and isinstance(value, bool) == isinstance(rule["equals"], bool)
            if "in_a_row" in rule:
                needed, key = self.value(rule["in_a_row"]), (step["id"], number)
                if needed is None or not round:
                    continue
                self.counts[key] = self.counts.get(key, 0) + 1 if holds else 0
                holds = self.counts[key] >= needed
            fired = fired or (rule["reason"] if holds else None)
        return fired

    # ---- one step ----------------------------------------------------------------------------------------------
    def _step(self, step: dict, round: int) -> None:
        """Run a step, take its result from the last try, or skip it."""
        folder, card, _ = self.workflow.cards[step["id"]]
        place = self.out / (f"{step['id']}.r{round}" if round else step["id"])
        print(f"\n=== {place.name} ({step['uses']})")
        inputs = {name: self.value(text, round) for name, text in (step.get("inputs") or {}).items()}
        settings = {name: self.value(text, round) for name, text in (step.get("with") or {}).items()}
        for name, rule in (card.get("params") or {}).items():
            if settings.get(name) is None and "default" in rule:
                settings[name] = self.value(rule["default"], round)
        rules = card.get("inputs") or {}
        empty = [name for name, rule in rules.items() if inputs.get(name) is None and rule.get("required", True) is True]
        if empty:
            print(f"SKIPPED: {', '.join(empty)} is empty")
            self.steps[step["id"]] = {"outputs": {}}
            self.log.append((step["id"], round, f"skipped: {', '.join(empty)} is empty"))
            return
        for name, value in inputs.items():
            if value is not None and "type" in rules[name] and (text := problem(value, rules[name])):
                raise Wrong(f"{place.name}: the input {name} {text}")
        kind = card["task"]["type"]
        if kind == "code":
            raise Wrong(f"{place.name}: KHAI refuses a step of type code in a pipeline. Make it a small program (type docker)")
        if kind == "agent":
            outputs = self._agent(folder, card, inputs, settings, round, place)
        else:
            outputs = self._docker(folder, card, inputs, settings, round, place)
        self.steps[step["id"]] = {"outputs": outputs}
        self.log.append((step["id"], round, "OK"))

    def _docker(self, folder: Path, card: dict, inputs: dict, settings: dict, round: int, place: Path) -> dict:
        try_step.check_docker(card)
        options = argparse.Namespace(**{**vars(self.options), "image": None, "show": False})
        if not options.no_docker:
            name, own = card["task"]["image"], pairs(self.options.image, "--image")
            options.image = own.get(name) or (self.workflow.front.get("images") or {}).get(name)
            if not options.image:
                raise Wrong(f"{place.name}: the master skill has no image {name} under images:")
        rules, given = card.get("inputs") or {}, {}
        mark = self._fingerprint(folder, card, inputs, settings, round, options.image)
        done = place / "done.json"
        if done.is_file() and (saved := json.loads(done.read_text(encoding="utf-8")))["fingerprint"] == mark:
            print("Taken from the last try: nothing has changed")
            return saved["outputs"]
        if place.exists():
            shutil.rmtree(place)
        values = self.out / "values" / place.name
        values.mkdir(parents=True, exist_ok=True)
        for name, value in inputs.items():
            if value is not None and "format" in rules[name]:
                given[name] = value
            elif value is not None:
                (values / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
                given[name] = f"@{values / f'{name}.json'}"
        told = {}
        for name, value in settings.items():
            if value is not None:
                (values / f"with-{name}.json").write_text(json.dumps(value), encoding="utf-8")
                told[name] = f"@{values / f'with-{name}.json'}"
        try:
            code, outputs = try_step.run_step(folder, card, given, told, self.plan, round, place, options)
        except Wrong as error:
            raise Wrong(f"{place.name}: {error}") from None
        if code:
            use = (card.get("on_error") or {}).get("use")
            if use is None:
                self.log.append((place.name.split(".r")[0], round, "FAILED"))
                raise Failed(place.name)
            print(f"on_error: goes on with {short(use)}")
            return {name: use.get(name) for name in card["outputs"]}
        outputs = {name: absolute(value, place / "outputs") for name, value in outputs.items()}
        done.write_text(json.dumps({"fingerprint": mark, "outputs": outputs}, indent=1), encoding="utf-8")
        return outputs

    def _fingerprint(self, folder: Path, card: dict, inputs: dict, settings: dict, round: int, image: str | None) -> str:
        """What decides whether a step would do the same work again."""
        rules = card.get("inputs") or {}
        files = {name: file_hash(Path(value)) for name, value in inputs.items() if value is not None and "format" in rules[name]}
        named = [file_hash(Path(path)) for value in inputs.values() if isinstance(value, (dict, list)) for path in try_step.named_files(value)]
        values = {name: value for name, value in inputs.items() if "type" in rules[name]}
        skill = {str(path.relative_to(folder)): file_hash(path) for path in try_step.skill_files(folder)}
        parts = [skill, files, named, values, settings, image, round if "${loop.round}" in json.dumps(card["task"]) else 0,
                 self.plan if any(one.startswith("plan.") for one in references(card["task"])) else {}, self.options.gpus,
                 self.options.server, self.options.no_docker]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    # ---- agent steps -------------------------------------------------------------------------------------------
    def _agent(self, folder: Path, card: dict, inputs: dict, settings: dict, round: int, place: Path) -> dict:
        """The answer that stands in for the agent, checked with the rules of the card."""
        rules = {name: {key: one for key, one in rule.items()} for name, rule in card["outputs"].items()}
        task = {"instruction": str(folder / "SKILL.md"), "round": round or None, "tools": card["task"].get("tools"),
                "inputs": inputs, "settings": settings, "outputs": rules}
        place.mkdir(parents=True, exist_ok=True)
        saved, file = place / "task.json", place / "answer.json"
        old = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else None
        saved.write_text(json.dumps(task, indent=1), encoding="utf-8")
        name = place.name.split(".r")[0]
        listed = self.answers.get(name)
        if isinstance(listed, dict) and round <= 1:
            answer, base = listed, self.out
        elif isinstance(listed, list) and len(listed) >= max(round, 1):
            answer, base = listed[max(round, 1) - 1], self.out
        else:
            if file.is_file() and old is not None and old != json.loads(json.dumps(task)):
                file.replace(place / "answer.old.json")
                print("The task is another one than at the last try, so the old answer does not count (answer.old.json)")
            if not file.is_file():
                self.log.append((name, round, "waits for an answer"))
                raise Waits(f"The agent step {place.name} needs an answer. Read {folder / 'SKILL.md'} and {saved}, as the agent would. "
                            f"Write the outputs as one JSON object to {file}, and start the same command again")
            try:
                answer, base = json.loads(file.read_text(encoding="utf-8")), place
            except ValueError as error:
                raise Wrong(f"{file} is no JSON: {error}") from None
        wrong = [f"there is no output {name}" for name in answer.keys() - rules.keys()]
        found = {}
        for one, rule in rules.items():
            value = found[one] = answer.get(one)
            if value is None:
                wrong += [f"{one} is missing"] if rule.get("required", True) else []
            elif "format" in rule:
                found[one] = str((base / value).resolve())
                wrong += [] if Path(found[one]).is_file() else [f"{one}: there is no file {found[one]}"]
            elif text := problem(value, rule):
                wrong.append(f"{one} {text}")
        if wrong:
            raise Wrong(f"{place.name}: the answer does not fit the card: {'; '.join(wrong)}. A real agent gets it back with this text")
        print(f"The answer that stands in for the agent: {short(answer)}")
        return found

    # ---- the end ---------------------------------------------------------------------------------------------------
    def deliver(self) -> list[str]:
        """Copy what the user would get into results/, and say what is missing."""
        folder, missing = self.out / "results", []
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        print("\nThe user gets:")
        for name, text in (self.workflow.body.get("deliver") or {}).items():
            value = self.value(text)
            if value is None:
                missing.append(name)
            elif self._is_file(text):
                endings = Path(value).suffixes
                ending = "".join(endings[-2:]) if endings[-2:-1] == [".tar"] else "".join(endings[-1:])
                shutil.copyfile(value, folder / f"{name}{ending}")
                print(f"- {name}: {folder / (name + ending)}")
            elif isinstance(value, (dict, list)):
                (folder / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
                print(f"- {name}: {short(value)}  ({folder / (name + '.json')})")
            else:
                print(f"- {name}: {short(value)}")
        if missing:
            print(f"- NOT MADE: {', '.join(missing)}")
        return missing

    def _is_file(self, text: str) -> bool:
        """Whether a line of deliver names a file, and not a value."""
        source, *path = whole(text).split(".")
        if source == "vars":
            loop = next(item["loop"] for item in self.workflow.steps if "loop" in item)
            return self._is_file(loop["vars"][path[0]]["next"])
        return len(path) == 3 and "format" in self.workflow.cards[path[0]][1]["outputs"][path[2]]


def absolute(value, folder: Path):
    """A value with the full paths of the files that it names, so that the next step finds them."""
    if isinstance(value, dict) and value.keys() == {"path", "schema"}:
        return {**value, "path": str(folder / value["path"])}
    if isinstance(value, dict):
        return {name: absolute(one, folder) for name, one in value.items()}
    return [absolute(one, folder) for one in value] if isinstance(value, list) else value


def short(value) -> str:
    """A value on one line."""
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 160 else f"{text[:157]}…"


def main() -> int:
    """Read the options, run the workflow, and say how it went."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the folder of the master skill, with its workflow.yaml")
    parser.add_argument("--plan", action="append", default=[], metavar="NAME=VALUE", help="an answer of the user, ${plan.NAME}")
    parser.add_argument("--answers", type=Path, help="a YAML or JSON file with the answers of the agent steps")
    parser.add_argument("--image", action="append", default=[], metavar="NAME=ADDRESS", help="another address for an image")
    parser.add_argument("--out", type=Path, required=True, help="the folder of this try. The same one again: it goes on there")
    try_step.common_options(parser)
    options = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    options.out = options.out.resolve()
    run = None
    try:
        if options.out.exists() and any(options.out.iterdir()) and not (options.out / "try.json").is_file():
            raise Wrong(f"{options.out} has other files in it. Give a new folder with --out")
        workflow = Workflow(options.folder)
        plan = workflow.answers(pairs(options.plan, "--plan"))
        answers = yaml.safe_load(options.answers.read_text(encoding="utf-8")) if options.answers else {}
        options.out.mkdir(parents=True, exist_ok=True)
        (options.out / "try.json").write_text(json.dumps({"skill": str(workflow.master), "plan": plan}, indent=1), encoding="utf-8")
        print(f"The answers of the user: {json.dumps(plan)}")
        run = Run(workflow, plan, answers or {}, options)
        why = run.all()
        code = 0
    except Waits as waits:
        why, code = str(waits), WAITS
    except Failed as failed:
        why, code = f"{failed} has failed. In KHAI the plan stops here, and finished steps are kept", 1
    except Wrong as error:
        why, code = f"WRONG: {error}", 2
    if run is not None and run.log:
        width = max(len(name) for name, _, _ in run.log)
        print("\nStep" + " " * (width - 4) + "  Round  State")
        for name, round, state in run.log:
            print(f"{name:<{width}}  {round or '':<5}  {state}")
    if code == 0:
        run.deliver()
        print(f"\nOK: the workflow has ended ({why})")
    else:
        print(f"\n{why}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
