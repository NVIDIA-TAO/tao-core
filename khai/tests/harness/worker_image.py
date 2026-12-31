# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op`` of a CV worker image whose model is made up, for the tests of Job steps.

The program is the real one (``khai.op``): it checks ``job.json``, finds every input by its checksum, refuses
a Job that lacks a decision value, and writes the result with the list of its files. Only the work of the
operations is replaced (``Work``): small sums, which refuse a request as the real operations do.

A model is a JSON file here: what it scores, and where it fails.

    {"rows": 0, "base": 0.5, "gain": 0.01, "mines": 3,
     "groups": [{"name": "accessory=black hat", "kind": "attribute.violation", "queries": ["q1"],
                 "advice": "mine"}]}

With ``astra_discover`` the analysis gives each group the name of a failure type (``failure_type``) and says
in the ledger which attribute group its failures violate.

``rows``: how many rows it was trained on; its score is ``base + gain * rows``. ``groups``: its groups of
failures, each with the action that the gap analysis advises from the second round on (in the first one it
always advises to mine). A group with ``until`` is gone once the model was trained on so many rows; its cause
stays open in the ledger, as in the real one. ``mines``: how many rows a mining run picks. ``ledger``: what
the gap analysis writes in the place of its ledger. ``likes``: how much better it gets with other training
settings, ``{setting: {value: more}}``, such as ``{"train.optim.scheduler": {"linear": 0.1}}``.
``again``: how much better it gets when it is trained once more. ``copies``: what a small copy of it loses and
brings (``worker_copies``).

A Job is a process of its own, with its own environment, as in a container: ``starter().start`` starts one
quickly, and ``python worker_image.py run --job …`` does the same.
"""

import functools
import itertools
import json
import math
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from worker_copies import Copies, loss

from khai.core.cv.config.models import loader
from khai.core.cv.config.tuning import check_overrides
from khai.core.cv.schema import canonical_role
from khai.core.cv.vocab import (
    ArtifactSchema,
    ComponentId,
    Method,
    Module,
    Operation,
    Role,
    analyzer_component,
    operation_component,
)
from khai.core.errors import KhaiError, ValidationError
from khai.op import cli, container, plugins, progress
from khai.op.components.data import read_jsonl, write_jsonl
from khai.op.datasets import DatasetOverlap, dataset_index, dataset_rows, get_format, require_disjoint

# the gap analysis methods that ask a vision model and keep a ledger
WITH_LEDGER = (Method.ASTRA_ATTRIBUTE, Method.ASTRA_DISCOVER)
PATHS = "KHAI_TEST_PATHS"  # container path -> path on this machine, as JSON (container_support.PATHS)
# The error that this Job ends with, as JSON. ``killed``: as if out of memory. ``goes_on``: none, it works on
# until it is asked to end, and says how far it is.
FAILURE = "KHAI_TEST_FAILURE"
ANSWER = "KHAI_TEST_ANSWER"  # the file with what the image says about itself; it is only there for some
PROTOCOL = "khai-retrieval-cosine-map.v2"
OPEN_SERVER = "http://open.example/v1"  # a server that takes no key
MANIFEST, VOCABULARY = "annotations.jsonl", "attribute_vocab.json"


def here(path: str) -> Path:
    """A path of the container, on this machine."""
    for inside, real in json.loads(os.environ.get(PATHS, "[]")):
        if path == inside or path.startswith(inside + "/"):
            return Path(real + path[len(inside) :])
    return Path(path)


def settings_schema(model: str) -> Mapping[str, Any]:
    """The settings of a model: as its image describes it, or else as KHAI knows it."""
    answer = Path(os.environ.get(ANSWER, ""))
    of_image = json.loads(answer.read_text())["capabilities"]["manifests"] if answer.is_file() else {}
    return of_image[model]["config_schema"] if model in of_image else loader.model_schema(model)


# ---- data sets ---------------------------------------------------------------------------------------------
def bundle(artifacts: Any, folder: Path, role: str, data_format: str) -> dict[str, str]:
    """The files of ``folder`` as a frozen data set."""
    layout = get_format(data_format)
    names = {MANIFEST} | {name for row in read_jsonl(folder / MANIFEST) for name in layout.assets(row)}
    files = {name: artifacts.put_file(folder / name, ArtifactSchema.DATASET_FILE) for name in sorted(names)}
    value = {"schema_version": 1, "role": canonical_role(role), "format": data_format}
    return artifacts.put_json({**value, "manifest": MANIFEST, "files": files}, ArtifactSchema.DATASET)


def snapshot(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """Freeze a folder."""
    dataset = bundle(artifacts, here(options["location"]), options["role"], options["format"])
    _, rows, images = dataset_index(artifacts, dataset)
    profile = {"role": options["role"], "sample_count": len(rows), "image_count": len(images)}
    return {"dataset": dataset, "profile": profile}


def check_disjoint(options: Mapping[str, Any], artifacts: Any) -> dict[str, Any]:
    """Compare every two data sets by their lists alone, as the real check does."""
    found = {role: dataset_index(artifacts, one, role) for role, one in options["datasets"].items()}
    names = list(found)
    for number, left in enumerate(names):
        for right in names[number + 1 :]:
            try:
                require_disjoint(found[left], found[right], roles=(left, right))
            except DatasetOverlap as error:
                raise ValidationError("role_overlap", str(error)) from error
    return {role: {"role": role, "sample_count": len(rows)} for role, (_, rows, _) in found.items()}


# ---- the model ---------------------------------------------------------------------------------------------
# The components that are not of one model, by their operation
OF_NO_MODEL = {
    Operation.GENERATE: ComponentId.GENERATOR,
    Operation.QUANTIZE: ComponentId.QUANTIZER,
    Operation.COMPILE: ComponentId.COMPILER,
    Operation.MEASURE: ComponentId.DEPLOYMENT_CHECKER,
}


def failure_type(group: Mapping[str, Any]) -> str:
    """The name that a vision model gives to this group of failures: not that of the attribute group."""
    return f"Wrong {group['name'].split('=')[1]}"


def groups_left(weights: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The groups of failures that a model still has."""
    return [group for group in weights["groups"] if weights["rows"] < group.get("until", math.inf)]


class Work(Copies):
    """One Job of a component: ``invoke_with_context`` does what its operation says."""

    def __init__(self, job: Mapping[str, Any]) -> None:
        self.job, self.operation = job, Operation(job["operation"])
        profiles = job["options"].get("task_profiles") or [""]
        if self.operation in OF_NO_MODEL:
            name = OF_NO_MODEL[self.operation].value
        elif self.operation is Operation.ANALYZE:
            name = analyzer_component(job["model"], profiles[0].split(".")[1])
        else:
            name = operation_component(self.operation, job["model"])
        self.descriptor = SimpleNamespace(id=name)

    def invoke_with_context(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The result of the request."""
        self.context, self.artifacts, self.resolved = context, context.artifacts, context.resolved
        if "config" in self.job and self.job["config"]:
            seen = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            assert self.job["config"]["train"]["gpu_ids"] == [int(index) for index in seen], "other GPUs"
        return getattr(self, self.operation.value)(request)

    def weights(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The model that the request names."""
        return self.artifacts.read_json(request["checkpoint"])

    def evaluate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The model's score on the data set, whose role must be the one that the request says."""
        self.resolved.tolerance()
        self.resolved.retrieval_block_scores()
        role, weights = request["dataset_role"], self.weights(request)
        if role == Role.BENCHMARK and not self.job.get("sealed_grant"):
            raise ValueError("Only the final score may read the test set")
        data, rows, _ = dataset_rows(self.artifacts, request["dataset"], role)
        score = weights["base"] + weights["gain"] * weights["rows"] + weights.get("tuned", 0) - loss(weights)
        score = round(min(1.0, score), 6)
        failed = {query for group in groups_left(weights) for query in group["queries"]}
        queries = [
            {
                "sample_id": key,
                "identity": row["identity"],
                "evaluable": True,
                "average_precision": score,
                "recall_at_1": key not in failed,
                "nearest_identity": "someone else" if key in failed else row["identity"],
            }
            for key, row in rows.items()
        ]
        predictions = self.artifacts.put_json(queries, ArtifactSchema.PREDICTIONS)
        embeddings = self.artifacts.put_json({"vectors of": weights}, ArtifactSchema.EMBEDDINGS)
        result = {
            "schema_version": 1,
            "metrics": {"retrieval_map": score, "recall_at_1": score, "recall_at_5": score},
            "protocol": PROTOCOL,
            "predictions": predictions,
            "assets": [],
            "embeddings": embeddings,
            "provenance": {
                "dataset": request["dataset"],
                "dataset_role": role,
                "sample_count": len(rows),
                "binding_digest": self.job["options"]["binding_digest"],
                "checkpoint": request["checkpoint"],
            },
        }
        if role == Role.PROXY:
            context = {
                "dataset_role": role,
                "checkpoint": request["checkpoint"],
                "dataset": data["files"][data["manifest"]],
                "predictions": predictions,
                "protocol": PROTOCOL,
                "snapshot": request["dataset"],
                "embeddings": embeddings,
            }
            options = {"options": gap} if (gap := self.job["config"].get("gap_options")) else {}
            profile = self.job["options"]["task_profiles"][0]
            result["analysis_request"] = {
                "schema_version": 1,
                "task_profile": profile,
                **options,
                "context": context,
            }
        return result

    def analyze(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The groups of failures that the model has, and what the ledger remembers of the rounds before."""
        method, options = self.resolved.method(Module.GAP_ANALYSIS), request.get("options") or {}
        weights = self.artifacts.read_json(request["context"]["checkpoint"])
        rows = read_jsonl(self.artifacts.path(request["context"]["dataset"]))
        types = method.name == Method.ASTRA_DISCOVER

        def name_of(group: Mapping[str, Any]) -> str:
            return failure_type(group) if types else group["name"]

        failures = [
            {
                "id": f"F-{rank}",
                "kind": group["kind"],
                "slice": name_of(group),
                "support": len(rows),
                "affected_count": len(group["queries"]),
                "affected_fraction": len(group["queries"]) / len(rows),
                "priority_score": 1 / rank,
                "sample_ids": group["queries"],
                "rank": rank,
            }
            for rank, group in enumerate(groups_left(weights), 1)
        ]
        provenance = {"report": self.artifacts.put_json({"failures": failures, "method": method.name})}
        if method.name in WITH_LEDGER:
            if not (here(options["vocab_dir"]) / VOCABULARY).is_file():
                raise ValueError(f"No vocabulary in {options['vocab_dir']}")
            if types or method.params["verify"]:
                self.call(method.params)
            before = options.get("previous_ledger")
            earlier = self.artifacts.read_json(before)["rounds"] if before else []
            rates = {failure["slice"]: failure["affected_fraction"] for failure in failures}
            seen = {"round": options.get("round", 1), "pool_used": options.get("pool_used"), "rates": rates}
            rounds = [*earlier, seen]
            causes = {
                f"RC-{number:02}": {
                    "name": name_of(group),
                    "status": "open",
                    "attempts": [
                        {"round": one["round"], "model_error_rate": one["rates"][name_of(group)]}
                        | ({"task_groups": [group["name"]]} if types else {})
                        for one in rounds
                        if name_of(group) in one["rates"]
                    ],
                    "suggestion": {
                        "action": group["advice"] if earlier else Operation.MINE,
                        "reason": "-",
                        "source": "llm",
                    },
                }
                for number, group in enumerate(weights["groups"], 1)
                if any(name_of(group) in one["rates"] for one in rounds)
            }
            ledger = {
                "schema_version": "khai.root-cause-ledger.v1",
                "latest_round": seen["round"],
                "summary": {"found": len(causes)},
                "causes": causes,
                "rounds": rounds,
            }
            provenance["ledger"] = self.artifacts.put_json(weights.get("ledger", ledger))
        if "vlm_usage" in weights:  # an image that says what its VLM used (``khai.model-usage``)
            provenance["model_usage"] = weights["vlm_usage"]
        return {
            "schema_version": 1,
            "task_profile": request["task_profile"],
            "sample_count": len(rows),
            "context": request["context"],
            "failures": failures,
            "hypotheses": [],
            "ranking_policy": {},
            "limitations": [],
            "provenance": provenance,
        }

    def mine(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The next unused rows of the pool that look like no held-out image: here, that show nobody who is in
        a held-out data set."""
        method = self.resolved.method(Module.MINING)
        self.resolved.method(Module.GAP_ANALYSIS)
        self.resolved.embedding_space()
        self.resolved.tolerance()
        for name in ("report", "embeddings"):
            self.artifacts.path(request[name])
        proxy = dataset_rows(self.artifacts, request["proxy"], Role.PROXY)
        pool = dataset_rows(self.artifacts, request["pool"], Role.MINING_POOL)
        people = set()
        for one in request["heldout"]:
            held = dataset_rows(self.artifacts, one)
            require_disjoint(pool, held)
            require_disjoint(proxy, held)
            people |= {row["identity"] for row in held[1].values()}
        used = {key for ids in request["exclude"] for key in ids}
        if used - set(pool[1]):
            raise ValueError("Excluded samples reference another mining pool")
        seeds = [
            query
            for decision in request["routing"]["decisions"]
            if (decision["component"] or {}).get("component_id") == self.descriptor.id
            for query in decision["query_sample_ids"]
        ]
        if not seeds or set(seeds) - set(proxy[1]):
            raise ValueError("No failed query to search with")
        most = request["configuration"].get("max_samples") or self.weights(request)["mines"]
        unused = [key for key, row in pool[1].items() if key not in used and row["identity"] not in people]
        ids = unused[:most]
        rows = self.context.workspace / "rows.jsonl"
        write_jsonl(rows, [pool[1][key] for key in ids])
        return {
            "schema_version": 1,
            "count": len(ids),
            "sample_ids": ids,
            "pool": request["pool"],
            "training_manifest": self.artifacts.put_file(rows, ArtifactSchema.TRAINING_SAMPLES),
            "provenance": {"method": method.name, "policy": dict(method.params), "query_sample_ids": seeds},
        }

    def generate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """New images for each cause that the round generates for."""
        params, choice = self.resolved.method(Module.SYNTHETIC).params, request["routing"]["choice"]
        for name in ("generator", "verifier", "vlm"):
            self.call(params[name])
        if not (here(params["vocab_dir"]) / VOCABULARY).is_file() or not here(params["detector"]).is_file():
            raise ValueError("The vocabulary or the person detector is not here")
        folder, rows = self.context.workspace / "made", []
        (folder / "images").mkdir(parents=True)
        for cause in choice["causes"]:
            for number in range(params["count"]):
                key = f"{request['namespace']}-{cause['cause']}-{number}"
                (folder / "images" / f"{key}.jpg").write_text(f"an image made for {key}")
                rows.append({"sample_id": key, "file_name": f"{key}.jpg", "identity": key})
        write_jsonl(folder / MANIFEST, rows)
        return {
            "schema_version": 1,
            "count": len(rows),
            "sample_ids": [row["sample_id"] for row in rows],
            "dataset": bundle(self.artifacts, folder, Role.TRAINING, "retrieval.identities"),
            "provenance": {"causes": [cause["cause"] for cause in choice["causes"]]},
        }

    def train(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """A model that knows the rows it was trained on: those of a training set, or a selection of the pool
        with all made rows. Like the real program it takes only those settings that a search may change."""
        changes = request.get("hyperparameters") or {}
        check_overrides(changes, settings_schema(self.job["model"]))
        validation = dataset_rows(self.artifacts, request["validation"], Role.PROXY)
        sets = [one for one in request.get("generated") or () if one.get("count")]
        if "training" in request:
            held = dataset_rows(self.artifacts, request["training"], Role.TRAINING)
            ids = sorted(held[1])
        else:
            selected, held = (
                request["selection"],
                dataset_rows(self.artifacts, request["pool"], Role.MINING_POOL),
            )
            if selected["pool"] != request["pool"] or (selected["count"] < 1 and not sets):
                raise ValueError(
                    "Training requires a nonempty selection from the declared pool, or synthetic rows"
                )
            ids = selected["sample_ids"]
            rows = read_jsonl(self.artifacts.path(selected["training_manifest"]))
            if len(ids) != selected["count"] or rows != [held[1].get(key) for key in ids]:
                raise ValueError("Training selection must contain exact unchanged pool annotations")
        require_disjoint(held, validation)
        made: list[str] = []
        for one in sets:
            made += dataset_rows(self.artifacts, one["dataset"], Role.TRAINING)[1]
        if len({*ids, *made}) != len(ids) + len(made):
            raise ValueError("Synthetic samples repeat training or validation samples")
        before = self.weights(request)
        weights = {**before, "rows": len(ids) + len(made)}
        if before["rows"]:  # one that was trained already
            weights["base"] += before.get("again", 0)
        weights["tuned"] = sum(
            more.get(str(changes.get(name, setting(self.job["config"], name))), 0)
            for name, more in weights.get("likes", {}).items()
        )
        log = {"epochs": request.get("epochs"), "hyperparameters": request.get("hyperparameters")}
        return {
            "schema_version": 1,
            "checkpoint": self.artifacts.put_json(weights, ArtifactSchema.CHECKPOINT),
            "trained_sample_ids": [*ids, *made],
            "provenance": {"binding_digest": self.job["options"]["binding_digest"], **log},
            "artifacts": {"training_log.jsonl": self.artifacts.put_json(log)},
        }

    @staticmethod
    def call(endpoint: Mapping[str, Any]) -> None:
        """Call a server. Every one but the ``OPEN_SERVER`` wants its key, which must be in the environment
        under the name that the params say."""
        name = endpoint["api_key_env"]
        if endpoint["base_url"] != OPEN_SERVER and not os.environ.get(name):
            raise KhaiError("op_failed", f"The key {name} of {endpoint['base_url']} is not here")


def setting(config: Mapping[str, Any], name: str) -> Any:
    """The setting ``name`` (``train.optim.scheduler``) of a model's configuration; None when it has none."""
    for part in name.split("."):
        config = config.get(part) if isinstance(config, Mapping) else None
    return config


# ---- the program -------------------------------------------------------------------------------------------
SERVICES = {Operation.SNAPSHOT: snapshot, Operation.CHECK_DISJOINT: check_disjoint}
WORK = (
    Operation.EVALUATE,
    Operation.ANALYZE,
    Operation.MINE,
    Operation.TRAIN,
    Operation.EXPORT,
    *OF_NO_MODEL,
)


def failing(work: Any) -> Any:
    """``work``, unless this Job is to fail."""
    wanted = json.loads(os.environ.get(FAILURE, "null"))

    def run(*args: Any) -> Any:
        if wanted is None:
            return work(*args)
        if wanted.get("killed"):
            os.kill(os.getpid(), signal.SIGKILL)
        for step in itertools.count() if wanted.get("goes_on") else ():
            progress.current().tick(progress.Update("work", step=step, of=10**6, metrics={"loss": 0.5}))
            time.sleep(0.01)
        raise KhaiError(wanted["code"], wanted["message"], wanted.get("details") or {})

    return run


def components(job: Mapping[str, Any]) -> list[Work]:
    """The component of a Job, as an image offers it."""
    if Operation(job["operation"]) not in WORK:
        return []
    found = Work(job)
    found.invoke_with_context = failing(found.invoke_with_context)  # type: ignore[method-assign]
    return [found]


def register(tables: plugins.Registries) -> None:
    """What this image can do."""
    tables.services.update({operation: failing(service) for operation, service in SERVICES.items()})
    tables.components.append(components)


PLUGIN = plugins.StackPlugin("made-up", frozenset((*SERVICES, *WORK)), None, register)


def write_data(
    folder: Path, role: str, count: int, first: str, people: Mapping[str, str] | None = None
) -> Path:
    """A data folder with ``count`` rows, named by ``first`` and a number, each an image of its own person
    unless ``people`` says who is on it."""
    (folder / role / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for number in range(1, count + 1):
        key = f"{first}{number}"
        (folder / role / "images" / f"{key}.jpg").write_text(f"the image {key}")
        rows.append({"sample_id": key, "file_name": f"{key}.jpg", "identity": (people or {}).get(key, key)})
    write_jsonl(folder / role / MANIFEST, rows)
    return folder / role


# ---- a quick start -----------------------------------------------------------------------------------------
class Starter:
    """Starts ``khai-op`` in a few milliseconds: one process loads KHAI once, and each Job is a copy of it
    (``os.fork``)."""

    def __init__(self) -> None:
        self.control, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with theirs:
            environment = {"PYTHONPATH": os.pathsep.join(sys.path), "OPENBLAS_NUM_THREADS": "1"}
            self.process = subprocess.Popen(
                [sys.executable, "-B", __file__, str(theirs.fileno())],
                env={**os.environ, **environment},
                pass_fds=[theirs.fileno()],
            )  # it ends when this process does, because then the other end of ``control`` closes

    def start(self, argv: list[str], environment: Mapping[str, str]) -> "Copy":
        """Run ``khai-op`` with these arguments and this environment."""
        ours, status = socket.socketpair()
        read, write = os.pipe()
        message = json.dumps([argv, dict(environment)]).encode()
        with status, os.fdopen(write, "wb"):
            socket.send_fds(self.control, [message], [write, status.fileno()])
        return Copy(ours, read)


class Copy:
    """One Job's process: the part of ``subprocess.Popen`` that the bench uses."""

    def __init__(self, status: socket.socket, output: int) -> None:
        self.status, self.stdout = status, os.fdopen(output, "rb")
        self.pid, self.returncode, self.lock = self._number(), None, threading.Lock()

    def _number(self) -> int:
        return int.from_bytes(self.status.recv(8, socket.MSG_WAITALL), "big", signed=True)

    def poll(self) -> int | None:
        """The exit code, or None while the process runs."""
        with self.lock:
            if self.returncode is None and select.select([self.status], [], [], 0)[0]:
                self.returncode = self._number()
            return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """The exit code, once the process has ended."""
        if self.poll() is None and not select.select([self.status], [], [], timeout)[0]:
            raise subprocess.TimeoutExpired("khai-op", timeout or 0)
        return self.poll() or 0


@functools.cache
def starter() -> Starter:
    """The starter of this process."""
    return Starter()


def serve(control: socket.socket) -> None:
    """Make a copy of this process for each Job that is asked for, until nobody can ask any more."""
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    container.settings()
    plugins.registries()
    while True:
        message, files, _, _ = socket.recv_fds(control, 1 << 20, 2)
        if not message:
            return
        if os.fork() == 0:
            os._exit(_watched(message, *files))
        for file in files:
            os.close(file)


def _watched(message: bytes, output: int, status: int) -> int:
    """In a copy: run the Job in one more copy, and tell its number and its exit code."""
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    job = os.fork()
    if job == 0:
        os.setsid()
        os.dup2(output, 1)
        os.dup2(output, 2)
        argv, environment = json.loads(message)
        os.environ.clear()
        os.environ.update(environment)
        code = 1
        try:
            code = cli.main(argv)
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            os._exit(code)
    os.close(output)
    with socket.socket(fileno=status) as connection:
        connection.send(job.to_bytes(8, "big"))
        ended = os.waitstatus_to_exitcode(os.waitpid(job, 0)[1])
        connection.send(ended.to_bytes(8, "big", signed=True))
    return 0


if __name__ == "__main__":
    with plugins.installed(PLUGIN):
        if not sys.argv[1].isdigit():
            sys.exit(cli.main())
        with socket.socket(fileno=int(sys.argv[1])) as asked:
            serve(asked)
