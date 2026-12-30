# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A whole gateway on a site that runs its plans as workflows (``serve``).

The HTTP API, the agents, the plans, the engine and the channel to the worker are KHAI's own, put together as
the gateway's process does it. Made up are the two language models, which follow scripts over their real wire
formats (``ModelServers``), the container engine of the worker, and the vision model in its containers
(``container_support``, ``worker_image``).
"""

import asyncio
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from container_support import Bucket, GatewayLoop, Machine
from cv_bench_support import WEIGHTS, machine
from cv_gateway_support import ModelFolder
from fastapi.testclient import TestClient
from script_support import Script, advance
from workflow_support import FAST, RTX, until

from khai.apps.bootstrap import factory
from khai.apps.bootstrap.factory import Application, ApplicationFactory
from khai.apps.config.app import AppConfig
from khai.apps.config.workspace import WorkspaceConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.configuration import GatewayConfiguration
from khai.apps.gateway.service import SessionService
from khai.core.contracts.tools import ToolResult
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.site import CvConfig
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.planning.manager import AUTOMATIC_PREFIX

CHAT_URL, VISION_URL = "https://chat.example/v1", "https://vision.example/v1"
# One tool that only this agent has
AGENTS = {
    "plan_approve": "intake",
    "plan_propose": "cv_agent",
    "diagnose": "feedback",
    "workflow_run": "supervisor",
    "submit_result": "step",
}


# ---- the language models -----------------------------------------------------------------------------------
class ModelServers:
    """The servers of the chat model and of the DEFT model, for ``httpx.MockTransport``. ``scripts``: for each
    agent, what makes the script of a run from the text that the agent is given. ``keys``: the key that each
    agent has used. ``mistakes``: what went wrong in a script."""

    def __init__(self, **scripts: Callable[[str], Script]) -> None:
        self.scripts = scripts
        self.runs: dict[str, Script] = {}
        self.keys: dict[str, str | None] = {}
        self.mistakes: list[Exception] = []
        self.answers = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(404)  # these servers have no list of their models
        body, responses = json.loads(request.content), request.url.path.endswith("/responses")
        if "tools" not in body:  # KHAI checks that the vision model answers
            return self._answer("gray", responses)
        tools = {(tool if responses else tool["function"])["name"] for tool in body["tools"]}
        if tools == {"ping"}:  # and that it can call a tool
            return self._answer(("ping", {}), responses)
        [agent] = {AGENTS[name] for name in tools & AGENTS.keys()}
        self.keys[agent] = request.headers.get("Authorization")
        last = body["input" if responses else "messages"][-1]
        try:
            if "output" in last or last.get("role") == "tool":
                given = json.loads(last["output" if responses else "content"])
                step = advance(self.runs[agent], ToolResult.from_dict(given["result"]))
            else:
                self.runs[agent] = self.scripts[agent](last["content"])
                step = advance(self.runs[agent], None)
        except Exception as error:
            self.mistakes.append(error)
            raise
        return self._answer(step, responses)

    def _answer(self, step: tuple[str, dict[str, Any]] | str, responses: bool) -> httpx.Response:
        self.answers += 1
        if isinstance(step, str):
            call = None
        else:
            call = {"name": step[0], "arguments": json.dumps(step[1])}
        id = f"call-{self.answers}"
        if responses:
            if call:
                item = {"type": "function_call", "call_id": id, **call}
            else:
                item = {"type": "message", "content": [{"type": "output_text", "text": step}]}
            usage = {"input_tokens": 1_000, "output_tokens": 10}
            return httpx.Response(200, json={"status": "completed", "output": [item], "usage": usage})
        message: dict[str, Any] = {"role": "assistant", "content": None if call else step}
        if call:
            message["tool_calls"] = [{"type": "function", "id": id, "function": call}]
        reason = "tool_calls" if call else "stop"
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})


# ---- the site and its worker -------------------------------------------------------------------------------
def write_site(work: Path, **sections: Any) -> None:
    """The site file in the gateway's working folder ``work``, as an admin writes it. ``sections``: more of
    it, such as its ``servers``."""
    stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
    gears = {"execution": {"min_free_gb": 0}}
    site = {"stores": stores, "data_gear": gears, **sections}
    (work / "site.json").write_text(json.dumps(site))


@contextmanager
def skills_in(root: Path) -> Iterator[None]:
    """The gateways that start in the block have their skills in ``root``, and not in ``khai/skills``."""

    def plans(config: CvConfig, *arguments: Any, **options: Any) -> CvPlans:
        return CvPlans(config, *arguments, **options, skills=SiteSkills.of(config, root))

    with patch.object(factory, "CvPlans", plans):
        yield


def settings(work: Path, **changes: str) -> dict[str, str]:
    """The environment of a gateway with both models that keeps everything in ``work``."""
    return {
        "KHAI_WORK_DIR": str(work),
        "KHAI_DATABASE_PATH": str(work / "sessions.db"),
        "KHAI_CV_KNOWLEDGE": "false",
        "KHAI_PLAN_POLL_SECONDS": "0.05",
        "KHAI_WORKER_LISTENER_ADDRESS": "127.0.0.1",
        "KHAI_WORKER_LISTENER_PORT": "0",
        "KHAI_LLM_MODEL": "chat",
        "KHAI_LLM_BASE_URL": CHAT_URL,
        "KHAI_LLM_API_KEY": "chat-key",
        "KHAI_DEFT_MODEL": "vision",
        "KHAI_DEFT_BASE_URL": VISION_URL,
        "KHAI_DEFT_API_KEY": "vision-key",
        **changes,
    }


class Site:
    """Where a worker ``Machine`` finds the gateway: its listener, and the folders that they share."""

    def __init__(self, work: Path, application: Application) -> None:
        self.folder, self.shared_folders = work, tuple(work / name for name in ("data", "models", "gears"))
        self._listener = application.worker_listener
        self.listener, self.port = self, self._listener.bound_port
        self.bucket, self.loop = Bucket(), GatewayLoop()

    def connected(self) -> list[str]:
        """The workers that the gateway sees now."""
        return [worker.worker_id for worker in self._listener.workers()]

    async def wait_for_worker(self, worker_id: str, timeout_seconds: float) -> None:
        """Wait until the gateway sees this worker."""
        await asyncio.to_thread(until, lambda: worker_id in self.connected(), "the worker connects")


# ---- the gateway -------------------------------------------------------------------------------------------
def open_application(environment: Mapping[str, str]) -> tuple[Application, GatewayConfiguration]:
    """The application of a gateway that starts with this environment (within ``made_up``)."""
    store = WorkspaceConfig(environment["KHAI_WORK_DIR"])
    environment = {**environment, **store.migrate(environment, environment)}
    os.environ.update(environment)
    live = GatewayConfiguration(store, environment)
    config = AppConfig.from_environment(environment)
    return asyncio.run(ApplicationFactory(config, live).open()), live


@dataclass
class Gateway:
    """A gateway that runs, and one conversation with it."""

    api: TestClient
    live: GatewayConfiguration
    worker: Machine
    plans: CvPlans
    session: str = ""

    def __post_init__(self) -> None:
        self.session = self.api.post("/v1/sessions").json()["session_id"]

    def say(self, text: str) -> str:
        """Say something in the chat; the gateway's answer. While KHAI tells the user something by itself,
        the gateway takes no message, so this waits until that is over."""

        def answer() -> httpx.Response | None:
            reply = self.api.post(f"/v1/sessions/{self.session}/chat", json={"text": text})
            busy = reply.status_code == 409 and reply.json()["error"]["code"] == "turn_in_progress"
            return None if busy else reply

        reply = until(answer, "the user can speak")
        assert reply.status_code == 200, reply.text
        return reply.json()["reply"]["content"]

    def told(self) -> list[str]:
        """What the user has heard without asking: the gateway's answers to KHAI's own messages."""
        messages = self.api.get(f"/v1/sessions/{self.session}/messages").json()["messages"]
        turns = zip(messages, messages[1:])
        return [
            answer["content"]
            for said, answer in turns
            if said["content"].startswith(AUTOMATIC_PREFIX) and answer["role"] == "assistant"
        ]

    def progress(self) -> list[dict[str, Any]]:
        """The plans of the conversation that have not ended, as the terminal shows them."""
        return self.api.get(f"/v1/sessions/{self.session}/progress").json()["plans"]


@contextmanager
def made_up(work: Path, servers: ModelServers | None = None) -> Iterator[None]:
    """KHAI finds made-up language models and model files, looks at its steps often, and may change the
    environment."""
    client, files = httpx.AsyncClient, ModelFolder(work / "models", content=json.dumps(WEIGHTS).encode())
    transport = httpx.MockTransport(servers or ModelServers())
    with (
        patch.dict(os.environ),
        patch.object(httpx, "AsyncClient", lambda **more: client(**{**more, "transport": transport})),
        patch("khai.integrations.model_sources.model_store", lambda root, sources: files),
        patch.object(factory, "CvPlans", partial(factory.CvPlans, driver=FAST)),
    ):
        yield


@contextmanager
def serve(
    work: Path,
    servers: ModelServers,
    gpus: Sequence[str] = (RTX,),
    answers: Mapping[str, Any] | None = None,
    **changes: str,
) -> Iterator[Gateway]:
    """A gateway in ``work`` with one worker, as long as the block runs. ``answers``: what the site's own images
    say about their models, by their references. ``changes`` its ``settings``. No script may go wrong."""
    with made_up(work, servers):
        application, live = open_application(settings(work, **changes))
        app = create_app(
            SessionService(application.sessions),
            application.chat,
            application.plans,
            close_resources=application.close_resources,
            worker_listener=application.worker_listener,
            gpu_smoke=application.gpu_smoke,
            storage_endpoints=application.storage_endpoints,
            cv_compute=application.cv_compute,
            configuration=live,
            health=application.health,
        )
        with TestClient(app, base_url="http://127.0.0.1") as api:
            site, worker = Site(work, application), machine("w1", *gpus, answers=answers)
            worker.join(site)
            try:
                yield Gateway(api, live, worker, application.cv_plans)
            finally:
                worker.docker.may_pull.set()
                worker.stop()
                worker.docker.kill()
                site.loop.close()
    assert servers.mistakes == []
