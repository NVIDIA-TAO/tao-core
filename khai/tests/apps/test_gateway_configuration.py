# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway migration, validated REST updates and approved inference generations."""

import asyncio
import json
import os
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from workflow_app_support import write_site

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.bootstrap.profiles import credential_name
from khai.apps.cli.configuration import configure, configure_effort, show_registry_status
from khai.apps.cli.main import _with_gateway_address_from_env_file
from khai.apps.config.app import AppConfig
from khai.apps.config.llm import SDG_KEYS
from khai.apps.config.workspace import WorkspaceConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.configuration import GatewayConfiguration
from khai.apps.gateway.service import SessionService
from khai.core.errors import ValidationError
from khai.integrations.llm.config_probe import check_setting
from khai.integrations.llm.discovery import DiscoveredModelLimits


def test_migration_keeps_empty_yaml_values_and_redacts_custom_credentials(tmp_path):
    store = WorkspaceConfig(tmp_path)
    initial = {"KHAI_LLM_API_KEY_ENV": "CUSTOM_KEY", "CUSTOM_KEY": "initial-secret",
               "KHAI_VLM_MODEL": "vision", "KHAI_VLM_BASE_URL": "http://deft/v1",
               "KHAI_VLM_API_KEY": "legacy-secret", "KHAI_DEFT_ALLOW_HTTP": "true"}
    settings = store.migrate(initial, initial)
    assert settings["KHAI_LLM_API_KEY"] == "initial-secret"
    assert settings["KHAI_DEFT_MODEL"] == "vision"
    assert "KHAI_DEFT_ALLOW_HTTP" not in settings
    store.update("userconfig", {"KHAI_DEFT_API_KEY": ""})
    settings = store.migrate({**initial, "KHAI_GATEWAY_PORT": "9999"}, initial)
    assert settings["KHAI_DEFT_API_KEY"] == ""
    assert settings["KHAI_GATEWAY_PORT"] == "8650"
    public = store.public(settings, "host")
    assert not public["userconfig"]["KHAI_DEFT_API_KEY"]
    assert "initial-secret" not in str(public)
    assert store.path.stat().st_mode & 0o777 == 0o600
    store.path.chmod(0o644)
    later = store.migrate({**initial, "CUSTOM_SITE_SETTING": "value"}, {"CUSTOM_SITE_SETTING"})
    assert later["CUSTOM_SITE_SETTING"] == "value"
    assert "HF_TOKEN" not in store.read()["userconfig"]
    later = store.migrate({"HF_TOKEN": "new-field"}, {"HF_TOKEN"})
    assert later["HF_TOKEN"] == "new-field"
    assert store.path.stat().st_mode & 0o777 == 0o600


def test_environment_only_settings_are_never_saved(tmp_path):
    """KHAI_LLM_ALLOW_HTTP, KHAI_LLM_TRACE_HEADERS and the KHAI_NEMO_RELAY settings are read from the
    environment at each start; config.yaml never keeps them, so removing them from .env turns them off at
    the next start. Nor does it keep the trace backend's credential, AURA_OTLP_AUTHORIZATION."""
    store = WorkspaceConfig(tmp_path)
    startup = {
        "KHAI_LLM_ALLOW_HTTP": "false", "KHAI_LLM_TRACE_HEADERS": "true", "KHAI_NEMO_RELAY": "true",
        "KHAI_NEMO_RELAY_OTLP_ENDPOINT": "https://traces.example/v1",
        "KHAI_NEMO_RELAY_BIN": "/opt/relay/nemo-relay", "KHAI_NEMO_RELAY_MODE": "sdk",  # retired: ignored
        "KHAI_NEMO_RELAY_SERVICE_NAME": "khai", "AURA_OTLP_AUTHORIZATION": "Basic c2VjcmV0",
    }
    settings = store.migrate(startup, startup)
    assert not settings.keys() & startup.keys()
    text = store.path.read_text()
    for name in startup:
        assert name not in text
    assert "c2VjcmV0" not in text


def test_launcher_settings_stay_out_of_the_gateway_configuration(tmp_path):
    store = WorkspaceConfig(tmp_path)
    launcher = {"KHAI_SANDBOX_NAME": "khai-sandbox", "KHAI_CONTAINER_NAME": "khai-gateway",
                "KHAI_SANDBOX_MOUNTS": "", "KHAI_PLAN_POLL_SECONDS": "5"}
    store.migrate(launcher, launcher)
    assert store.read()["systemconfig"]["KHAI_PLAN_POLL_SECONDS"] == "5"
    assert not store.read()["systemconfig"].keys() & launcher.keys() - {"KHAI_PLAN_POLL_SECONDS"}
    # A workspace an earlier import wrote them into loses them on the next start.
    store.update("systemconfig", {"KHAI_SANDBOX_NAME": "khai-sandbox", "KHAI_CONTAINER_NAME": "khai-gateway"})
    store.migrate({}, ())
    assert "KHAI_SANDBOX_NAME" not in store.read()["systemconfig"]
    assert "KHAI_CONTAINER_NAME" not in store.read()["systemconfig"]


def test_system_values_are_saved_in_the_form_the_launchers_read(tmp_path):
    store = WorkspaceConfig(tmp_path)
    env = {"KHAI_WORK_DIR": str(tmp_path), **store.migrate({}, ())}
    live = GatewayConfiguration(store, env)
    for value in ("+9111", "9_111", "9111.0", "", "٩١١١", True):
        with pytest.raises(ValidationError):
            asyncio.run(live.update("system", {"KHAI_GATEWAY_PORT": value}))
    saved = asyncio.run(live.update("system", {"KHAI_GATEWAY_PORT": " 09111 ", "KHAI_TELEMETRY_ENABLED": "FALSE"}))
    assert saved["systemconfig"]["KHAI_GATEWAY_PORT"] == "9111"
    assert saved["systemconfig"]["KHAI_TELEMETRY_ENABLED"] == "false"
    assert store.read()["systemconfig"]["KHAI_GATEWAY_PORT"] == "9111"
    # The running value, spelled differently, is no pending restart.
    reverted = asyncio.run(live.update("system", {"KHAI_GATEWAY_PORT": "8650 ", "KHAI_TELEMETRY_ENABLED": " true"}))
    assert not reverted["restart_required"]


def test_runtime_updates_and_plan_binding(tmp_path, monkeypatch):
    write_site(tmp_path)
    store = WorkspaceConfig(tmp_path)
    base = {"KHAI_WORK_DIR": str(tmp_path), "KHAI_CV_KNOWLEDGE": "false",
            "KHAI_WORKER_LISTENER_ADDRESS": "127.0.0.1", "KHAI_WORKER_LISTENER_PORT": "0", "KHAI_PLAN_POLL_SECONDS": "0",
            "KHAI_DATABASE_PATH": str(tmp_path / "sessions.db"), "KHAI_TELEMETRY_ENABLED": "false"}
    env = {**base, **store.migrate(base, base)}
    live = GatewayConfiguration(store, env)
    requests = []

    def serve(request):
        requests.append(request)
        if request.headers.get("Authorization") == "Bearer invalid":
            return httpx.Response(401)
        body = json.loads(request.content) if request.content else {}
        if request.url.host in ("huggingface.co", "api.ngc.nvidia.com"):
            return httpx.Response(200, json={"name": "test-user"})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"model": body["model"], "choices": [
                {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]})
        if body.get("tools") and body["model"] == "no-tools":
            return httpx.Response(200, json={"status": "completed", "output_text": "I cannot call tools", "output": []})
        if body.get("tools"):
            assert "tool_choice" not in body and body["tools"][0]["strict"] is False
            output = [{"type": "function_call", "name": "ping", "call_id": "1", "arguments": "{}"}]
        else:
            assert body["input"][0]["content"][1]["type"] == "input_image"
            output = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "gray"}]}]
        return httpx.Response(200, json={"model": body["model"], "status": "completed", "output": output})

    async def probe(*args):
        await check_setting(*args, transport=httpx.MockTransport(serve))

    monkeypatch.setattr("khai.apps.gateway.configuration.check_setting", probe)
    async def limits(*args, **kwargs):
        return DiscoveredModelLimits()
    monkeypatch.setattr("khai.integrations.llm.discovery.discover_model_limits", limits)
    with patch.dict(os.environ):
        opened = asyncio.run(ApplicationFactory(AppConfig.from_environment(env), live).open())
        # the gateway's system health check writes its probe file in the work folder
        assert (opened.health.directory, opened.health.path.name) == (tmp_path, ".io-probe-gateway")
        gateway = create_app(SessionService(opened.sessions), configuration=live, close_resources=opened.close_resources)
        with TestClient(gateway, base_url="http://127.0.0.1") as api:
            def put(group, **values):
                return api.put("/v1/config/" + group, json=values)
            assert put("khai", model="chat", base_url="http://h/v1", api_key="").status_code == 200
            assert live.chat is not None and "Authorization" not in requests[-1].headers
            # /effort: high (the default) keeps the server's thinking default; low turns it off for
            # Intake only, at once and without an endpoint check, and a later /model keeps it.
            assert live.profiles.current[2].intake._definition.model.thinking is None
            assert put("effort", effort="medium").status_code == 422
            count = len(requests)
            assert put("effort", effort="low").status_code == 200 and len(requests) == count
            assert live.profiles.current[0].effort == "low"
            assert live.profiles.current[2].intake._definition.model.thinking is False
            assert store.read()["userconfig"]["KHAI_LLM_EFFORT"] == "low"
            assert api.get("/v1/config").json()["userconfig"]["KHAI_LLM_EFFORT"] == "low"
            assert put("khai", model="chat", base_url="http://h/v1", api_key="").status_code == 200
            assert live.profiles.current[2].intake._definition.model.thinking is False
            assert put("effort", effort="high").status_code == 200
            assert live.profiles.current[2].intake._definition.model.thinking is None
            assert put("deft", model="old", base_url="http://old/v1", api_key="first").status_code == 200
            assert requests[-1].headers["Authorization"] == "Bearer first"
            snapshot = live.profiles.current[1].vlm_endpoint
            plan_file = live.profiles.workspace / "plan-test" / "plan.json"
            plan_file.parent.mkdir(parents=True)
            plan_file.write_text(json.dumps({"resolved": {"vlm_endpoint": snapshot}}))
            rejected = put("deft", model="no-tools", base_url="http://new/v1", api_key="")
            assert rejected.status_code == 422 and "DEFT function call" in rejected.text
            assert put("deft", model="new", base_url="http://new/v1", api_key="invalid").status_code == 422
            assert live.profiles.current[0].deft.model == "old"
            assert store.read()["userconfig"]["KHAI_DEFT_MODEL"] == "old"
            assert put("deft", model="new", base_url="http://new/v1", api_key="second").status_code == 200
            old, _, old_agents = live.profiles.for_plan("plan-test")
            assert old.deft.model == old_agents.supervisor._agent.definition.model.model.name == "old"
            assert os.environ[old.deft.api_key_env_var] == "first"
            assert live.profiles.current[2].supervisor._agent.definition.model.model.name == "new"
            # /model sdg: saved and applied without calling the services; each key scoped to its URL
            sdg = {"base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo", "api_key": "",
                   "verifier_base_url": "https://pas.example/v1", "verifier_model": "",
                   "verifier_api_key": "verifier-key"}
            assert live.profiles.current[0].sdg is None and live.profiles.current[1].sdg_endpoint is None
            assert put("sdg", **{**sdg, "verifier_base_url": ""}).status_code == 422
            assert put("sdg", **{**sdg, "base_url": "ftp://images"}).status_code == 422
            assert put("sdg", **{k: v for k, v in sdg.items() if k != "api_key"}).status_code == 422
            count = len(requests)
            assert put("sdg", **sdg).status_code == 200 and len(requests) == count
            profile = live.profiles.current[0].sdg
            verifier_ref = credential_name("SDG", "https://pas.example/v1")
            assert live.profiles.current[1].sdg_endpoint == profile.method_params() == {
                "generator": {"base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo"},
                "verifier": {"base_url": "https://pas.example/v1", "api_key_env": verifier_ref},
            }
            assert os.environ[verifier_ref] == "verifier-key"
            assert live.profiles.current[1].credentials[verifier_ref] == "https://pas.example/v1"
            assert store.read()["userconfig"]["KHAI_SDG_BASE_URL"] == "http://127.0.0.1:8091/v1"
            assert "verifier-key" not in api.get("/v1/config").text
            # a verifier with a model: a chat VLM the generate Job asks for the attributes
            assert put("sdg", **{**sdg, "verifier_model": "pas-vlm"}).status_code == 200
            assert live.profiles.current[1].sdg_endpoint["verifier"]["model"] == "pas-vlm"
            assert store.read()["userconfig"]["KHAI_SDG_VERIFIER_MODEL"] == "pas-vlm"
            assert put("sdg", **{k: "" for k in sdg}).status_code == 200
            assert live.profiles.current[0].sdg is None and live.profiles.current[1].sdg_endpoint is None
            assert verifier_ref not in os.environ and "verifier-key" not in live.profiles.file.read_text()
            assert put("hugging_face", api_key="hf-test").status_code == 200
            assert os.environ["HF_TOKEN"] == "hf-test"
            count = len(requests)
            assert put("hugging_face", api_key="").status_code == 200
            assert os.environ["HF_TOKEN"] == "" and len(requests) == count
            assert put("ngc_api", api_key="nvapi-example").status_code == 200
            assert "nvapi-example" not in api.get("/v1/config").text
            assert put("system", KHAI_DEPLOY_MODE="docker").status_code == 422
            assert put("system", KHAI_GATEWAY_PORT="invalid").status_code == 422
            assert put("system", KHAI_LLM_TIMEOUT_SECONDS="nan").status_code == 422
            response = put("system", KHAI_GATEWAY_PORT=9111)
            assert response.status_code == 200 and response.json()["restart_required"]
            stale_launcher = {**base, "KHAI_GATEWAY_PORT": "9000"}
            assert _with_gateway_address_from_env_file(stale_launcher)["KHAI_GATEWAY_PORT"] == "8650"
            assert store.migrate(base, base)["KHAI_GATEWAY_PORT"] == "9111"

        # A new process has no cached generation. It reconstructs the approved model and key.
        startup = {**base, **store.migrate(base, base)}
        restarted = GatewayConfiguration(store, startup)
        recovered = asyncio.run(ApplicationFactory(AppConfig.from_environment(startup), restarted).open())
        try:
            pinned, _, agents = restarted.profiles.for_plan("plan-test")
            assert pinned.deft.base_url == "http://old/v1"
            assert agents.supervisor._agent.definition.model.model.name == "old"
            assert os.environ[pinned.deft.api_key_env_var] == "first"
            assert not restarted.public()["restart_required"]
        finally:
            asyncio.run(recovered.close_resources())


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files regardless of their mode")
def test_cli_falls_back_to_the_launcher_address_when_the_workspace_is_unreadable(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"KHAI_WORK_DIR={tmp_path / 'work'}\nKHAI_GATEWAY_PORT=8650\n")
    published = tmp_path / "work" / ".gateway-address.env"
    published.parent.mkdir()
    published.write_text("KHAI_GATEWAY_PORT=9111\n")
    environment = {"HOME": str(tmp_path), "KHAI_ENV_FILE": str(env_file)}
    assert _with_gateway_address_from_env_file(environment)["KHAI_GATEWAY_PORT"] == "9111"
    published.chmod(0)
    try:
        assert _with_gateway_address_from_env_file(environment)["KHAI_GATEWAY_PORT"] == "8650"
        published.chmod(0o600)
        published.parent.chmod(0)  # not even its existence can be checked
        assert _with_gateway_address_from_env_file(environment)["KHAI_GATEWAY_PORT"] == "8650"
    finally:
        published.parent.chmod(0o700)
        published.chmod(0o600)


def test_cli_uses_config_api_and_keeps_keys_out_of_output(monkeypatch):
    client, renderer = Mock(), Mock()
    state = {
        "userconfig": {"KHAI_DEFT_BASE_URL": "http://deft/v1", "KHAI_DEFT_MODEL": "previous"},
        "systemconfig": {"KHAI_WORKER_LISTENER_PORT": "2333"}, "restart_required": False,
    }
    client.configuration.return_value = state
    client.update_configuration.return_value = {"restart_required": False}
    answers = iter(("deft vlm", "", "next"))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr("khai.apps.cli.configuration.getpass", lambda prompt: "fixture-secret")
    configure("/model", client, renderer)
    client.update_configuration.assert_called_with(
        "deft", {"base_url": "http://deft/v1", "model": "next", "api_key": "fixture-secret"}
    )
    client.configuration.return_value = {"userconfig": {**dict.fromkeys(SDG_KEYS.values(), ""),
                                                        "KHAI_SDG_MODEL": "Tongyi-MAI/Z-Image-Turbo"}}
    answers = iter(("3", "http://127.0.0.1:8091/v1", "", "https://pas.example/v1", "pas-vlm"))
    configure("/model", client, renderer)
    client.update_configuration.assert_called_with("sdg", {
        "base_url": "http://127.0.0.1:8091/v1", "model": "Tongyi-MAI/Z-Image-Turbo", "api_key": "fixture-secret",
        "verifier_base_url": "https://pas.example/v1", "verifier_model": "pas-vlm",
        "verifier_api_key": "fixture-secret"})
    # the verifier's model is kept on Enter and cleared with "-" (a PAS verify service again)
    saved = {**dict.fromkeys(SDG_KEYS.values(), "x"), "KHAI_SDG_VERIFIER_MODEL": "pas-vlm"}
    for answer, model in (("", "pas-vlm"), ("-", "")):
        client.configuration.return_value = {"userconfig": saved}
        answers = iter(("3", "", "", "", answer))
        configure("/model", client, renderer)
        assert client.update_configuration.call_args.args[1]["verifier_model"] == model
    client.configuration.return_value = state
    for group in ("hugging_face", "ngc_api"):
        configure("/" + group, client, renderer)
        client.update_configuration.assert_called_with(group, {"api_key": "fixture-secret"})
    answers = iter(("1", "2444"))
    client.update_configuration.return_value = {"restart_required": True, "restart_command": "restart-example"}
    configure("/system", client, renderer)
    client.update_configuration.assert_called_with("system", {"KHAI_WORKER_LISTENER_PORT": "2444"})
    assert "restart-example" in str(renderer.mock_calls)
    assert "fixture-secret" not in str(renderer.mock_calls)
    client.configuration.return_value = {"userconfig": {"NGC_API_KEY": False, "HF_TOKEN": False}}
    show_registry_status(client, renderer)
    assert "/hugging_face" in str(renderer.mock_calls) and "/ngc_api" in str(renderer.mock_calls)


def test_cli_effort_shows_and_sets_khais_reasoning_effort(monkeypatch):
    client, renderer = Mock(), Mock()
    client.configuration.return_value = {"userconfig": {"KHAI_LLM_EFFORT": ""}}
    configure_effort("LOW", client, renderer)
    client.update_configuration.assert_called_once_with("effort", {"effort": "low"})
    client.update_configuration.reset_mock()
    configure_effort("medium", client, renderer)
    client.update_configuration.assert_not_called()
    assert "Choose high or low." in str(renderer.mock_calls)
    answers = iter(("",))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    configure_effort("", client, renderer)  # shows the effort (high when unset); Enter keeps it
    client.update_configuration.assert_not_called()
    assert "Reasoning effort is high." in str(renderer.mock_calls)
    answers = iter(("high",))
    configure_effort("", client, renderer)
    client.update_configuration.assert_called_once_with("effort", {"effort": "high"})
