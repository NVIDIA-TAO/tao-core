# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive gateway configuration. Secret entry bypasses readline and the conversation."""

from getpass import getpass

from khai.apps.cli.client import GatewayError
from khai.apps.config.workspace import PROFILES


def show_registry_status(client, renderer):
    try:
        state = client.configuration()
    except GatewayError as error:
        if error.status != 404:
            renderer.info(error.message)
        return
    user = state["userconfig"]
    if not user["HF_TOKEN"]:
        renderer.info("Hugging Face is anonymous. Use /hugging_face for gated or private downloads.")
    if not user["NGC_API_KEY"]:
        renderer.info("NGC downloads need a key. Set one with /ngc_api.")


EFFORTS = {
    "high": "high: khai reasons before it answers (best answers and tool use; slower)",
    "low": "low: khai answers without reasoning first (faster turns)",
}


def configure_effort(choice, client, renderer):
    """Show khai's reasoning effort, or set it to ``choice`` (high or low; asked when empty)."""
    current = client.configuration()["userconfig"].get("KHAI_LLM_EFFORT") or "high"
    if not choice:
        renderer.info(f"Reasoning effort is {current}. " + "; ".join(EFFORTS.values()) + ".")
        choice = input(f"Effort [high, low] ({current}): ").strip()
        if not choice:
            return
    choice = choice.lower()
    if choice not in EFFORTS:
        renderer.info("Choose high or low.")
        return
    client.update_configuration("effort", {"effort": choice})
    renderer.info(f"Reasoning effort set to {EFFORTS[choice]}.")


def configure(command, client, renderer):
    state = client.configuration()
    if command == "/model":
        choice = input("Model profile [1 khai llm, 2 deft vlm]: ").strip().lower()
        kind = {"1": "khai", "khai llm": "khai", "2": "deft", "deft vlm": "deft"}.get(choice)
        if not kind:
            renderer.info("Choose 1 or 2.")
            return
        prefix = PROFILES[kind]
        settings = state["userconfig"]
        body = {}
        for field, label in (("base_url", "Inference endpoint"), ("model", "Model name")):
            current = settings[prefix + field.upper()]
            body[field] = input(f"{label} [{current}]: ").strip() or current
        body["api_key"] = getpass("API key (empty for anonymous inference): ")
    elif command == "/system":
        values = state["systemconfig"]
        fields = list(values)
        for i, name in enumerate(fields, 1):
            renderer.info(f"{i}. {name} = {values[name]}")
        if state["restart_required"]:
            renderer.info("Pending restart. Run " + state["restart_command"])
        name = input("Field number or name (Enter to close): ").strip()
        if not name:
            return
        if name.isdigit() and 1 <= int(name) <= len(fields):
            name = fields[int(name) - 1]
        if name not in values:
            renderer.info("Unknown system setting.")
            return
        body = {name: input("New value: ").strip()}
        kind = "system"
    else:
        kind = command[1:]
        body = {"api_key": getpass("New credential (empty clears it): ")}
    result = client.update_configuration(kind, body)
    renderer.info("Configuration saved.")
    if result["restart_required"]:
        renderer.info("Restart the gateway to apply pending system settings. Run " + result["restart_command"])
