# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive gateway configuration. Secret entry bypasses readline and the conversation."""

from getpass import getpass

from khai.apps.cli.client import GatewayError
from khai.apps.config.llm import SDG_KEYS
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
        renderer.info("NGC is anonymous: public models only. Use /ngc_api for private downloads.")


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


SDG_PROMPTS = (
    ("base_url", "Image generation endpoint (OpenAI images API, e.g. http://127.0.0.1:8091/v1)"),
    ("model", "Image model name"),
    ("api_key", "Image endpoint API key (empty for none): "),
    ("verifier_base_url", "PAS verifier endpoint (a PAS verify service, or a chat VLM's endpoint)"),
    ("verifier_model", "Verifier VLM model (a chat VLM asked for the attributes; - for none: a PAS verify service)"),
    ("verifier_api_key", "Verifier API key (empty for none): "),
)
OPTIONAL = {"verifier_model"}  # answered "-": cleared
CLEAR = "-"


def configure_sdg(settings):
    """The ``/model sdg`` answers: the image generator and the PAS verifier a DEFT round generates
    synthetic data with (keys asked without echo; empty keys for services without one; the verifier's
    model is kept on Enter and cleared with ``-``)."""
    body = {}
    for field, label in SDG_PROMPTS:
        if field.endswith("api_key"):
            body[field] = getpass(label)
            continue
        current = settings[SDG_KEYS[field]]
        answer = input(f"{label} [{current}]: ").strip()
        body[field] = "" if field in OPTIONAL and answer == CLEAR else answer or current
    return body


def configure(command, client, renderer):
    state = client.configuration()
    if command == "/model":
        choice = input("Model profile [1 khai llm, 2 deft vlm, 3 sdg]: ").strip().lower()
        kind = {"1": "khai", "khai llm": "khai", "2": "deft", "deft vlm": "deft", "3": "sdg", "sdg": "sdg"}.get(
            choice
        )
        if not kind:
            renderer.info("Choose 1, 2 or 3.")
            return
        settings = state["userconfig"]
        if kind == "sdg":
            body = configure_sdg(settings)
            client.update_configuration(kind, body)
            renderer.info("Configuration saved.")
            return
        prefix = PROFILES[kind]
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
