---
topic: model_settings
description: The user asks about or wants to change the inference models, endpoints, credentials or system settings
error_codes: [deft_not_configured]
---
# Guide: inference models and settings

Answer inference configuration questions directly, even without a training request.
Intake, the CV agent and Feedback use the harness profile (`KHAI_LLM_MODEL`, `KHAI_LLM_BASE_URL`).
The plan supervisor, every LLM-backed decision in the Data, Model and HPO gears, and
`astra_attribute` gap analysis use the DEFT profile (`KHAI_DEFT_MODEL`, `KHAI_DEFT_BASE_URL`).
Iteration settings, routing and next-branch checks use DEFT whenever an agent answers, even with
deterministic gap analysis (which makes no VLM call). Policy decisions and the HPO trial proposer
run without an LLM.

- Each profile has its own credential. To switch the harness (Intake, CV agent) model, the user
  enters `/model` and chooses `khai llm`; for the plan supervisor, gear or Astra model, `/model`
  and `deft vlm`.
- Missing Hugging Face or NGC credentials: `/hugging_face`, `/ngc_api`.
- System settings: `/system`, then give the restart command for this gateway's deployment mode.
- Quote a configured model name or endpoint only when a trusted result supplies it.
- If the user requires a profile change before training, explain the setup and wait for their
  confirmation before proposing.
- `deft_not_configured` (proposal, approval or resume): tell the user to configure the DEFT model
  and endpoint with `/model` → `deft vlm`, then retry. Chat and catalog questions still work.
