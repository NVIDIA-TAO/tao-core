# KHAI onboarding, gateway configuration and DEFT inference

This document describes the KHAI-512 working tree as of 2026-12-02. It covers the settings an operator can change, where they are saved, when they take effect, and how to verify which model answered a gear decision.

## First setup and repeat onboarding

Run `./onboarding.sh` from the checkout’s `khai/` directory. The launcher asks where to run the gateway (host, Docker or OpenShell; host by default), whether to install a local GPU worker (yes by default), and which working directory to use. A local worker shares its data directory with the gateway. OpenShell also asks for a sandbox name and policy file. Ports, token limits and telemetry use defaults during onboarding.

The first question in **Settings** is the harness inference endpoint, followed by the harness model and hidden API key. The endpoint and model are required and default to `https://inference-api.nvidia.com/v1/` and `azure/openai/gpt-6-astra`. Onboarding does not ask for the plan supervisor profile: the DEFT profile starts with the harness endpoint, model and key, and `/model` → `deft vlm` changes it later. It does not ask for the NGC API key or Hugging Face token either: set them with `/ngc_api` and `/hugging_face`. A key the launcher already holds, such as one in an older `.env`, is carried over. A direct `khai gateway serve` can start without a model so the operator can configure it later.

On a repeat run, each saved public setting appears in brackets beside **skip to keep the current value**. A workspace configured for Astra shows the following prompts.

```text
Harness model (Intake and CV agent) [azure/openai/gpt-6-astra] (skip to keep the current value):
Harness LLM API key (skip to keep the current value):
```

Press Enter to retain the value. The model prompts read the workspace’s saved endpoints and names, including changes made through `/model`, even with the gateway stopped. Missing fields fall back to the launcher’s `.env` and then the template. Credential input is hidden. A blank credential prompt keeps the saved key for the same endpoint. Selecting a different endpoint requires supplying its key if it needs one. Once a field exists in `config.yaml`, use the corresponding CLI command below to replace it. [Onboarding script](../../khai/onboarding.sh) · [Settings prompts](../../khai/scripts/configure_env.sh)

## Configuration ownership and storage

On each startup, the gateway reads `.env` (or `KHAI_ENV_FILE`) and the launcher environment. It creates `KHAI_WORK_DIR/config.yaml` if needed and imports **only missing fields**. An existing YAML value wins, including an explicitly empty credential. If no working directory is configured, the default is `~/.khai/working_directory`. Host mode uses the directory directly. Docker and OpenShell mount it so the configuration survives gateway restarts.

| Owner | Settings | When they take effect |
| --- | --- | --- |
| Launcher | Deployment mode (`KHAI_DEPLOY_MODE`), working directory, mounts and sandbox settings | At launch. The runtime API cannot change the deployment mode. |
| Gateway `userconfig` | Two inference profiles and two registry credentials, listed below | After a successful runtime update. |
| Gateway `systemconfig` | Gateway settings, including the eight editable through `/system` | On gateway restart. |

The gateway stores credentials on disk in its owner-readable, owner-writable configuration file (mode `0600`). The store locks updates and atomically replaces the file. The read API exposes only a true/false presence flag for each credential. Onboarding stages initial keys privately and omits their values from the generated `.env` and its backup. Legacy `KHAI_VLM_*` profile values can supply the initial DEFT settings when the DEFT profile is absent. [Startup and migration](../../khai/apps/cli/main.py) · [Workspace store](../../khai/apps/config/workspace.py)

## Runtime user settings

Use the slash commands in an interactive `khai` session. Intake directs requests to change a model or credential to these commands. Both inference profiles accept HTTP or HTTPS, inferred from the endpoint URL. Neither requires an HTTP opt-in flag. To refuse a plain `http://` harness endpoint, start the gateway with `KHAI_LLM_ALLOW_HTTP=false` in its environment or `.env` file (read at each start, never saved to `config.yaml`): a plain-http `KHAI_LLM_BASE_URL` then stops the gateway at startup, and a `/model` → `khai llm` update to one is refused, with `insecure_provider_endpoint`. Unset (or `true`), a plain-http endpoint keeps working. `KHAI_LLM_TRACE_HEADERS=true`, read the same way (at each start, never saved), makes the harness and DEFT providers send each model request's correlation headers for a tracing gateway such as NeMo Relay set as the base URL, and `KHAI_NEMO_RELAY=true` makes the gateway trace its agent runs, tool calls and model calls in process with NeMo Relay ([Tracing model calls through NeMo Relay](../integrations/nemo-relay.md)). [LLM settings](../../khai/apps/config/llm.py) Enter the key in the hidden credential prompt and keep credentials, query strings and fragments out of the endpoint URL.

| CLI command and API group | Fields in `userconfig` | Check before saving |
| --- | --- | --- |
| `/model` → `khai llm` (`khai`) | `KHAI_LLM_BASE_URL`, `KHAI_LLM_MODEL`, `KHAI_LLM_API_KEY` | A short Chat Completions request must return decodable, nonempty text. |
| `/model` → `deft vlm` (`deft`) | `KHAI_DEFT_BASE_URL`, `KHAI_DEFT_MODEL`, `KHAI_DEFT_API_KEY` | Two Responses API requests must succeed. An image request must produce text, and a tool request must return the expected `ping` call with empty arguments. |
| `/model` → `sdg` (`sdg`) | `KHAI_SDG_BASE_URL`, `KHAI_SDG_MODEL`, `KHAI_SDG_API_KEY`, `KHAI_SDG_VERIFIER_BASE_URL`, `KHAI_SDG_VERIFIER_MODEL`, `KHAI_SDG_VERIFIER_API_KEY` | None: the services are not called on save (a generate Job checks that the generator and the verifier answer and take their keys before it generates). The verifier is a PAS verify service (`/v1/verify_pas`) when its model is empty, else a chat VLM (OpenAI `/v1/chat/completions`, such as the DEFT VLM) asked for every PAS attribute; the CLI keeps the model on Enter and clears it with `-`. Both URLs must be http(s) URLs without credentials, query or fragment (with or without the trailing `/v1`), and the image model must be named; either key may be empty for a service without one. Both URLs empty remove the profile. |
| `/hugging_face` (`hugging_face`) | `HF_TOKEN` | A nonempty token must pass the Hugging Face identity check. Clearing it allows anonymous public downloads. |
| `/ngc_api` (`ngc_api`) | `NGC_API_KEY` | A nonempty key must pass the NGC identity or token-exchange check for its key type. Private NGC models need a key; public ones (such as the person detector a plan that generates uses, TAO PeopleNet) download without one. |
| `/effort high`, `/effort low` (`effort`) | `KHAI_LLM_EFFORT` | None: it must be `high` or `low`. Intake's reasoning effort: `high` (the default, also when unset) leaves the model server's default, so a thinking model (Qwen3 on vLLM) reasons before each Intake turn; `low` sends `chat_template_kwargs.enable_thinking: false` for Intake's turns only (faster, but the model calls its tools less reliably). It applies to the next turn without a restart, and `/model` keeps it. `/effort` alone shows it and asks. |

**Blank input depends on the command.** In `/model`, Enter keeps the displayed endpoint or model (in `/model` → `sdg`, the displayed URLs and model). An empty API key requests anonymous inference and must pass the same model checks. In `/hugging_face` and `/ngc_api`, an empty replacement clears the credential immediately without a provider check. The CLI points users to these commands when credentials are missing.

The CLI reads `GET /v1/config` and submits `PUT /v1/config/{group}`. Model updates take all three string fields `base_url`, `model` and `api_key`; `sdg` takes `base_url`, `model`, `api_key`, `verifier_base_url`, `verifier_model` and `verifier_api_key`. Both registry groups take `api_key`; `effort` takes `effort`. Successful updates return HTTP 200 and the redacted configuration. Inference probes send JSON with `Accept: application/json` and include a bearer authorization header when a key is supplied. An unreachable provider or unusable response, even an upstream HTTP 200, fails the probe with `config_check_failed` (HTTP 422). The previous profile stays active. After a successful update, subsequent chat turns, plan drafts or registry downloads use the new settings. The gateway’s FastAPI docs are at `/docs` and the schema is at `/openapi.json`. [REST routes](../../khai/apps/gateway/app.py) · [Update handling](../../khai/apps/gateway/configuration.py) · [Provider checks](../../khai/integrations/llm/config_probe.py) · [CLI prompts](../../khai/apps/cli/configuration.py)

## Which model a plan uses

| Operation | Inference behavior |
| --- | --- |
| Intake, CV agent, chat feedback | Use the harness profile. The CV agent reports the configured DEFT model when proposing a plan. |
| Plan supervisor | Uses the DEFT profile. The agents that do steps of a plan, such as the review of a round, use it too. HPO proposes its trials by coded rules. |
| Gap analysis | `astra_attribute` and `astra_discover` use the DEFT endpoint, model and credential for image inference (`astra_discover`: the VLM describes a sample of the failing queries and defines the failure types). The `analyze` step runs in the data-services image. Deterministic gap analysis makes no VLM call. The operator changes Astra’s model through `/model` → `deft vlm`. |
| Synthetic data generation | A DEFT round's `generate` step (the `zimage_t2i_v2` method, pytorch image) uses the SDG profile: the image generator (an OpenAI images API, such as `vllm serve Tongyi-MAI/Z-Image-Turbo --omni --host 0.0.0.0 --port 8091`, registered as `http://localhost:8091/v1`: the Jobs reach a `localhost` service through the machine's network interfaces, so it must not listen on 127.0.0.1 only) and the PAS verifier that labels each generated person; its dress and cropped-jacket checks use the DEFT profile's VLM. Without an SDG profile (the default after onboarding) every round mines: the failure router never chooses generation, and the generate step returns nothing. A plan keeps the servers that it was approved with; each key is sent only to its own URL, and a `localhost` URL is sent as the host to a worker on the gateway's machine. |

When drafting, KHAI reads the current DEFT profile and includes the configured model in `summary.deft_model`. A proposal always uses the DEFT profile set with `/model` → `deft vlm`, and the gateway shows its model and endpoint with it. If the DEFT model or endpoint changes before approval, approval returns `deft_profile_changed` naming the proposed and the current model and endpoint, and reading the stored proposal (`plan_proposal`) adds a `deft_profile_changed` warning: Intake proposes again with the current profile and shows the new proposal before asking for approval. Approved plans with a saved binding keep their model and endpoint across later profile changes and restarts. A replan creates its replacement plan with the DEFT profile current at that time. The plan record holds a credential reference. The gateway keeps endpoint-specific DEFT and SDG keys in a private `.deft-credentials.yaml` in the workspace so it can resume those plans. Removing the SDG profile (both URLs empty) also forgets all kept SDG keys. A plan keeps its image generator and verifier too, not only its DEFT profile ([the plans of a gateway](../harness/cv-workflow-plans.md#the-plans-of-a-gateway-plangatewaypy)). [Plan approval](../../khai/harness/cv/plan/request.py) · [Approved profile resolution](../../khai/apps/bootstrap/profiles.py) · [Images](../../khai/skills/data-gear/SKILL.md)

## System settings and restart

The interactive `/system` command edits one field at a time. Its API, `PUT /v1/config/system`, accepts one or more editable fields. The gateway validates and saves the change. The response includes `restart_required`, `deploy_mode` and `restart_command`. The running service continues using its active settings until restarted.

| Editable field | Default |
| --- | --- |
| `KHAI_LLM_MAX_CONTEXT_TOKENS` | `1000000` |
| `KHAI_LLM_MAX_OUTPUT_TOKENS` | `16384` |
| `KHAI_LLM_TIMEOUT_SECONDS` | `240` seconds |
| `KHAI_GATEWAY_PORT` | `8650` |
| `KHAI_WORKER_LISTENER_ADDRESS` | `0.0.0.0` |
| `KHAI_WORKER_LISTENER_PORT` | `2333` |
| `KHAI_TELEMETRY_QUEUE_CAPACITY` | `10000` |
| `KHAI_TELEMETRY_ENABLED` | `true` |

The gateway API binds to loopback. The worker listener has a separate address and port. In OpenShell, the worker listener binds inside the sandbox and the launcher configures host forwarding. The two ports must differ. `KHAI_WORKER_LISTENER_CERTIFICATE` and `KHAI_WORKER_LISTENER_KEY`, which make the worker channel [encrypted](../integrations/compute.md#encrypted-channel), are not among these fields: the gateway reads them from `.env` at each start and never saves them to `config.yaml`. Run the applicable restart command from the checkout’s `khai/` directory. [System defaults and restart commands](../../khai/apps/config/workspace.py)

| Deployment | Restart command |
| --- | --- |
| Host | `systemctl --user restart khai-gateway.service` |
| Docker | `./scripts/container.sh stop && ./scripts/container.sh start` |
| OpenShell | `./scripts/sandbox.sh stop && ./scripts/sandbox.sh start` |

The [onboarding tests](../../khai/tests/apps/test_onboarding.py) exercise first-run defaults, repeat terminal prompts, hidden credentials, and launcher behavior. The [gateway configuration tests](../../khai/tests/apps/test_gateway_configuration.py) cover migration precedence, validated live updates, plan binding, restart state and CLI redaction.
