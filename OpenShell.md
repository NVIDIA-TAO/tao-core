# OpenShell support

Part of the KHAI docs: [README](README.md) · [Architecture](Architecture.md) · [OpenShell](OpenShell.md) · [Knowledge](Knowledge.md)

[NVIDIA OpenShell](https://github.com/NVIDIA/OpenShell) runs the gateway in a sandbox: a filesystem
policy (Landlock), a fixed process identity and network egress that is denied by default. Onboarding
can install it (`khai/scripts/install_openshell.sh`: OpenShell 0.1.6, pinned by the SHA-256 of its
installer, run as a systemd user service with Docker as its compute driver) and
`khai/scripts/sandbox.sh` creates and runs the sandbox. The policy is
[khai/deploy/openshell/policy.yaml](khai/deploy/openshell/policy.yaml), or the file
`KHAI_SANDBOX_POLICY_FILE` names.

For agent-written scripts see [execution modes](docs/integrations/code-sandbox.md#choose-an-execution-mode).
To give Intake access to CPU sessions, GPU experiments or reviewed commands on named targets,
see [worker enrollment](docs/integrations/openshell-unified.md). The workflow engine still runs
approved training on its own Docker worker.

## Network egress allowlist

Only these endpoints are reachable from the sandbox, and only by the listed binaries; everything else
is refused.

| Rule | Endpoints (port 443 unless noted) | Binaries | For |
| --- | --- | --- | --- |
| `model_endpoint` | `api.openai.com` | the gateway's Python | The LLM endpoint: change `host` to your `KHAI_LLM_BASE_URL` host. |
| `nvidia_model_endpoint` | `inference-api.nvidia.com` | the gateway's Python | The NVIDIA inference endpoint. |
| `vlm_endpoint` (commented out) | the gap analysis' own VLM endpoint, e.g. `10.0.0.5:8000` (`allowed_ips` `10.0.0.5/32`) | the gateway's Python | Plan inference; uncomment it and set it to your `KHAI_DEFT_BASE_URL` ([Harness and DEFT inference](Knowledge.md#harness-and-deft-inference)). |
| `model_sources` | NGC: `api.ngc.nvidia.com`, `authn.nvidia.com`, `files.ngc.nvidia.com`, `xfiles.ngc.nvidia.com`; Hugging Face: `huggingface.co`, `cdn-lfs.huggingface.co`, `cdn-lfs-us-1.hf.co`, `cas-bridge.xethub.hf.co`, `us.aws.cdn.hf.co` | the gateway's Python | The teacher's files. Downloads follow redirects to these file hosts, so a host Hugging Face or NGC moves to must be added. |
| `s3_endpoint` | `10.86.83.44:8333` (`allowed_ips` `10.86.83.44/32`) | the gateway's Python | One S3-compatible endpoint. Set it to yours (OpenShell refuses private addresses that `allowed_ips` does not cover), or remove it. |
| `allow_google_com_443` | `google.com`, `www.google.com` | `curl`, `wget` | Connectivity tests from a shell in the sandbox; remove it for real use. |

The HTTPS rules use `tls: skip` (OpenShell relays TLS untouched), because the gateway's HTTP client
does not trust OpenShell's CA; the S3 rule names no protocol, so it relays plain `http://` too. The
binaries are matched by real path: `/app/.venv/bin/python` is `/usr/local/bin/python3.12`. Network rules change live, without recreating the sandbox:
`openshell policy set --policy <policy file> <sandbox name>`. The worker channel needs no egress
rule: workers dial in through a forward.

## Ports forwarded into the sandbox

`scripts/sandbox.sh create` and `start` forward two host ports into the sandbox
(`openshell forward start`); `stop` removes them.

| Host address | Into | For |
| --- | --- | --- |
| `127.0.0.1:KHAI_GATEWAY_PORT` (8650) | the gateway's REST service | The CLI, on loopback only. |
| `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` (`0.0.0.0:2333`) | the worker listener | Workers: one on this machine dials `127.0.0.1:2333`, one on another machine `<this machine's address>:2333`. Inside the sandbox the listener binds `0.0.0.0`, because the forward is its only way in. The default workflow listener allows open registration. The [enrolled listener](docs/integrations/worker-protocol.md#worker-transport) checks worker identities and roles. Restrict plaintext traffic to a trusted network. The channel is plain text unless you set up an [encrypted channel](docs/integrations/compute.md#encrypted-channel). |

## Folders mounted from the host

- **`KHAI_WORK_DIR`**, read-write at the same path: the optional `site.json`, the `data/` and `models/`
  stores, the plans (`state/`), what their steps make (`gears/`) and the gateway's logs
  (`logs/gateway/`) ([working folder](Architecture.md#working-folder)). With a GPU worker on this machine it is the
  worker's `<KHAI_TARGET_ROOT>/data` folder, so the gateway and the worker share files directly.
- **`KHAI_SANDBOX_MOUNTS`**, optional: more comma-separated absolute host folders, each at its own path
  (`:ro` for read-only), such as a research pack folder a gear container mounts. Allow each in the
  policy file's `filesystem_policy` yourself.

Host folders need an OpenShell gateway that allows bind mounts: `allow_driver_config` and
`enable_bind_mounts` in its config (`~/.config/openshell/gateway.toml`, named by
`OPENSHELL_GATEWAY_CONFIG` in `~/.config/openshell/gateway.env`). Onboarding asks before writing that
config, and only where none exists ([steps under OpenShell](Knowledge.md#steps-under-openshell)).
OpenShell calls this an unsafe operator override: every sandbox of that OpenShell gateway may then
mount host folders.

## Inside the sandbox

- The sandbox gets a temporary copy of the policy file, with `KHAI_WORK_DIR` added to
  `filesystem_policy.read_write` (unless listed) and `process.run_as_group` set to your group. The
  gateway runs as the image's user, `sandbox`, whose uid is yours.
- Read-only: `/usr`, `/lib`, `/bin`, `/sbin`, `/etc`, `/app` (the application and its `.venv`),
  `/opt/khai/models` (the bundled embedding model), `/proc`, `/dev`, `/var/log`. Read-write:
  `/var/lib/khai` (the conversation and knowledge databases, inside the sandbox) and `/tmp`.
- The filesystem and process settings are fixed when the sandbox is created: recreate it to change
  them (`scripts/sandbox.sh create`, which replaces the sandbox and its database).
- Every gateway setting reaches the sandbox as `--env`, the model keys included, so code in the
  sandbox can read them; moving the keys to an OpenShell provider is not done yet.
