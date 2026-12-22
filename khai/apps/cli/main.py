# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point: session management and plan queries against the KHAI gateway."""

import argparse
import asyncio
import json
import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from khai.core.errors import KhaiError, ValidationError

from khai.apps.cli import knowledge as knowledge_cli
from khai.apps.cli import target as target_cli
from khai.apps.cli import telemetry as telemetry_cli
from khai.apps.cli import worker as worker_cli
from khai.apps.cli import workflow as workflow_cli
from khai.apps.cli.client import GatewayClient, GatewayError
from khai.apps.cli.render import Renderer, Waiting, live_lines
from khai.apps.config.app import AppConfig
from khai.apps.config.dotenv import load_dotenv_file, load_settings_file
from khai.apps.config.server import ServerConfig
from khai.apps.config.storage import OPTIONAL_S3_FIELDS, REQUIRED_S3_FIELDS
from khai.apps.config.workspace import RETIRED, WorkspaceConfig, workspace_directory
from khai.apps.host.gpu_smoke import DEFAULT_MODEL_URI, DEFAULT_WAIT_SECONDS

ClientFactory = Callable[[ServerConfig], GatewayClient]
_LIST_PAGE_SIZE = 200
_FATAL_CHAT_ERRORS = frozenset(
    {"gateway_unreachable", "chat_not_configured", "session_not_found"}
)
_CLIENT_ENV_FILE_NAMES = frozenset({"KHAI_GATEWAY_HOST", "KHAI_GATEWAY_PORT"})
_RUNTIME_MODULES = frozenset({"httpx", "fastapi", "uvicorn", "starlette"})
# The model key's name before KHAI_LLM_API_KEY; only used to point at the rename.
_PREVIOUS_API_KEY_VARIABLE = "OPENAI_API_KEY"
_EXIT_USAGE = 2
_EXIT_INTERRUPTED = 130
# How a passed GPU smoke test says the worker got the gear's files, by its mode.
_SMOKE_SHARING = {"folders": "shares the gateway's folders", "storage": "gets its files through S3",
                  "channel": "gets its files over its connection with the gateway"}
# How often an open chat on a terminal checks the session for messages it did not send (the plan
# updates the plan scheduler posts, and khai's answers to them) and the live progress of its plans,
# shown above the prompt. KHAI_CHAT_WATCH_SECONDS overrides
# it; 0 turns the check off.
DEFAULT_WATCH_SECONDS = 3.0
_HELP = """Commands:
  /help      show this help
  /model     configure khai llm or deft vlm
  /effort    show or set khai's reasoning effort: /effort high (the default) or /effort low
  /hugging_face  update the Hugging Face token
  /ngc_api   update the NGC API key
  /system    view or change gateway system settings
  /attach PATH  review a local file or folder for this session
  /history   show the whole conversation again
  /exit      leave (also /quit or Ctrl-D)
Plan updates (a plan was submitted, a gear ended, a decision is late, the plan ended,
your change or stop was handled) and khai's answers to them appear on their own while you are
at the prompt."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="khai", description="KHAI command line interface"
    )
    groups = parser.add_subparsers(dest="group", required=True)

    gateway = groups.add_parser(
        "gateway", help="run the gateway service"
    ).add_subparsers(dest="command", required=True)
    gateway.add_parser(
        "serve", help="serve the REST gateway on loopback and the worker listener"
    )

    session = groups.add_parser(
        "session", help="manage conversation sessions"
    ).add_subparsers(dest="command", required=True)
    new = session.add_parser(
        "new", help="create a session, print its ID and start chatting"
    )
    new.add_argument("--no-chat", action="store_true", help="only create the session")
    new.add_argument("--gpu-worker", metavar="ID", help="approve PyTorch scripts on this worker")
    new.add_argument("--gpu-device", type=int, help="approved GPU index on the worker (default 0)")
    new.add_argument("--gpu-seconds", type=int, help="GPU script time budget for the session (1–3600, default 600)")
    new.add_argument(
        "--read-only", type=Path, action="append", default=[], metavar="DIR",
        help="grant this session read access to an absolute host directory (repeatable, host OpenShell only)",
    )
    new.add_argument(
        "--snapshot", type=Path, action="append", default=[], metavar="DIR",
        help="copy supported UTF-8 project files to this OpenShell CPU session (repeatable, absolute path)",
    )
    execution = groups.add_parser("execution", help="inspect script environments")
    commands = execution.add_subparsers(dest="command", required=True)
    target_cli.add_parser(commands)
    commands.add_parser("list", help="show the configured worker image and local GPU inventory")
    worker = commands.add_parser("worker", help="run a foreground GPU worker for a trusted loopback gateway")
    worker.add_argument("--root", type=Path, required=True, help="gateway's KHAI_EXECUTION_GPU_ROOT")
    worker.add_argument("--port", type=int, required=True, help="gateway's loopback worker listener port")
    worker.add_argument("--allow-input", type=Path, action="append", default=[], metavar="DIR",
                        help="allow the gateway to request mounts under DIR (repeat for each input)")
    session.add_parser("list", help="list sessions, newest activity first")
    session.add_parser("artifacts", help="show retained GPU artifacts and checksums").add_argument("session_id")
    provenance = session.add_parser("provenance", help="show script execution records as JSON, newest first")
    provenance.add_argument("session_id", help="ID or unique prefix")
    provenance.add_argument("--limit", type=int, metavar="N", help="show only the newest N records (default all)")
    diff = session.add_parser("diff", help="export a private workspace diff to redirected stdout")
    diff.add_argument("session_id", help="ID or unique prefix")
    diff.add_argument("record_id", help="full patch export record ID from session provenance")
    apply = session.add_parser("apply", help="review and approve one exported patch on this host")
    apply.add_argument(
        "session_id", help="full ID for offline --status or --recover, unique prefix also accepted for apply",
    )
    apply.add_argument("record_id", help="full patch export record ID from session provenance")
    apply.add_argument("--project", type=Path, required=True, metavar="DIR", help="original absolute directory")
    action = apply.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="show the local receipt without changing files")
    action.add_argument("--recover", action="store_true", help="review rollback or cleanup after interruption")
    session.add_parser("cancel", help="stop the active GPU command and revoke GPU access").add_argument("session_id")
    session.add_parser("show", help="show session metadata").add_argument(
        "session_id", help="ID or unique prefix"
    )
    resume = session.add_parser(
        "resume", help="show a session's history and continue chatting"
    )
    resume.add_argument("session_id", help="ID or unique prefix")
    resume.add_argument("--no-chat", action="store_true", help="only show the history")
    for command in (new, resume):
        command.add_argument(
            "--show-commands", action="store_true",
            help="show live Python and Bash scripts, output previews and exit status (may include private data)",
        )
    detach = session.add_parser(
        "detach", help="discard attached files, CPU snapshots and GPU access, retaining chat and exported artifacts"
    )
    delete = session.add_parser("delete", help="delete a session")
    for command in (detach, delete):
        command.add_argument("session_id", help="ID or unique prefix")
        command.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    storage = groups.add_parser(
        "storage", help="check S3-compatible object storage"
    ).add_subparsers(dest="command", required=True)
    _add_s3_arguments(
        storage.add_parser(
            "check",
            help="create the S3 storage, upload and download a dummy file from this machine",
        ),
        required=True,
    )
    endpoint = storage.add_parser(
        "endpoint",
        help="manage the S3 credentials the gateway signs workers' object URLs with",
    ).add_subparsers(dest="endpoint_command", required=True)
    add = endpoint.add_parser(
        "add", help="add an endpoint's credentials, or replace them"
    )
    add.add_argument(
        "--endpoint",
        required=True,
        dest="endpoint_url",
        help="e.g. http://10.0.0.5:8333",
    )
    add.add_argument("--access-key-id", required=True)
    add.add_argument(
        "--secret-access-key",
        required=True,
        help="visible in shell history and the process list; kept in the gateway's memory only",
    )
    add.add_argument("--region", help="default us-east-1")
    add.add_argument(
        "--default",
        action="store_true",
        help="resolve s3:// object URLs to this endpoint",
    )
    endpoint.add_parser("list", help="list the endpoints, without their secrets")
    endpoint.add_parser("remove", help="forget an endpoint's credentials").add_argument(
        "--endpoint", required=True, dest="endpoint_url"
    )

    smoke_test = groups.add_parser(
        "smoke-test", help="run end-to-end checks through the gateway"
    ).add_subparsers(dest="command", required=True)
    gpu = smoke_test.add_parser(
        "gpu",
        help="open the gear containers on a registered GPU worker, check that each sees a model file "
        "the gateway downloads from NGC, and render an image on the GPU into the shared Job folders",
    )
    gpu.add_argument(
        "--model-uri",
        default=DEFAULT_MODEL_URI,
        help=f"the model the gateway downloads into the gear site's models store (default {DEFAULT_MODEL_URI})",
    )
    gpu.add_argument(
        "--worker",
        dest="worker_id",
        help="worker ID (default: the first registered worker)",
    )
    gpu.add_argument(
        "--wait-seconds",
        type=float,
        default=DEFAULT_WAIT_SECONDS,
        help=f"how long to wait for the worker to be registered (default {DEFAULT_WAIT_SECONDS:g})",
    )
    _add_s3_arguments(gpu, required=False)

    plan = groups.add_parser("plan", help="query plans of a session").add_subparsers(
        dest="command", required=True
    )
    plan.add_parser(
        "list", help="list a session's plans (not implemented yet)"
    ).add_argument("session_id", help="ID or unique prefix")
    show = plan.add_parser("show", help="show one plan (not implemented yet)")
    show.add_argument("session_id", help="ID or unique prefix")
    show.add_argument("plan_id")
    plan.add_parser(
        "queue",
        help="show a session's running and queued plans, with each queued plan's place in the queue "
        "and estimated wait",
    ).add_argument("session_id", help="ID or unique prefix")
    worker_cli.add_commands(groups)
    workflow_cli.add_commands(groups)
    knowledge_cli.add_commands(groups)
    telemetry_cli.add_commands(groups)
    return parser


def _add_s3_arguments(parser: argparse.ArgumentParser, *, required: bool) -> None:
    """The S3 target, given per command; nothing is read from the environment or .env. ``required``
    as argparse's: whether the command needs one (an optional one is given whole or not at all)."""
    s3 = parser.add_argument_group("S3 storage")
    s3.add_argument(
        "--s3-endpoint", required=required, dest="endpoint_url", help="endpoint URL"
    )
    s3.add_argument("--s3-bucket", required=required, dest="bucket")
    s3.add_argument("--s3-access-key-id", required=required, dest="access_key_id")
    s3.add_argument(
        "--s3-secret-access-key",
        required=required,
        dest="secret_access_key",
        help="visible in shell history and the process list; prefer a key limited to this bucket",
    )
    s3.add_argument("--s3-region", dest="region", help="default us-east-1")
    s3.add_argument(
        "--s3-addressing-style",
        dest="addressing_style",
        choices=("path", "virtual", "auto"),
        help="default path",
    )


def _s3_values(arguments: argparse.Namespace) -> dict[str, str | None]:
    return {
        field: getattr(arguments, field)
        for field in (*REQUIRED_S3_FIELDS, *OPTIONAL_S3_FIELDS)
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    client_factory: ClientFactory | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run one command and return a process exit code."""
    arguments = build_parser().parse_args(argv)
    environment = os.environ if environment is None else environment
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    try:
        if (arguments.group, arguments.command) == ("execution", "target"):
            def probe_client() -> GatewayClient:
                connection = _with_gateway_address_from_env_file(environment)
                return (client_factory or _default_client)(ServerConfig.from_environment(connection))

            return target_cli.run(arguments, environment, out, probe_client)
        if (arguments.group, arguments.command) == ("execution", "worker"):
            from khai.apps.bootstrap.script_worker import serve_worker

            return serve_worker(arguments.root, arguments.port, tuple(arguments.allow_input), environment)
        if arguments.group == "knowledge":
            return knowledge_cli.run(arguments, environment, out)
        if arguments.group == "workflow":
            return workflow_cli.run(arguments, environment, out, err)
        if (arguments.group, arguments.command) == ("gateway", "serve"):
            return _serve(environment, err)
        if (arguments.group, arguments.command) == ("storage", "check"):
            return _storage_check(arguments, out, err)
        connection = _with_gateway_address_from_env_file(environment)
        settings = ServerConfig.from_environment(connection)
        arguments.work = Path(connection["KHAI_WORK_DIR"])
        client = (client_factory or _default_client)(settings)
        arguments.environment, arguments.gateway = environment, settings.base_url
        try:
            if arguments.group == "telemetry":
                return telemetry_cli.run(client, arguments, out, err)
            if arguments.group == "worker":
                return worker_cli.run(client, arguments, out, err)
            return _COMMANDS[(arguments.group, arguments.command)](
                client, arguments, out, err
            )
        finally:
            client.close()
    except (GatewayError, KhaiError) as error:
        print(f"error [{error.code}]: {error.message}", file=err)
        return 1
    except ModuleNotFoundError as error:
        if error.name not in _RUNTIME_MODULES:
            raise
        print(
            f"error [missing_dependency]: {error.name} is missing; reinstall khai[apps] to restore its dependencies",
            file=err,
        )
        return 1


def _with_gateway_address_from_env_file(
    environment: Mapping[str, str],
) -> Mapping[str, str]:
    """Find the listening gateway in this workspace, including while a new port is pending.

    Before its first startup, use the launcher address. The running gateway publishes its port
    so clients also work with a stale launcher environment after a restart.
    """
    dotenv = load_settings_file(environment)
    work_dir = environment.get("KHAI_WORK_DIR") or dotenv.get("KHAI_WORK_DIR", "")
    directory = workspace_directory({**environment, "KHAI_WORK_DIR": work_dir})
    active = directory / ".gateway-address.env"
    try:
        address = load_dotenv_file(active) if active.is_file() else {}
    except (OSError, KhaiError):  # a workspace this account cannot read: the launcher address
        address = {}
    return {
        **{k: v for k, v in dotenv.items() if k in _CLIENT_ENV_FILE_NAMES},
        **environment,
        "KHAI_WORK_DIR": str(directory),
        **{k: v for k, v in address.items() if k in _CLIENT_ENV_FILE_NAMES},
    }


def _watch_seconds(environment: Mapping[str, str]) -> float:
    """The live-update interval; only an interactive terminal is watched."""
    text = environment.get("KHAI_CHAT_WATCH_SECONDS")
    try:
        seconds = DEFAULT_WATCH_SECONDS if text is None else float(text)
    except ValueError:
        raise GatewayError("invalid_config", "KHAI_CHAT_WATCH_SECONDS must be a number of seconds") from None
    return max(seconds, 0.0) if sys.stdin.isatty() else 0.0


def _default_client(settings: ServerConfig) -> GatewayClient:
    return GatewayClient(settings.base_url)


def _check_cpu_gateway() -> None:
    """Reject accidental host launches even if the deployment variable was copied.

    The trusted launcher checks the OpenShell policy. These local checks verify the
    process restrictions and account of the KHAI gateway image, not remote attestation.
    """
    try:
        import pwd

        status = dict(
            line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line
        )
        uid = os.geteuid()
        if (
            uid != 0 and pwd.getpwuid(uid).pw_name == "sandbox"
            and int(status["NoNewPrivs"]) == 1 and int(status["Seccomp"]) == 2
            and int(status["CapEff"], 16) == 0
        ):
            return
    except (ImportError, OSError, ValueError, KeyError):
        pass
    raise ValidationError(
        "unconfined_cpu_gateway", "Start the OpenShell gateway with the KHAI sandbox launcher"
    )


def _serve(environment: Mapping[str, str], err: TextIO) -> int:
    import uvicorn

    from khai.apps.bootstrap.factory import ApplicationFactory
    from khai.apps.bootstrap.logs import configure_logging
    from khai.apps.gateway.app import create_app
    from khai.apps.gateway.service import SessionService

    from khai.apps.gateway.configuration import GatewayConfiguration

    dotenv = load_settings_file(environment)
    startup = {**dotenv, **environment}
    store = WorkspaceConfig(workspace_directory(startup))
    credential_file = startup.get("KHAI_MODEL_CREDENTIALS_FILE")
    if credential_file and (not store.path.exists() or Path(credential_file).is_file()):
        names = {startup.get("KHAI_LLM_API_KEY_ENV") or "KHAI_LLM_API_KEY",
                 "KHAI_DEFT_API_KEY", "KHAI_VLM_API_KEY", "HF_TOKEN", "NGC_API_KEY"}
        for name, value in load_dotenv_file(Path(credential_file)).items():
            if name in names:
                startup[name] = environment.get(name) or value
    def effective(values):
        settings = {**startup, **values, "KHAI_LLM_API_KEY_ENV": "KHAI_LLM_API_KEY"}
        for name in RETIRED | {"KHAI_VLM_MODEL", "KHAI_VLM_BASE_URL", "KHAI_VLM_API_KEY"}:
            settings.pop(name, None)
        return settings

    def validate(values):
        nonlocal config
        settings = effective(values)
        requested = startup.get("KHAI_WORKER_TRANSPORT")
        if requested is not None and requested.strip().lower() != settings["KHAI_WORKER_TRANSPORT"].strip().lower():
            raise ValidationError("invalid_config", "KHAI_WORKER_TRANSPORT differs from the existing config.yaml")
        if settings.get("KHAI_DEPLOY_MODE") == "openshell":
            settings["KHAI_WORKER_LISTENER_ADDRESS"] = "0.0.0.0"
        config = AppConfig.from_environment(settings)
        if config.execution.unified:
            from khai.apps.bootstrap.host_inputs import check_session_workspace

            _check_cpu_gateway()
            check_session_workspace(store.path.parent)
            config.execution.check_workspace(store.path.parent, training=config.cv is not None)
        elif config.execution.cpu or config.execution.gpu or config.execution.targets:
            _check_cpu_gateway()
            root = config.execution.gpu_root or config.execution.target_root
            if root is not None and (root == store.path.parent or not root.is_relative_to(store.path.parent)):
                purpose = "target" if config.execution.targets else "GPU script"
                raise ValidationError("invalid_config", f"Choose a {purpose} directory inside KHAI_WORK_DIR")
            if root is not None or (config.execution.cpu and config.execution.cpu.workspace == "session"):
                from khai.apps.bootstrap.host_inputs import check_session_workspace

                check_session_workspace(store.path.parent)

    config = None
    persisted = store.migrate(startup, dotenv, validate=validate)
    settings = effective(persisted)
    if credential_file and Path(credential_file) == store.path.with_name(".gateway-bootstrap.env"):
        Path(credential_file).unlink(missing_ok=True)
    if environment is os.environ:
        os.environ.update({key: settings[key] for key in dotenv.keys() | persisted.keys() if key in settings})
    live = GatewayConfiguration(store, settings)
    configure_logging(config.logging)
    print(f"info: loaded settings from {store.path}", file=err)
    if config.llm is None or config.llm.deft is None:
        print("info: use /model in the KHAI CLI to configure harness or DEFT inference", file=err)
    if config.worker_listener is not None:
        listener = config.worker_listener
        # Port 0 is resolved by the bind, so only the startup log can name the real one.
        port = (
            str(listener.port) if listener.port else "<free port, see the startup log>"
        )
        policy = config.execution
        channel = policy.unified or policy.targets or policy.cpu or policy.gpu
        access = (
            "uses plaintext WebSockets for enrolled OpenShell workers on a trusted network only. "
            "Worker identities are unauthenticated and traffic is unencrypted"
            if channel and channel.trusted_ws else
            "requires mutual TLS and the workers enrolled in workers.json"
            if config.execution.unified is not None else
            "requires mutual TLS and the enrolled OpenShell CPU worker certificate"
            if config.execution.cpu is not None else
            "requires mutual TLS and the enrolled OpenShell GPU worker certificate and inventory"
            if config.execution.gpu is not None else
            "requires mutual TLS and the enrolled OpenShell target worker certificates and inventories"
            if config.execution.targets is not None else
            ("the channel is encrypted" if listener.certificate else "the channel is not encrypted")
            + ". Every machine that reaches this port can register as a worker and gets Jobs with their "
            "credentials: use it on a trusted network only, or set KHAI_WORKER_LISTENER_ENABLED=false"
        )
        print(f"info: worker listener on {listener.host}:{port}; {access}", file=err)
    application = asyncio.run(ApplicationFactory(config, live).open())
    try:
        env_file = Path(environment.get("KHAI_ENV_FILE", ".env"))
        private_files = [env_file] if env_file.is_file() else []
        if credential_file:
            private_files.append(Path(credential_file))
        app = create_app(
            SessionService(
                application.sessions, inputs=application.host_inputs(store.path.parent, *private_files),
            ),
            application.chat,
            application.plans,
            close_resources=application.close_resources,
            worker_listener=application.worker_listener,
            targets=getattr(application, "targets", None),
            gpu_smoke=application.gpu_smoke,
            storage_endpoints=application.storage_endpoints,
            cv_compute=application.cv_compute,
            telemetry=application.telemetry_store,
            telemetry_scope=config.scope,
            configuration=live,
            health=getattr(application, "health", None),
        )
        # uvicorn uses the application logging handlers.
        uvicorn.run(
            app,
            host=config.server.host,
            port=config.server.port,
            log_config=None,
            log_level=None,
        )
    finally:
        asyncio.run(application.close_resources())
    return 0


def _storage_controller():
    from khai.integrations.storage.s3 import S3StorageController

    return S3StorageController()


def _storage_check(arguments: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    from khai.apps.config.storage import s3_config
    from khai.apps.host.storage_check import run_storage_check

    config = s3_config(_s3_values(arguments))
    print(f"info: checking storage {config.describe()}", file=err)
    result = asyncio.run(run_storage_check(_storage_controller(), config))
    print(
        f"ok: uploaded and downloaded {result.size_bytes} bytes at {result.key}",
        file=out,
    )
    return 0


def _resolve_session_id(client: GatewayClient, text: str) -> str:
    """Accept a full session ID or a unique prefix of one."""
    matches: list[str] = []
    cursor = None
    while True:
        page = client.list_sessions(limit=_LIST_PAGE_SIZE, cursor=cursor)
        for item in page["sessions"]:
            if item["session_id"] == text:
                return text
            if item["session_id"].startswith(text):
                matches.append(item["session_id"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if not matches:
        raise GatewayError("session_not_found", f"No session matches '{text}'")
    if len(matches) > 1:
        raise GatewayError(
            "ambiguous_session",
            f"'{text}' matches {len(matches)} sessions; use more characters",
        )
    return matches[0]


def _session_new(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    if not arguments.gpu_worker and (arguments.gpu_device is not None or arguments.gpu_seconds is not None):
        raise GatewayError("invalid_gpu_grant", "Select --gpu-worker before setting a GPU device or budget")
    gpu = None
    if arguments.gpu_worker is not None:
        from khai.apps.bootstrap.host_inputs import GpuGrant

        gpu = GpuGrant(arguments.gpu_worker, arguments.gpu_device if arguments.gpu_device is not None else 0,
                       arguments.gpu_seconds if arguments.gpu_seconds is not None else 600)
    if arguments.snapshot:
        from khai.apps.bootstrap.host_inputs import request_snapshot

        if arguments.read_only:
            raise GatewayError("invalid_host_inputs", "Use --snapshot separately from --read-only.")
        with request_snapshot(
            arguments.work, tuple(arguments.snapshot), gpu=gpu, report=lambda message: print(message, file=err),
        ) as token:
            print("Snapshots go only to the CPU worker. Tool results go to the configured model.", file=err)
            session = client.create_session(
                input_grant=token, snapshot=True,
                **({"gpu_worker": gpu.worker, "gpu_device": gpu.device} if gpu else {}),
            )
    elif arguments.read_only or gpu:
        from khai.apps.bootstrap.host_inputs import request_inputs

        with request_inputs(arguments.work, tuple(arguments.read_only), gpu) as token:
            if gpu:
                session = client.create_session(
                    input_grant=token, gpu_worker=gpu.worker, gpu_device=gpu.device, has_inputs=bool(arguments.read_only),
                )
            else:
                session = client.create_session(input_grant=token)
    else:
        session = client.create_session()
    session_id = session["session_id"]
    print(session_id, file=out)
    if arguments.no_chat:
        return 0
    renderer = Renderer.for_streams(out, err, arguments.environment)
    if arguments.gpu_worker:
        renderer.info(_gpu_notice(session["pytorch"]))
    if arguments.read_only:
        renderer.info("Read-only host folders attached. Tool output is sent to the configured model.")
    return _chat_loop(client, session_id, arguments, renderer, [])


def _gpu_notice(gpu: Mapping[str, Any]) -> str:
    status = "available" if gpu["available"] else "unavailable"
    return (f"PyTorch {status} on {gpu['worker']} GPU {gpu['device']} ({gpu['gpu_name']}). "
            f"{gpu['seconds_remaining']} seconds remaining. Tool results go to the configured model.")


def _execution_list(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    inventory = client.environments()["pytorch"]
    if inventory is None:
        print("GPU scripts disabled. Configure a GPU root, a pinned image and a local worker listener.", file=out)
    else:
        print(json.dumps(inventory, indent=2), file=out)
        print("Devices are advertised by workers. A new GPU session verifies the image and CUDA.", file=out)
    return 0


def _session_artifacts(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session_id = _resolve_session_id(client, arguments.session_id)
    print(json.dumps(client.artifacts(session_id)["artifacts"], indent=2), file=out)
    return 0


def _session_provenance(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    remaining = arguments.limit
    if remaining is not None and remaining < 1:
        raise GatewayError("invalid_page_size", "--limit must be a positive integer")
    session_id = _resolve_session_id(client, arguments.session_id)
    records = []
    before = None
    seen = set()
    while remaining is None or remaining > 0:
        size = _LIST_PAGE_SIZE if remaining is None else min(remaining, _LIST_PAGE_SIZE)
        page = client.provenance(session_id, limit=size, before=before)
        records.extend(page["records"])
        if remaining is not None:
            remaining -= len(page["records"])
        before = page["next_before"]
        if before is None:
            break
        if before in seen:
            raise GatewayError("invalid_response", "The gateway repeated a script history cursor")
        seen.add(before)
    print(json.dumps(records, indent=2), file=out)
    return 0


def _session_diff(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    if out.isatty():
        raise GatewayError("redirect_required", "Patch text can contain controls. Redirect stdout to a file.")
    session_id = _resolve_session_id(client, arguments.session_id)
    patch = client.workspace_diff(session_id, arguments.record_id)
    # Bypass locale encodings and newline translation on real stdout.
    stream = getattr(out, "buffer", out)
    data = patch if stream is out else patch.encode("utf-8")
    try:
        if stream.write(data) != len(data):
            raise OSError("Incomplete patch write")
        stream.flush()
    except (OSError, ValueError):
        raise GatewayError(
            "patch_write_failed", "Could not write the complete patch. Discard any partial output."
        ) from None
    return 0


def _session_apply(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    from khai.apps.cli.project_review import apply_project

    # Recovery must work even after the gateway stops or the session is deleted.
    session_id = arguments.session_id
    if not (arguments.status or arguments.recover):
        session_id = _resolve_session_id(client, session_id)
    return apply_project(client, arguments, session_id, out, err)


def _session_cancel(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session_id = _resolve_session_id(client, arguments.session_id)
    client.cancel_script(session_id)
    print(f"GPU command stopped for {session_id}. GPU access revoked.", file=out)
    return 0


def _session_list(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    cursor = None
    while True:
        page = client.list_sessions(limit=_LIST_PAGE_SIZE, cursor=cursor)
        for item in page["sessions"]:
            print(f"{item['session_id']}  updated {item['updated_at']}", file=out)
        cursor = page["next_cursor"]
        if cursor is None:
            return 0


def _input_notice(session: Mapping[str, Any]) -> str:
    if session.get("input_kind") == "snapshot":
        return "Read-only project snapshots attached. Later host edits are excluded."
    return "Read-only host folders attached."


def _session_show(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session = client.get_session(_resolve_session_id(client, arguments.session_id))
    print(f"session {session['session_id']}  user {session['user_id']}", file=out)
    print(f"created {session['created_at']}  updated {session['updated_at']}", file=out)
    print(f"messages: {session['message_count']}", file=out)
    if session.get("read_only_inputs"):
        print(_input_notice(session), file=out)
    if session.get("pytorch"):
        print(json.dumps(session["pytorch"], indent=2), file=out)
    return 0


def _session_resume(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session_id = _resolve_session_id(client, arguments.session_id)
    renderer = Renderer.for_streams(out, err, arguments.environment)
    if arguments.no_chat:
        print(f"session {session_id}", file=out)  # the chat's banner names it otherwise
    else:
        session = client.get_session(session_id)
        if session.get("read_only_inputs"):
            renderer.info(_input_notice(session) + " Tool output is sent to the configured model.")
        if session.get("pytorch"):
            renderer.info(_gpu_notice(session["pytorch"]))
    messages = client.list_messages(session_id)["messages"]
    renderer.history(messages)
    return 0 if arguments.no_chat else _chat_loop(client, session_id, arguments, renderer, messages)


class ChatView:
    """What the open chat has shown: every message id it printed.

    A message stored by someone else (the plan scheduler's updates and khai's answers to them) is
    printed exactly once.
    """

    def __init__(
        self, client: GatewayClient, session_id: str, renderer: Renderer, shown: list[Mapping[str, Any]],
        *, show_commands: bool = False,
    ) -> None:
        self.client, self.session_id, self.renderer = client, session_id, renderer
        self.show_commands = show_commands
        self.shown = {message["message_id"] for message in shown}
        self.progress = renderer.color  # the live status is shown on a terminal only

    def fetch(self) -> list[Mapping[str, Any]]:
        """The session's stored messages, oldest first."""
        return self.client.list_messages(self.session_id)["messages"]

    def show(self, messages: list[Mapping[str, Any]], until: str | None = None, at_prompt: bool = False) -> None:
        """Print the ``messages`` not shown yet.

        With ``until``, everything up to that message counts as shown (the user's own turn,
        printed from its stream). With ``at_prompt`` (the watcher), they are printed above the open
        prompt, which is shown again; while no prompt is open nothing is printed or marked shown,
        so the next check prints them.
        """
        ids = [message["message_id"] for message in messages]
        with self.renderer.lock:
            if at_prompt and not self.renderer.prompt_open:
                return
            if until in ids:
                self.shown.update(ids[: ids.index(until) + 1])
            new = [message for message in messages if message["message_id"] not in self.shown]
            if not new:
                return
            self.shown.update(message["message_id"] for message in new)
            if at_prompt:
                self.renderer.clear_line()
            self.renderer.history(new)
            if at_prompt:
                self.renderer.redraw_prompt()

    def watch(self, seconds: float, stop: threading.Event) -> None:
        """Print what arrives while the user is at the prompt, and keep the session's plans' live
        status above it, every ``seconds``.

        A failed check is skipped (the gateway may be restarting) and tried again.
        """
        self.update_progress()
        while not stop.wait(seconds):
            self.update_progress()
            try:
                messages = self.fetch()
            except GatewayError:
                continue
            self.show(messages, at_prompt=True)

    def update_progress(self) -> None:
        """Show the live progress of the session's plans (``GatewayClient.plan_progress``) above the
        prompt. A gateway without it (404) is not asked again; any other failure keeps the last one."""
        if not self.progress:
            return
        try:
            plans = self.client.plan_progress(self.session_id)["plans"]
        except GatewayError as error:
            if error.status == 404:
                self.progress = False
            return
        self.renderer.set_live(plans)


def _chat_loop(
    client: GatewayClient,
    session_id: str,
    arguments: argparse.Namespace,
    renderer: Renderer,
    shown: list[Mapping[str, Any]],
) -> int:
    """Read messages from the terminal and print each reply as the gateway streams it.

    The plan updates that arrive while the user is at the prompt are printed too.
    """
    watch_seconds = _watch_seconds(arguments.environment)
    view = ChatView(client, session_id, renderer, shown, show_commands=arguments.show_commands)
    renderer.banner(session_id, arguments.gateway)
    if view.show_commands:
        renderer.info("Command previews are on. Scripts and output may contain private data.")
    from khai.apps.cli.configuration import show_registry_status

    show_registry_status(client, renderer)
    stop = threading.Event()
    if watch_seconds > 0:
        threading.Thread(target=view.watch, args=(watch_seconds, stop), name="khai-cli-watch", daemon=True).start()
        if renderer.color:
            threading.Thread(target=renderer.animate, args=(stop,), name="khai-cli-live", daemon=True).start()
    try:
        return _read_and_send(view, renderer, arguments.work)
    finally:
        stop.set()


def _read_and_send(view: ChatView, renderer: Renderer, work: Path) -> int:
    """Read lines until the user leaves (``/exit``, ``/quit``, Ctrl-D or Ctrl-C); answer the chat
    commands and send anything else as a turn.
    """
    from khai.apps.cli.path_consent import PathConsent

    consent = PathConsent(view.client, view.session_id, work, renderer)
    while True:
        try:
            text = renderer.read_line().strip()
        except (EOFError, KeyboardInterrupt):
            print(file=renderer.out)
            return 0
        if text in ("/exit", "/quit"):
            return 0
        if text == "/help":
            renderer.info(_HELP)
        elif text.split(" ", 1)[0] == "/effort":
            from khai.apps.cli.configuration import configure_effort

            try:
                configure_effort(text.split(" ", 1)[1].strip() if " " in text else "", view.client, renderer)
            except (GatewayError, KhaiError) as error:
                renderer.info(f"{error.code}: {error.message}")
            except (EOFError, KeyboardInterrupt):
                renderer.info("Configuration cancelled.")
        elif text.split(" ", 1)[0] in ("/model", "/hugging_face", "/ngc_api", "/system"):
            from khai.apps.cli.configuration import configure

            if " " in text:
                renderer.info("Enter the command alone, then use the prompts.")
                continue
            try:
                configure(text, view.client, renderer)
            except (GatewayError, KhaiError) as error:
                renderer.info(f"{error.code}: {error.message}")
            except (EOFError, KeyboardInterrupt):
                renderer.info("Configuration cancelled.")
        elif text == "/history":
            renderer.history(view.fetch())
        elif text:
            try:
                text = consent.prepare(text)
            except (GatewayError, KhaiError) as error:
                renderer.error(error.code, error.message)
                if error.code in _FATAL_CHAT_ERRORS:
                    return 1
                renderer.info("Message not sent. Earlier attachments remain available.")
                continue
            except (EOFError, KeyboardInterrupt):
                renderer.info("Message cancelled. Earlier attachments remain available.")
                continue
            if text is None:
                continue
            code = _send(view, renderer, text)
            if code is not None:
                return code


def _send(view: ChatView, renderer: Renderer, text: str) -> int | None:
    """One turn; a fatal error returns the exit code, anything else lets the chat continue."""
    last_id = None
    tracing = False
    saw_command = False
    try:
        with Waiting(renderer) as waiting:
            events = view.client.chat_stream(view.session_id, text, show_commands=view.show_commands)
            for name, data in events:
                if name == "accepted" and view.show_commands:
                    tracing = data.get("show_commands") is True
                    if not tracing:
                        renderer.info("This gateway does not support command previews. Check its version.")
                elif name == "tool":
                    if tracing:
                        renderer.tool(data["tool"], data["summary"])
                    else:
                        waiting.activity(data["tool"])
                elif name == "command" and tracing:
                    saw_command = True
                    if data.get("environment") == "pytorch":
                        renderer.info("Running on the approved PyTorch worker")
                    renderer.command(data["script"])
                elif name == "command_progress" and tracing:
                    renderer.command_progress(data)
                elif name == "command_result" and tracing:
                    renderer.command_result(data)
                elif name == "message":
                    waiting.stop()
                    if tracing and not saw_command:
                        renderer.info("No command preview this turn.")
                    renderer.message("assistant", data["content"])
                elif name == "error":
                    waiting.stop()
                    renderer.error(data["error"]["code"], data["error"]["message"])
                last_id = data.get("message_id", last_id)
        messages = view.fetch()
        # What arrived after the reply is printed too; without a reply id, everything so far is
        # this turn.
        view.show(messages, until=last_id or (messages[-1]["message_id"] if messages else None))
    except GatewayError as error:
        renderer.error(error.code, error.message)
        if error.code in _FATAL_CHAT_ERRORS:
            return 1
    return None


def _session_detach(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session_id = _resolve_session_id(client, arguments.session_id)
    prompt = f"Revoke GPU and folder access and discard CPU snapshots and attached scratch files for {session_id}? [y/N] "
    if not arguments.yes and not _confirmed(prompt):
        print("cancelled", file=out)
        return 1
    client.detach_inputs(session_id)
    print(f"No host folders or snapshots attached to {session_id}. GPU access off. Chat and exports retained.", file=out)
    return 0


def _session_delete(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    session_id = _resolve_session_id(client, arguments.session_id)
    if not arguments.yes and not _confirmed(f"Delete session {session_id}? [y/N] "):
        print("cancelled", file=out)
        return 1
    client.delete_session(session_id)
    print(f"deleted {session_id}", file=out)
    return 0


def _confirmed(prompt: str) -> bool:
    """Ask on the terminal; no terminal means no confirmation (use --yes instead)."""
    try:
        return input(prompt).strip().lower() == "y"
    except EOFError:
        return False


def _smoke_test_gpu(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    """Stream the gateway's GPU smoke test; Ctrl-C closes the stream, which cancels the run."""
    s3 = _s3_values(arguments)
    given = [field for field in REQUIRED_S3_FIELDS if s3[field]]
    if given and len(given) < len(REQUIRED_S3_FIELDS):
        print("error: give --s3-endpoint, --s3-bucket and both --s3-* keys together, or none", file=err)
        return _EXIT_USAGE
    if given:
        print(
            f"info: the gateway keeps the credentials for {arguments.endpoint_url} in memory and signs "
            "a presigned URL for the worker's download; the worker never receives them",
            file=err,
        )
    events = client.gpu_smoke_stream(
        {
            "model_uri": arguments.model_uri,
            "worker_id": arguments.worker_id,
            "wait_seconds": arguments.wait_seconds,
            "s3": s3 if given else None,
        }
    )
    status = None
    try:
        for name, data in events:
            if name == "step":
                print(data["message"], file=out)
            elif name == "result":
                sharing = _SMOKE_SHARING.get(data["sharing"], "gets its files")
                print(
                    f"passed: worker {data['worker_id']} {sharing} ({data['sharing']}); "
                    f"the containers of {', '.join(data['images'])} see {', '.join(data['model_files'])}; "
                    f"the GPU image is at {data['fractal_path']} ({data['fractal_bytes']} bytes, SHA-256 "
                    f"{data['fractal_sha256']})",
                    file=out,
                )
            elif name == "error":
                error = data["error"]
                print(f"error [{error['code']}]: {error['message']}", file=err)
            elif name == "done":
                status = data.get("status")
    except KeyboardInterrupt:
        events.close()
        print("cancelled: the gateway stops the run and cancels its containers", file=err)
        return _EXIT_INTERRUPTED
    return 0 if status == "passed" else 1


def _storage_endpoint(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    return _ENDPOINT_COMMANDS[arguments.endpoint_command](client, arguments, out, err)


def _endpoint_add(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    added = client.put_storage_endpoint(
        {
            "endpoint_url": arguments.endpoint_url,
            "access_key_id": arguments.access_key_id,
            "secret_access_key": arguments.secret_access_key,
            "region": arguments.region,
            "default": arguments.default,
        }
    )["endpoint"]
    print(f"added {_endpoint_line(added)}", file=out)
    return 0


def _endpoint_list(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    endpoints = client.list_storage_endpoints()["endpoints"]
    if not endpoints:
        print("no S3 endpoints; add one with `khai storage endpoint add`", file=err)
    for endpoint in endpoints:
        print(_endpoint_line(endpoint), file=out)
    return 0


def _endpoint_remove(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    client.remove_storage_endpoint(arguments.endpoint_url)
    print(f"removed {arguments.endpoint_url}", file=out)
    return 0


def _endpoint_line(endpoint: Mapping[str, Any]) -> str:
    default = "  default" if endpoint["default"] else ""
    return f"{endpoint['endpoint_url']}  region {endpoint['region']}  key {endpoint['access_key_id']}{default}"


_ENDPOINT_COMMANDS = {
    "add": _endpoint_add,
    "list": _endpoint_list,
    "remove": _endpoint_remove,
}


def _plan_list(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    client.list_plans(_resolve_session_id(client, arguments.session_id))
    return 0


def _plan_queue(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    """The session's plans as the chat's live view shows them, once: running plans with their step,
    queued plans with their place in the queue of every session's plans and their estimated wait."""
    plans = client.plan_progress(_resolve_session_id(client, arguments.session_id))["plans"]
    if not plans:
        print("No plan of this session is running or queued.", file=out)
    for line in live_lines(plans, frame="*", dot="-"):
        print(line, file=out)
    return 0


def _plan_show(
    client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO
) -> int:
    client.get_plan(
        _resolve_session_id(client, arguments.session_id), arguments.plan_id
    )
    return 0


_COMMANDS: dict[
    tuple[str, str], Callable[[GatewayClient, argparse.Namespace, TextIO, TextIO], int]
] = {
    ("session", "new"): _session_new,
    ("session", "list"): _session_list,
    ("session", "show"): _session_show,
    ("session", "resume"): _session_resume,
    ("session", "detach"): _session_detach,
    ("session", "cancel"): _session_cancel,
    ("session", "artifacts"): _session_artifacts,
    ("session", "provenance"): _session_provenance,
    ("session", "diff"): _session_diff,
    ("session", "apply"): _session_apply,
    ("execution", "list"): _execution_list,
    ("session", "delete"): _session_delete,
    ("plan", "list"): _plan_list,
    ("plan", "show"): _plan_show,
    ("plan", "queue"): _plan_queue,
    ("smoke-test", "gpu"): _smoke_test_gpu,
    ("storage", "endpoint"): _storage_endpoint,
}


if __name__ == "__main__":
    raise SystemExit(main())
