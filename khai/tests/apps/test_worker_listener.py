# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker listener: configuration, composition, app lifecycle and `gateway serve` wiring."""

import asyncio
import dataclasses
import io
import socket
import unittest
from pathlib import Path
from unittest import mock

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.logins import SharedToken, WorkerKeys
from khai.integrations.compute.tls import HostCertificate, HostTls
from khai.integrations.llm.discovery import DiscoveredModelLimits

from khai.harness.agents.tool_support import KhaiCvToolSettings

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.config.cv import BUILTIN_CV_CONFIG
from khai.apps.config.gpu_smoke import GpuSmokeConfig
from khai.apps.config.llm import DeftModelSettings, LLMSettings
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from apps_support import TemporaryDirectoryMixin, make_config
from channel_support import certificate, running, until

AGENT = {}
TOKEN_FILE = Path("/unused/worker-token")


def listener_config(folder: Path, host: str = "127.0.0.1", port: int = 0) -> WorkerListenerConfig:
    """A listener whose login token is in ``folder``."""
    return WorkerListenerConfig(token_file=folder / "worker-token", host=host, port=port)


def routable_ipv4_address() -> str | None:
    """An IPv4 address of this host that is not loopback, or None when it has none.

    A remote worker reaches the listener through such an address, so it is what the wildcard
    bind has to accept. No packet is sent: a datagram socket only resolves the local route.
    """
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))  # TEST-NET-1, reserved and never routed.
        address = probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()
    return None if address.startswith("127.") else address


class WorkerListenerConfigTests(unittest.TestCase):
    def test_defaults_listen_on_every_interface_at_port_2333(self):
        config = WorkerListenerConfig(token_file=TOKEN_FILE)
        self.assertEqual((config.host, config.port), ("0.0.0.0", 2333))
        self.assertEqual(WorkerListenerConfig.from_environment({"KHAI_WORK_DIR": "/unused"}), config)

    def test_the_login_token_is_in_the_working_folder(self):
        for environment, folder in (
            ({"KHAI_WORK_DIR": "/srv/khai", "HOME": "/home/me"}, "/srv/khai"),
            ({"HOME": "/home/me"}, "/home/me/.khai/working_directory"),
            ({"KHAI_WORK_DIR": "", "HOME": "/home/me"}, "/home/me/.khai/working_directory"),
        ):
            with self.subTest(environment=environment):
                config = WorkerListenerConfig.from_environment(environment)
                self.assertEqual(config.token_file, Path(folder) / "worker-token")

    def test_a_certificate_makes_the_channel_encrypted(self):
        for given, folder in (("channel", Path("/srv/khai")), ("/etc/khai/channel", Path("/etc/khai"))):
            with self.subTest(given=given):
                config = WorkerListenerConfig.from_environment(
                    {
                        "KHAI_WORK_DIR": "/srv/khai",
                        "KHAI_WORKER_LISTENER_CERTIFICATE": f"{given}.pem",
                        "KHAI_WORKER_LISTENER_KEY": f" {given}.key ",
                    }
                )
                self.assertEqual(
                    config.certificate,
                    HostCertificate(certificate=folder / "channel.pem", key=folder / "channel.key"),
                )
                self.assertEqual(config.keys_file, Path("/srv/khai/worker-keys.json"))

    def test_empty_settings_mean_no_certificate_and_one_of_the_two_is_an_error(self):
        names = ("KHAI_WORKER_LISTENER_CERTIFICATE", "KHAI_WORKER_LISTENER_KEY")
        for empty in ("", "  "):
            environment = dict.fromkeys(names, empty)
            self.assertIsNone(WorkerListenerConfig.from_environment(environment).certificate)
            for name in names:
                with self.subTest(empty=empty, given=name), self.assertRaises(ValidationError) as caught:
                    WorkerListenerConfig.from_environment({**environment, name: "channel.pem"})
                self.assertEqual(caught.exception.code, "invalid_config")

    def test_a_listener_without_a_login_token_cannot_be_configured(self):
        with self.assertRaises(TypeError):
            WorkerListenerConfig()
        for value in (None, "/srv/khai/worker-token"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                WorkerListenerConfig(token_file=value)

    def test_environment_overrides_address_and_port(self):
        config = WorkerListenerConfig.from_environment(
            {"KHAI_WORKER_LISTENER_ADDRESS": "10.1.2.3", "KHAI_WORKER_LISTENER_PORT": "9000"}
        )
        self.assertEqual((config.host, config.port), ("10.1.2.3", 9000))
        self.assertEqual(
            WorkerListenerConfig.from_environment({"KHAI_WORKER_LISTENER_ADDRESS": "::"}).host, "::"
        )

    def test_the_listener_can_be_disabled(self):
        for value in ("false", "FALSE", " 0 ", "no", "off"):
            with self.subTest(value=value):
                self.assertIsNone(
                    WorkerListenerConfig.from_environment({"KHAI_WORKER_LISTENER_ENABLED": value})
                )
        for value in ("true", "1", "yes", "on"):
            with self.subTest(value=value):
                self.assertIsNotNone(
                    WorkerListenerConfig.from_environment({"KHAI_WORKER_LISTENER_ENABLED": value})
                )

    def test_invalid_settings_are_rejected_before_anything_starts(self):
        for name, value in (
            ("KHAI_WORKER_LISTENER_ENABLED", "maybe"),
            ("KHAI_WORKER_LISTENER_ADDRESS", "example.com"),
            ("KHAI_WORKER_LISTENER_ADDRESS", "localhost"),
            ("KHAI_WORKER_LISTENER_ADDRESS", "224.0.0.1"),
            ("KHAI_WORKER_LISTENER_ADDRESS", ""),
            ("KHAI_WORKER_LISTENER_PORT", "abc"),
            ("KHAI_WORKER_LISTENER_PORT", "-1"),
            ("KHAI_WORKER_LISTENER_PORT", "65536"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValidationError) as caught:
                WorkerListenerConfig.from_environment({name: value})
            self.assertEqual(caught.exception.code, "invalid_config")

    def test_app_config_enables_the_listener_only_through_the_environment(self):
        enabled = AppConfig.from_environment({**AGENT, "KHAI_WORK_DIR": "/unused"}).worker_listener
        self.assertEqual(enabled, WorkerListenerConfig(token_file=TOKEN_FILE))
        disabled = {**AGENT, "KHAI_WORKER_LISTENER_ENABLED": "false"}
        self.assertIsNone(AppConfig.from_environment(disabled).worker_listener)
        self.assertIsNone(make_config(Path("/unused")).worker_listener)

    def test_app_config_rejects_an_untyped_listener(self):
        base = AppConfig.from_environment(AGENT)
        with self.assertRaises(ValidationError):
            AppConfig(scope=base.scope, gateway_agent=base.gateway_agent, worker_listener="0.0.0.0:2333")


class WorkerListenerCompositionTests(TemporaryDirectoryMixin, unittest.TestCase):
    def compose(self, config):
        config = dataclasses.replace(make_config(self.directory), worker_listener=config)
        return asyncio.run(ApplicationFactory(config).open())

    def test_the_first_start_makes_the_login_token_and_later_ones_keep_it(self):
        settings = listener_config(self.directory / "work")
        self.compose(settings)
        token = settings.token_file.read_text()
        self.assertGreaterEqual(len(token.strip()), 32)
        self.assertEqual(settings.token_file.stat().st_mode & 0o777, 0o600)
        self.assertIsNotNone(self.compose(settings).worker_listener.logins.login(token.strip()))
        self.assertEqual(settings.token_file.read_text(), token)

    def encrypted(self) -> WorkerListenerConfig:
        """A listener with a certificate, in the working folder of this test."""
        made = certificate(self.directory / "made", "127.0.0.1")
        return dataclasses.replace(listener_config(self.directory), certificate=made)

    def test_with_a_certificate_each_worker_needs_a_key_of_its_own(self):
        settings = self.encrypted()
        key = WorkerKeys(settings.keys_file).add("worker-1")
        listener = self.compose(settings).worker_listener
        self.assertEqual(listener.certificate, settings.certificate)
        self.assertIsInstance(listener.logins, WorkerKeys)
        listener.logins.load()
        self.assertEqual(listener.logins.login(key).worker_id, "worker-1")
        self.assertFalse(settings.token_file.exists())

    def test_without_a_certificate_the_channel_stays_plain(self):
        listener = self.compose(listener_config(self.directory)).worker_listener
        self.assertIsNone(listener.certificate)
        self.assertIsInstance(listener.logins, SharedToken)

    def test_the_log_says_when_no_worker_has_a_key_yet(self):
        settings = self.encrypted()
        with self.assertLogs("khai.apps.bootstrap.factory", "WARNING") as logs:
            self.compose(settings)
        self.assertIn("khai worker add <worker ID>", logs.output[0])
        WorkerKeys(settings.keys_file).add("worker-1")
        with self.assertNoLogs("khai.apps.bootstrap.factory", "WARNING"):
            self.compose(settings)

    def test_a_certificate_or_a_key_file_that_cannot_be_used_stops_the_start(self):
        settings = self.encrypted()
        missing = dataclasses.replace(settings.certificate, key=self.directory / "none.key")
        with self.assertRaises(ProviderError) as caught:
            self.compose(dataclasses.replace(settings, certificate=missing))
        self.assertEqual(caught.exception.code, "worker_certificate_unavailable")
        settings.keys_file.write_text("damaged")
        with self.assertRaises(ValidationError) as caught:
            self.compose(settings)
        self.assertEqual(caught.exception.code, "invalid_worker_keys")

    def test_a_damaged_login_token_stops_the_start(self):
        settings = listener_config(self.directory)
        settings.token_file.write_text("no token")
        with self.assertRaises(ValidationError) as caught:
            self.compose(settings)
        self.assertEqual(caught.exception.code, "invalid_worker_token")
        self.assertIn(str(settings.token_file), caught.exception.info.message)

    def test_the_listener_is_built_with_open_enrollment_but_not_started(self):
        listener = self.compose(listener_config(self.directory, "0.0.0.0", 2333)).worker_listener
        self.assertIsInstance(listener, HostWorkerListener)
        self.assertTrue(listener.open_enrollment)
        self.assertEqual((listener.bind_host, listener.port), ("0.0.0.0", 2333))
        self.assertFalse(listener.is_listening)
        self.assertIsNone(listener.bound_port)

    def test_the_listener_knows_the_jobs_of_the_plans_and_of_the_gpu_smoke_test(self):
        config = dataclasses.replace(
            make_config(self.directory),
            worker_listener=listener_config(self.directory),
            cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=self.directory),
            gpu_smoke=GpuSmokeConfig(state_dir=self.directory / "smoke"),
        )
        application = asyncio.run(ApplicationFactory(config).open())
        journals = (application.cv_compute.journals, application.gpu_smoke._journals)
        self.assertEqual(
            application.worker_listener.jobs.paths, tuple(folder / "jobs.sqlite" for folder in journals)
        )

    def test_no_listener_is_built_when_it_is_not_configured(self):
        self.assertIsNone(self.compose(None).worker_listener)

    def test_without_an_llm_the_listener_gives_workers_no_credential(self):
        listener = self.compose(listener_config(self.directory)).worker_listener
        self.assertEqual(listener.credentials, frozenset())

    def test_without_cv_tools_the_listener_gives_workers_no_credential_even_with_an_llm(self):
        llm = LLMSettings(
            model_name="vision-model",
            max_context_tokens=8000,
            max_output_tokens=256,
            base_url="https://llm.example/v1",
            api_key_env_var="KHAI_TEST_LLM_KEY",
        )
        config = dataclasses.replace(
            make_config(self.directory),
            worker_listener=listener_config(self.directory),
            llm=llm,
        )
        application = asyncio.run(ApplicationFactory(config).open())
        self.assertEqual(application.worker_listener.credentials, frozenset())

    def test_the_worker_listener_never_serves_the_harness_credential(self):
        llm = LLMSettings(
            model_name="vision-model",
            max_context_tokens=8000,
            max_output_tokens=256,
            base_url="https://llm.example/v1",
            api_key_env_var="KHAI_TEST_LLM_KEY",
        )
        config = dataclasses.replace(
            make_config(self.directory),
            worker_listener=listener_config(self.directory),
            llm=llm,
            cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=self.directory),
        )
        with mock.patch.dict("os.environ", {"KHAI_TEST_LLM_KEY": "secret-value"}), mock.patch(
            # startup asks the endpoint for its limits; this test reaches no network
            "khai.integrations.llm.discovery.discover_model_limits",
            new_callable=mock.AsyncMock,
            return_value=DiscoveredModelLimits(),
        ):
            application = asyncio.run(ApplicationFactory(config).open())
        self.assertEqual(application.worker_listener.credentials, frozenset())
        self.assertEqual(application.config.cv.credentials, {})
        self.assertIsNone(application.config.cv.llm_endpoint)
        self.assertIsNone(application.config.cv.vlm_endpoint)
        self.assertIsNone(application.plans)
        self.assertFalse(application.config.cv.plans_enabled)

    def test_workers_receive_only_the_deft_credential_when_configured(self):
        for key_set in (True, False):
            with self.subTest(key_set=key_set):
                llm = LLMSettings(
                    model_name="chat-model",
                    max_context_tokens=8000,
                    max_output_tokens=256,
                    base_url="https://llm.example/v1",
                    api_key_env_var="KHAI_TEST_LLM_KEY",
                    deft=DeftModelSettings(
                        base_url="http://10.0.0.5:8000/v1", model="qwen3-vl", api_key_set=key_set, allow_http=True,
                    ),
                )
                config = dataclasses.replace(
                    make_config(self.directory),
                    worker_listener=listener_config(self.directory),
                    llm=llm,
                    cv=KhaiCvToolSettings(config_path=BUILTIN_CV_CONFIG, work_dir=self.directory),
                )
                with mock.patch(
                    "khai.integrations.llm.discovery.discover_model_limits",
                    new_callable=mock.AsyncMock,
                    return_value=DiscoveredModelLimits(),
                ):
                    application = asyncio.run(ApplicationFactory(config).open())
                served = {}
                if key_set:  # an empty key is never given out: its Jobs ask the endpoint without one
                    served["KHAI_DEFT_API_KEY"] = "http://10.0.0.5:8000/v1"
                self.assertEqual(application.worker_listener.credentials, frozenset(served))
                self.assertEqual(application.config.cv.credentials, served)
                self.assertEqual(
                    application.config.cv.vlm_endpoint,
                    {"model": "qwen3-vl", "base_url": "http://10.0.0.5:8000/v1", "api_key_env": "KHAI_DEFT_API_KEY"},
                )
                check = mock.AsyncMock()
                with mock.patch("khai.integrations.llm.discovery.check_responses_model", check):
                    application.config.cv.vlm_check("qwen3-vl", "http://10.0.0.5:8000/v1")
                (sent,), _ = check.call_args
                self.assertEqual(
                    (sent.base_url, sent.api_key_env_var, sent.allow_http),
                    ("http://10.0.0.5:8000/v1", "KHAI_DEFT_API_KEY" if key_set else None, True),
                )


class FakeListener:
    """Records lifecycle calls; start and close can each be made to fail."""

    bind_host, bound_port = "127.0.0.1", 1

    def __init__(self, close_failure=None, start_failure=None):
        self.events, self.close_failure, self.start_failure = [], close_failure, start_failure

    async def start(self):
        self.events.append("start")
        if self.start_failure is not None:
            raise self.start_failure

    async def close(self):
        self.events.append("close")
        if self.close_failure is not None:
            raise self.close_failure


class FakeChat:
    def __init__(self, events):
        self.events = events

    async def close(self):
        self.events.append("chat.close")


class FakePlans:
    def __init__(self, events):
        self.events = events

    def start(self, host, chat_loop):
        self.events.append("plans.start")

    def stop(self):
        self.events.append("plans.stop")


class WorkerListenerLifecycleTests(TemporaryDirectoryMixin, unittest.IsolatedAsyncioTestCase):
    async def compose(self, config):
        config = dataclasses.replace(make_config(self.directory), worker_listener=config)
        return await ApplicationFactory(config).open()

    async def test_only_a_worker_with_the_sites_token_registers(self):
        application = await self.compose(listener_config(self.directory))
        listener = application.worker_listener
        app = create_app(SessionService(application.sessions), application.chat, worker_listener=listener)
        stop = asyncio.Event()

        def worker(name, token):
            registration = WorkerRegistration(
                worker_id=name,
                instance_id="process-1",
                scope=AccessScope(user_id="someone", workspace_id="elsewhere"),
                target_id=name + "-host",
            )
            return WorkerConnection(
                registration, "127.0.0.1", listener.bound_port, dispatch=self.fail,
                reconnect_delay_seconds=0.01, token=token,
            )

        async with app.router.lifespan_context(app):
            strangers = [worker("no-token", None), worker("wrong-token", lambda: "x" * 43)]
            known = worker("known", (self.directory / "worker-token").read_text().strip)
            running = [asyncio.create_task(connection.run(stop)) for connection in (*strangers, known)]
            try:
                await listener.wait_for_worker("known", timeout_seconds=5)
                while min(connection._connect_attempts for connection in strangers) < 3:
                    await asyncio.sleep(0.01)
                self.assertEqual([item.worker_id for item in listener.workers()], ["known"])
            finally:
                stop.set()
                await asyncio.gather(*running)

    async def test_on_an_encrypted_channel_only_a_worker_with_its_own_key_registers(self):
        made = certificate(self.directory / "made", "127.0.0.1")
        settings = dataclasses.replace(listener_config(self.directory), certificate=made)
        key = WorkerKeys(settings.keys_file).add("known")
        former = SharedToken(settings.token_file)  # from the time when the channel was plain
        former.ensure()
        application = await self.compose(settings)
        listener = application.worker_listener
        app = create_app(SessionService(application.sessions), application.chat, worker_listener=listener)
        tls = HostTls(ca_file=made.certificate)
        async with (
            app.router.lifespan_context(app),
            running(listener.bound_port, former.read, "former") as stranger,
            running(listener.bound_port, lambda: key, "known", tls=tls),
        ):
            await listener.wait_for_worker("known", timeout_seconds=5)
            await until(lambda: stranger._connect_attempts >= 2)
            self.assertEqual([item.worker_id for item in listener.workers()], ["known"])

    async def test_any_worker_registers_while_the_app_runs_and_the_port_closes_afterwards(self):
        application = await self.compose(listener_config(self.directory))
        listener = application.worker_listener
        app = create_app(SessionService(application.sessions), application.chat, worker_listener=listener)
        registration = WorkerRegistration(
            worker_id="never-configured-worker",
            instance_id="process-1",
            scope=AccessScope(user_id="someone", workspace_id="elsewhere"),
            target_id="any-target",
        )

        # self.fail() here would be swallowed by the worker's own task, so commands are recorded
        # and asserted on the test's thread of control instead.
        dispatched = []

        async def dispatch(command):
            dispatched.append(command)
            raise AssertionError("Registration alone must not send work to the worker")

        stop = asyncio.Event()
        async with app.router.lifespan_context(app):
            self.assertTrue(listener.is_listening)
            connection = WorkerConnection(
                registration, "127.0.0.1", listener.bound_port, dispatch=dispatch, token=listener.logins.read
            )
            running = asyncio.create_task(connection.run(stop))
            try:
                registered = await listener.wait_for_worker(registration.worker_id, timeout_seconds=5)
                self.assertEqual(registered, registration)
            finally:
                stop.set()
                await running
        self.assertEqual(dispatched, [])
        self.assertFalse(listener.is_listening)
        self.assertIsNone(listener.bound_port)

    async def test_a_wildcard_bind_accepts_a_worker_over_a_routable_interface(self):
        """The stated goal: a remote worker reaches the wildcard listener off loopback."""
        address = routable_ipv4_address()
        if address is None:
            self.skipTest("this host has no non-loopback IPv4 address to dial")
        application = await self.compose(listener_config(self.directory, "0.0.0.0"))
        listener = application.worker_listener
        app = create_app(SessionService(application.sessions), application.chat, worker_listener=listener)
        remote = WorkerRegistration(
            worker_id="remote-worker",
            instance_id="process-1",
            scope=AccessScope(user_id="unconfigured", workspace_id="elsewhere"),
            target_id="remote-target",
        )
        local = dataclasses.replace(remote, worker_id="local-worker", target_id="local-target")
        stop = asyncio.Event()
        async with app.router.lifespan_context(app):
            running = [
                asyncio.create_task(
                    WorkerConnection(
                        registration, host, listener.bound_port, dispatch=self.fail, token=listener.logins.read
                    ).run(stop)
                )
                for registration, host in ((remote, address), (local, "127.0.0.1"))
            ]
            try:
                for registration in (remote, local):
                    found = await listener.wait_for_worker(
                        registration.worker_id, timeout_seconds=10
                    )
                    self.assertEqual(found, registration)
                # Neither connection displaced the other: one listener serves both at once.
                self.assertTrue(listener.is_connected(remote.worker_id))
                self.assertTrue(listener.is_connected(local.worker_id))
            finally:
                stop.set()
                await asyncio.gather(*running)

    async def test_a_port_that_cannot_be_bound_stops_startup(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            application = await self.compose(
                listener_config(self.directory, port=occupied.getsockname()[1])
            )
            app = create_app(
                SessionService(application.sessions),
                application.chat,
                worker_listener=application.worker_listener,
            )
            with self.assertRaises(ProviderError) as caught:
                async with app.router.lifespan_context(app):
                    self.fail("The app must not start without its worker listener")
        self.assertEqual(caught.exception.code, "worker_listener_unavailable")

    async def test_chat_is_still_closed_when_the_listener_fails_to_close(self):
        listener = FakeListener(close_failure=RuntimeError("close failed"))
        application = await self.compose(None)
        app = create_app(
            SessionService(application.sessions), FakeChat(listener.events), worker_listener=listener
        )
        with self.assertRaises(RuntimeError):
            async with app.router.lifespan_context(app):
                listener.events.append("serving")
        self.assertEqual(listener.events, ["start", "serving", "close", "chat.close"])

    async def test_chat_is_closed_when_the_listener_never_starts(self):
        listener = FakeListener(start_failure=ProviderError("worker_listener_unavailable", "no port"))
        application = await self.compose(None)
        app = create_app(
            SessionService(application.sessions), FakeChat(listener.events), worker_listener=listener
        )
        with self.assertRaises(ProviderError):
            async with app.router.lifespan_context(app):
                self.fail("The app must not start without its worker listener")
        # A listener that never bound owns nothing to close, but the chat client must not leak.
        self.assertEqual(listener.events, ["start", "chat.close"])

    async def test_resources_are_closed_even_when_serving_fails(self):
        listener = FakeListener()
        application = await self.compose(None)
        app = create_app(
            SessionService(application.sessions), FakeChat(listener.events), worker_listener=listener
        )
        with self.assertRaises(KeyError):
            async with app.router.lifespan_context(app):
                raise KeyError("serving failed")
        self.assertEqual(listener.events, ["start", "close", "chat.close"])

    async def test_the_plan_runtime_runs_inside_the_listener_and_stops_before_chat_closes(self):
        listener = FakeListener()
        plans = FakePlans(listener.events)
        application = await self.compose(None)
        app = create_app(
            SessionService(application.sessions),
            FakeChat(listener.events),
            plans,
            worker_listener=listener,
        )
        async with app.router.lifespan_context(app):
            listener.events.append("serving")
        self.assertEqual(
            listener.events, ["start", "plans.start", "serving", "plans.stop", "close", "chat.close"]
        )

    async def test_the_plan_runtime_never_starts_without_its_worker_listener(self):
        listener = FakeListener(start_failure=ProviderError("worker_listener_unavailable", "no port"))
        plans = FakePlans(listener.events)
        application = await self.compose(None)
        app = create_app(
            SessionService(application.sessions),
            FakeChat(listener.events),
            plans,
            worker_listener=listener,
        )
        with self.assertRaises(ProviderError):
            async with app.router.lifespan_context(app):
                self.fail("The app must not start without its worker listener")
        self.assertEqual(listener.events, ["start", "chat.close"])


class RealServerTests(TemporaryDirectoryMixin, unittest.TestCase):
    """A real uvicorn server on loopback starts and stops the worker listener with the app."""

    def test_a_worker_registers_with_the_running_server_and_the_port_closes_on_shutdown(self):
        from websockets.asyncio.client import connect

        from khai.integrations.compute.channel import WorkerChannel, rpc_request
        from test_cli import serve

        application = asyncio.run(
            ApplicationFactory(
                dataclasses.replace(
                    make_config(self.directory), worker_listener=listener_config(self.directory)
                )
            ).open()
        )
        listener = application.worker_listener
        registration = WorkerRegistration(
            worker_id="worker-1",
            instance_id="process-1",
            scope=AccessScope(user_id="unconfigured", workspace_id="scope"),
            target_id="target-1",
        )

        async def register(port):
            login = {"Authorization": f"Bearer {listener.logins.read()}"}
            websocket = await connect(f"ws://127.0.0.1:{port}", proxy=None, additional_headers=login)
            channel = WorkerChannel(websocket, timeout_seconds=5)
            try:
                await channel.send(rpc_request("worker.register", registration.to_dict(), "register"))
                return (await channel.read()).value["result"]["registration"]
            finally:
                await channel.close()

        app = create_app(SessionService(application.sessions), application.chat, worker_listener=listener)
        with serve(app):
            self.assertTrue(listener.is_listening)
            self.assertEqual(asyncio.run(register(listener.bound_port)), registration.to_dict())
        self.assertFalse(listener.is_listening)


class GatewayServeWiringTests(TemporaryDirectoryMixin, unittest.TestCase):
    def serve(self, extra=None):
        env_file = self.directory / ".env"
        env_file.write_text("", encoding="utf-8")
        environment = {
            **AGENT,
            "HOME": str(self.directory),
            "KHAI_ENV_FILE": str(env_file),
            "KHAI_DATABASE_PATH": str(self.directory / "data" / "khai.db"),
            **(extra or {}),
        }
        err = io.StringIO()
        with mock.patch("uvicorn.run") as run, mock.patch(
            "khai.apps.gateway.app.create_app", wraps=create_app
        ) as built:
            code = main(["gateway", "serve"], environment=environment, stdout=io.StringIO(), stderr=err)
        return code, err.getvalue(), run, built

    def test_gateway_loads_only_credentials_from_runtime_secret_file(self):
        secrets = self.directory / "inference.env"
        secrets.write_text(
            "CUSTOM_HARNESS_KEY=fixture-harness-key\nKHAI_DEFT_API_KEY=fixture-deft-key\n"
            "KHAI_DEFT_MODEL=wrong-model\nKHAI_DEFT_BASE_URL=https://wrong.example/v1\n"
        )
        env = {"KHAI_MODEL_CREDENTIALS_FILE": str(secrets), "KHAI_LLM_API_KEY_ENV": "CUSTOM_HARNESS_KEY",
               "KHAI_LLM_MODEL": "chat", "KHAI_LLM_BASE_URL": "https://chat.example/v1",
               "KHAI_DEFT_MODEL": "plan", "KHAI_DEFT_BASE_URL": "https://plan.example/v1",
               "CUSTOM_HARNESS_KEY": "exported-harness-key"}
        with mock.patch.object(AppConfig, "from_environment", wraps=AppConfig.from_environment) as parsed, mock.patch(
            "khai.apps.bootstrap.factory.ApplicationFactory.open", side_effect=ValidationError("stop", "checked")
        ):
            _, err, _, _ = self.serve(env)
        actual = parsed.call_args.args[0]
        self.assertEqual(actual["CUSTOM_HARNESS_KEY"], "exported-harness-key")
        self.assertEqual(actual["KHAI_DEFT_API_KEY"], "fixture-deft-key")
        self.assertEqual((actual["KHAI_DEFT_MODEL"], actual["KHAI_DEFT_BASE_URL"]),
                         ("plan", "https://plan.example/v1"))
        for value in ("exported-harness-key", "fixture-harness-key", "fixture-deft-key"):
            self.assertNotIn(value, err)

    def test_serving_hands_the_listener_to_the_app_and_announces_its_address(self):
        code, err, run, built = self.serve()
        self.assertEqual(code, 0)
        self.assertIn("info: worker listener on 0.0.0.0:2333; workers log in with the token", err)
        token = self.directory / ".khai" / "working_directory" / "worker-token"
        self.assertEqual(token.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(token.read_text().strip(), err)
        self.assertNotIn("warning", err)
        listener = built.call_args.kwargs["worker_listener"]
        self.assertTrue(listener.open_enrollment)
        self.assertEqual((listener.bind_host, listener.port), ("0.0.0.0", 2333))
        self.assertFalse(listener.is_listening)  # uvicorn is mocked, so the app never started
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")  # the REST gateway stays on loopback

    def test_a_certificate_that_is_given_after_the_first_start_makes_the_channel_encrypted(self):
        """The first start saves the gateway's settings, and saved ones win later: an empty certificate
        must not be one of them."""
        names = ("KHAI_WORKER_LISTENER_CERTIFICATE", "KHAI_WORKER_LISTENER_KEY")
        _, err, _, built = self.serve(dict.fromkeys(names, ""))
        self.assertIn("The channel is not encrypted", err)
        self.assertIsNone(built.call_args.kwargs["worker_listener"].certificate)

        work = self.directory / ".khai" / "working_directory"
        made = certificate(work, "127.0.0.1")
        _, err, _, built = self.serve({names[0]: "certificate.pem", names[1]: "key.pem"})
        self.assertIn("the channel is encrypted", err)
        self.assertIn("'khai worker add <worker ID>'", err)
        self.assertEqual(built.call_args.kwargs["worker_listener"].certificate, made)
        self.assertNotIn(names[0], (work / "config.yaml").read_text())

    def test_serving_with_a_certificate_that_cannot_be_read_stops_before_anything_starts(self):
        code, err, run, _ = self.serve(
            {"KHAI_WORKER_LISTENER_CERTIFICATE": "none.pem", "KHAI_WORKER_LISTENER_KEY": "none.key"}
        )
        self.assertEqual(code, 1)
        self.assertIn("worker_certificate_unavailable", err)
        run.assert_not_called()

    def test_serving_without_a_listener_when_it_is_disabled(self):
        code, err, _, built = self.serve({"KHAI_WORKER_LISTENER_ENABLED": "false"})
        self.assertEqual(code, 0)
        self.assertNotIn("worker listener", err)
        self.assertIsNone(built.call_args.kwargs["worker_listener"])

    def test_listener_settings_come_from_the_environment(self):
        _, err, _, built = self.serve(
            {"KHAI_WORKER_LISTENER_ADDRESS": "127.0.0.1", "KHAI_WORKER_LISTENER_PORT": "2444"}
        )
        self.assertIn("127.0.0.1:2444", err)
        self.assertEqual(built.call_args.kwargs["worker_listener"].port, 2444)

    def test_an_unresolved_port_is_not_announced_as_port_zero(self):
        _, err, _, built = self.serve({"KHAI_WORKER_LISTENER_PORT": "0"})
        self.assertNotIn("0.0.0.0:0", err)
        self.assertIn("0.0.0.0:<free port, see the startup log>", err)
        self.assertEqual(built.call_args.kwargs["worker_listener"].port, 0)


if __name__ == "__main__":
    unittest.main()
