# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A real host and real workers on the loopback interface, and certificates for the encrypted channel."""

import asyncio
import base64
import hashlib
import ipaddress
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerReply
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.tls import HostCertificate

SCOPE = AccessScope(user_id="user", workspace_id="workspace")


@asynccontextmanager
async def listening(logins, **settings):
    settings = {"heartbeat_timeout_seconds": 2, "request_timeout_seconds": 2, **settings}
    host = HostWorkerListener("127.0.0.1", 0, logins=logins, **settings)
    await host.start()
    try:
        yield host
    finally:
        await host.close()


async def _answer(command):
    return WorkerReply(request_id=command.request_id, action=command.action)


@asynccontextmanager
async def running(port, token, worker_id="worker-1", *, target_id=None, tls=None):
    """A worker that keeps trying to connect to ``port``, and logs in with what ``token()`` gives."""
    registration = WorkerRegistration(
        worker_id=worker_id, instance_id="1", scope=SCOPE, target_id=target_id or worker_id + "-host"
    )
    connection = WorkerConnection(
        registration,
        "127.0.0.1",
        port,
        dispatch=_answer,
        heartbeat_interval_seconds=0.05,
        connect_timeout_seconds=2,
        reconnect_delay_seconds=0.01,
        expected_host_timeout_seconds=2,
        token=token,
        tls=tls,
    )
    stop = asyncio.Event()
    task = asyncio.create_task(connection.run(stop))
    try:
        yield connection
    finally:
        stop.set()
        await task


async def until(check, timeout=5):
    async def wait():
        while not check():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout)


def lines(caplog, text):
    return [record.getMessage() for record in caplog.records if text in record.getMessage()]


# Certificates. KHAI only reads them, so it has no library that makes them: the tests write their own, with
# an ECDSA key on the curve P-256. This arithmetic is for tests only: it is slow and gives its secrets away
# by the time that it takes.
_FIELD = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_BASE = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)


def _sum(one, two):
    if one is None or two is None:
        return one or two
    (x1, y1), (x2, y2) = one, two
    if x1 != x2:
        slope = (y2 - y1) * pow(x2 - x1, -1, _FIELD)
    elif y1 == y2:
        slope = 3 * (x1 * x1 - 1) * pow(2 * y1, -1, _FIELD)
    else:
        return None
    x = (slope * slope - x1 - x2) % _FIELD
    return x, (slope * (x1 - x) - y1) % _FIELD


def _times(factor, point):
    total = None
    while factor:
        if factor & 1:
            total = _sum(total, point)
        point, factor = _sum(point, point), factor >> 1
    return total


def _der(tag, *parts):
    body = b"".join(parts)
    size = len(body)
    if size < 0x80:
        length = bytes([size])
    else:
        digits = size.to_bytes((size.bit_length() + 7) // 8, "big")
        length = bytes([0x80 | len(digits)]) + digits
    return bytes([tag]) + length + body


def _sequence(*parts):
    return _der(0x30, *parts)


def _number(value):
    return _der(0x02, value.to_bytes(value.bit_length() // 8 + 1, "big"))


def _bytes(value):
    return _der(0x04, value)


def _identifier(text):
    return _der(0x06, bytes.fromhex(text))


def _pem(label, der):
    return f"-----BEGIN {label}-----\n{base64.encodebytes(der).decode('ascii')}-----END {label}-----\n"


def _extension(identifier, value, *, critical=False):
    return _sequence(_identifier(identifier), _der(0x01, b"\xff") if critical else b"", _bytes(value))


def _alternative_name(name):
    try:
        return _der(0x87, ipaddress.ip_address(name).packed)
    except ValueError:
        return _der(0x82, name.encode("ascii"))


def certificate(folder: Path, *names: str, days: float = 1) -> HostCertificate:
    """A certificate for ``names`` (IP addresses or DNS names) that signed itself, and its key, as files in
    ``folder``. It ends in ``days`` days: a negative number gives one that has ended."""
    secret = secrets.randbelow(_ORDER - 1) + 1
    x, y = _times(secret, _BASE)
    point = b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")
    curve = _identifier("2a8648ce3d030107")
    ecdsa_sha256 = _sequence(_identifier("2a8648ce3d040302"))
    subject = _sequence(_der(0x31, _sequence(_identifier("550403"), _der(0x0C, b"khai test gateway"))))
    end = datetime.now(timezone.utc) + timedelta(days=days)
    valid = (_der(0x17, f"{moment:%y%m%d%H%M%SZ}".encode()) for moment in (end - timedelta(days=3), end))
    key_id = hashlib.sha1(point).digest()
    extensions = _sequence(
        _extension("551d0e", _bytes(key_id)),
        _extension("551d23", _sequence(_der(0x80, key_id))),
        _extension("551d13", _sequence(_der(0x01, b"\xff")), critical=True),
        _extension("551d11", _sequence(*map(_alternative_name, names))),
    )
    body = _sequence(
        _der(0xA0, _number(2)),
        _number(secrets.randbits(64) + 1),
        ecdsa_sha256,
        subject,
        _sequence(*valid),
        subject,
        _sequence(_sequence(_identifier("2a8648ce3d0201"), curve), _der(0x03, b"\0", point)),
        _der(0xA3, extensions),
    )
    r = s = 0
    while not (r and s):
        nonce = secrets.randbelow(_ORDER - 1) + 1
        r = _times(nonce, _BASE)[0] % _ORDER
        digest = int.from_bytes(hashlib.sha256(body).digest(), "big")
        s = pow(nonce, -1, _ORDER) * (digest + r * secret) % _ORDER
    signature = _der(0x03, b"\0", _sequence(_number(r), _number(s)))
    key = _sequence(
        _number(1),
        _bytes(secret.to_bytes(32, "big")),
        _der(0xA0, curve),
        _der(0xA1, _der(0x03, b"\0", point)),
    )
    folder.mkdir(parents=True, exist_ok=True)
    made = HostCertificate(certificate=folder / "certificate.pem", key=folder / "key.pem")
    made.certificate.write_text(_pem("CERTIFICATE", _sequence(body, ecdsa_sha256, signature)))
    made.key.write_text(_pem("EC PRIVATE KEY", key))
    return made


def locked_key(path: Path) -> Path:
    """A key file that asks for a passphrase. It holds no real key."""
    salt = _sequence(_bytes(bytes(8)), _number(2048), _sequence(_identifier("2a864886f70d0209"), _der(0x05)))
    derivation = _sequence(_identifier("2a864886f70d01050c"), salt)
    cipher = _sequence(_identifier("60864801650304012a"), _bytes(bytes(16)))
    scheme = _sequence(_identifier("2a864886f70d01050d"), _sequence(derivation, cipher))
    path.write_text(_pem("ENCRYPTED PRIVATE KEY", _sequence(scheme, _bytes(bytes(144)))))
    return path
