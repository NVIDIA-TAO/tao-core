# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The VLM check of a Data Gear session's preflight: the gap analysis' VLM endpoint, asked from inside the
gear container that runs the gap analysis (``ExecutionSite.check_vlm``), before the gear's long work starts.

The check is one Responses request with a tiny image, as the gap analysis (Astra) sends: from the same
image, network, GPUs and credential as its Jobs, so an endpoint only the gateway's host reaches (a
``localhost`` URL is the container itself there) fails here rather than hours later. The probe is a
standard-library script run with the image's ``python3``, so the gear images need nothing new.

A ``localhost`` URL works when the worker runs on the gateway's machine: the gateway sends its Jobs the URL
with the host's name inside a gear container (``container_url``: ``HOST_GATEWAY_ALIAS``, which the worker
resolves to its machine), and the check asks that, so it also tests that the server listens on the
machine's network interfaces and the firewall lets the containers in. Its exit
code says what happened (``VLM_CHECK_EXITS``); a rate-limited or overloaded endpoint was reached, so it
passes (the gap analysis retries those).
"""

import ipaddress
from collections.abc import Sequence
from urllib.parse import urlsplit

from khai.core.contracts.jobs import HOST_GATEWAY_ALIAS

# The probe's environment: what it asks (the key itself comes only from the credential named by
# ``VLM_CHECK_KEY_ENV``, which the worker resolves for this Job alone).
VLM_CHECK_BASE_URL, VLM_CHECK_MODEL, VLM_CHECK_KEY_ENV = (
    "KHAI_VLM_CHECK_BASE_URL",
    "KHAI_VLM_CHECK_MODEL",
    "KHAI_VLM_CHECK_KEY_ENV",
)
VLM_CHECK_TIMEOUT = "KHAI_VLM_CHECK_TIMEOUT"
VLM_CHECK_SECONDS = 60.0  # how long the endpoint may take to answer
VLM_CHECK_RUN = "vlm-check"  # the run id of the check's Jobs
EXIT_UNREACHABLE, EXIT_TIMEOUT, EXIT_KEY, EXIT_HTTP, EXIT_UNUSABLE, EXIT_BUSY = 11, 12, 13, 14, 15, 16
VLM_CHECK_EXITS = {
    EXIT_UNREACHABLE: "the endpoint cannot be reached from the gear container",
    EXIT_TIMEOUT: "the endpoint did not answer in time",
    EXIT_KEY: "the endpoint refused the API key",
    EXIT_HTTP: "the endpoint refused the request",
    EXIT_UNUSABLE: "the endpoint's answer is not a Responses result",
}
_PROBE_IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR42u3NQQEAAAQEMCS/"
    "6Erw2wqsk9SnqWcCgUAgEAgEAoHgygK+PQHAs0oJIwAAAABJRU5ErkJggg=="
)
# One line of output, then the exit code: 0 answered, EXIT_BUSY reached but rate-limited or overloaded.
VLM_PROBE = f"""
import json, os, socket, sys, urllib.error, urllib.request
base, model = os.environ[{VLM_CHECK_BASE_URL!r}].rstrip("/"), os.environ[{VLM_CHECK_MODEL!r}]
key = os.environ.get(os.environ.get({VLM_CHECK_KEY_ENV!r}) or "-", "")
body = {{"model": model, "max_output_tokens": 16, "input": [{{"role": "user", "content": [
    {{"type": "input_text", "text": "Name the image color briefly."}},
    {{"type": "input_image", "image_url": {_PROBE_IMAGE!r}, "detail": "auto"}}]}}]}}
headers = {{"Content-Type": "application/json"}}
if key:
    headers["Authorization"] = "Bearer " + key
request = urllib.request.Request(base + "/responses", json.dumps(body).encode(), headers, method="POST")
try:
    with urllib.request.urlopen(request, timeout=float(os.environ[{VLM_CHECK_TIMEOUT!r}])) as response:
        answer = json.loads(response.read().decode("utf-8"))
except urllib.error.HTTPError as error:
    detail = error.read()[:300].decode("utf-8", "replace").replace(chr(10), " ")
    print("VLM check: HTTP %d from %s/responses: %s" % (error.code, base, detail))
    sys.exit(13 if error.code in (401, 403) else 16 if error.code in (408, 429) or error.code >= 500 else 14)
except (socket.timeout, TimeoutError) as error:
    print("VLM check: %s/responses did not answer in time: %s" % (base, error))
    sys.exit(12)
except urllib.error.URLError as error:
    timed_out = isinstance(error.reason, (socket.timeout, TimeoutError))
    print("VLM check: cannot reach %s/responses: %s" % (base, error.reason))
    sys.exit(12 if timed_out else 11)
except (ValueError, UnicodeError) as error:
    print("VLM check: the answer of %s/responses is not JSON: %s" % (base, error))
    sys.exit(15)
if not isinstance(answer, dict) or answer.get("error"):
    print("VLM check: the answer of %s/responses is not a Responses result" % base)
    sys.exit(15)
print("VLM check: %s answered at %s" % (model, base))
"""


def loopback_url(url: str) -> bool:
    """Whether ``url``'s host is this machine's own (``localhost``, a loopback address): from inside a
    gear container that is the container itself, not the host."""
    try:
        host = urlsplit(str(url)).hostname or ""
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def container_url(url: str) -> str:
    """``url`` as a gear container on the same machine reaches it: a loopback host (``loopback_url``)
    replaced by ``HOST_GATEWAY_ALIAS``, the scheme, port, path and query kept; any other URL unchanged."""
    if not loopback_url(url):
        return url
    parts = urlsplit(str(url))
    port = f":{parts.port}" if parts.port is not None else ""
    return parts._replace(netloc=f"{HOST_GATEWAY_ALIAS}{port}").geturl()


def loopback_hint(base_url: str, workers: Sequence[str] = ()) -> str:
    """What to change for a loopback ``base_url`` (else "") when the gear containers run on a worker on
    another machine (``workers``: their ids, when known), or one the gateway cannot tell is its own: a
    container reaches the machine it runs on, not the gateway's."""
    if not loopback_url(base_url):
        return ""
    if len(workers) > 1:
        named = f"workers {', '.join(workers)} are"
    else:
        named = f"worker {workers[0]} is" if workers else "the worker is"
    return (
        f" {base_url} names the gateway's machine, which gear containers reach only when their worker runs"
        f" on it too ({named} not on the gateway's machine, or did not say which machine it is on): set"
        " the DEFT VLM endpoint (/model deft) to an address the worker's containers reach, such as the"
        " model server's LAN IP (http://<host IP>:<port>/v1), with the server listening on all interfaces"
        " (0.0.0.0)"
    )


def reached_hint(base_url: str, reached: str) -> str:
    """What to check when the gear container, on the gateway's machine, asked a loopback ``base_url`` as
    ``reached`` (``container_url``) and could not reach it."""
    return (
        f" The gear container asks {base_url} as {reached} (this machine, from Docker's network): the model"
        " server must listen on all interfaces (0.0.0.0), not only 127.0.0.1, and the host firewall must"
        " accept connections from Docker's networks to its port"
    )


def vlm_check_reason(
    exit_code: int | None,
    base_url: str,
    failure: str,
    reached: str | None = None,
    worker_id: str | None = None,
) -> str:
    """Why the VLM check failed, for the preflight report: what its exit code means, then the Job's own
    report (``failure``: its error and last output). When the endpoint was not reached, with what to
    change for a loopback URL: asked as ``reached`` from the gateway's machine (``reached_hint``), else
    from ``worker_id``'s (``loopback_hint``)."""
    meaning = VLM_CHECK_EXITS.get(exit_code or 0, "the check's Job failed")
    asked = base_url if reached in (None, base_url) else f"{base_url}, asked as {reached}"
    hint = ""
    if exit_code in (EXIT_UNREACHABLE, EXIT_TIMEOUT):
        if reached not in (None, base_url):
            hint = reached_hint(base_url, reached)
        else:
            hint = loopback_hint(base_url, (worker_id,) if worker_id else ())
    return f"{meaning} ({asked}): {failure}.{hint}"
