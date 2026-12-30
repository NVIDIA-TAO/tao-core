# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What to say about a vision model whose address (``localhost``) only the gateway's machine can reach. A
container on that machine gets the address of the machine instead (``khai.harness.workflow.services``); one on
another machine cannot reach it.
"""

from collections.abc import Sequence

from khai.harness.workflow.services import loopback_url


def loopback_hint(base_url: str, workers: Sequence[str] = ()) -> str:
    """What to change for a loopback ``base_url`` (else "") when the containers run on a worker on
    another machine (``workers``: their ids, when known), or one the gateway cannot tell is its own: a
    container reaches the machine it runs on, not the gateway's."""
    if not loopback_url(base_url):
        return ""
    if len(workers) > 1:
        named = f"workers {', '.join(workers)} are"
    else:
        named = f"worker {workers[0]} is" if workers else "the worker is"
    return (
        f" {base_url} names the gateway's machine, which containers reach only when their worker runs"
        f" on it too ({named} not on the gateway's machine, or did not say which machine it is on): set"
        " the DEFT VLM endpoint (/model deft) to an address the worker's containers reach, such as the"
        " model server's LAN IP (http://<host IP>:<port>/v1), with the server listening on all interfaces"
        " (0.0.0.0)"
    )
