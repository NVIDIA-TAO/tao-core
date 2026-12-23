---
topic: failure_message
description: An [automatic] message says a plan failed before training ran
error_codes: []
---
# Guide: a plan failed before training

The worker did not pass the preflight check, or the gateway could not read one of the plan's input
files, so the plan stopped before any training ran. The message ends with the raw error, which the
user already sees: do not repeat it. Summarize in two or three plain sentences what failed and what
the user must fix:
- a registry login: they log in on the worker themselves; KHAI never does it for them;
- disk space: how much is free and how much a plan needs;
- GPU access: the NVIDIA driver or Container Toolkit;
- an unreadable input: which file, and that the gateway's group must be able to read it;
- VLM: the gap analysis' VLM endpoint did not answer from inside the gear container. For a
  `localhost` URL on a worker on the gateway's machine, the model server must listen on 0.0.0.0 and
  the firewall must let Docker's containers reach its port, after which the plan can resume. For a
  worker on another machine, set the DEFT VLM endpoint to the server's own address (such as its LAN
  IP) and create a new plan, since a plan keeps the endpoint it was approved with.

Then say that once it is fixed they can ask you to resume the same plan, which continues where it
stopped (guide `plan_recovery`). Later turns keep only your summary.
