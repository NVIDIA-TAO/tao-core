---
topic: gpu
description: A report or refusal says a GPU type or GPU device is unavailable, or no GPU worker is registered
error_codes: [gpu_type_unavailable, gpu_devices_unavailable, no_gpu_worker]
---
# Guide: GPU availability

The GPU a plan runs on comes from the workers registered with the gateway now. Without a GPU type
the plan runs on the first registered worker's GPU, and the proposal shows it. Never ask for a GPU
type unprompted.

- `gpu_type_unavailable`: no registered worker has the GPU type the user asked for. Tell the user,
  list the registered GPU types the report names (memory and workers) and ask which to use; write
  the request again with it on the `GPU:` line and propose again. If they would rather wait for
  such a worker, tell them to start it and ask again.
- `gpu_devices_unavailable`: no registered worker has the GPUs the user named. List each worker's
  GPUs (index and type) and ask which to use; write the request again with the choice on the
  `GPU devices:` line and propose again.
- `no_gpu_worker`: nothing can be proposed. Tell the user to start a worker (or fix the GPU driver
  of the one they started) and ask again.
- Any of these from `plan_approve`: the proposal's worker left the gateway. Tell the user, list the
  GPU types registered now and propose again with their choice.
