# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in checks on the Linux target itself, using cached, digest-pinned Docker images."""

import asyncio
import hashlib
import json
import os
import secrets
import sys

import pytest

from khai.core.contracts.targets import GPU_WIRE_SCHEMA, WIRE_SCHEMA, valid_gpu_identity
from khai.integrations.sandbox.target_transport import _exchange

pytestmark = pytest.mark.integration


def _run(image, tmp_path, *, device=None, command=None, timeout=30, probe=None):
    async def run():
        source = tmp_path / "input"
        source.write_bytes(b"\x01\x02\x03\x04")
        message = {
            "schema": WIRE_SCHEMA, "job_id": secrets.token_hex(16), "image": image,
            "device": device, "interpreter": "python" if command else "probe", "script": command or "",
            "argv": [], "timeout_seconds": timeout, "artifacts": ["out.bin"] if command else [],
            "inputs": [{
                "name": "in.bin", "size": 4, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }] if command else [],
        }
        if probe is not None:
            identity = {key: probe[key] for key in ("gpu", "compute_capability", "gpu_uuid")}
            assert valid_gpu_identity(identity)
            assert "memory_mib" in probe and "shared_memory" in probe
            message.update(schema=GPU_WIRE_SCHEMA, expected_gpu=identity)
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-m", "khai.integrations.sandbox.target_worker",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, limit=256*1024,
        )
        try:
            files = {"in.bin": source} if command else {}
            exchange = _exchange(process, message, files, tmp_path)
            result = await asyncio.wait_for(exchange, timeout=timeout + 45)
        finally:
            process.stdin.close()
            await asyncio.wait_for(process.wait(), timeout=35)
        assert not result.get("error"), result
        assert result["exit_code"] == 0 and result["cleanup"] == "confirmed", result
        return result

    return asyncio.run(run())


def test_cpu_container_round_trip(tmp_path):
    image = os.environ.get("KHAI_TEST_TARGET_IMAGE")
    if not image:
        pytest.skip("Set KHAI_TEST_TARGET_IMAGE to a cached, digest-pinned CPU worker image")
    result = _run(image, tmp_path, command="""
import os
from pathlib import Path
assert os.getuid() != 0
assert os.statvfs('/inputs').f_flag & os.ST_RDONLY
assert os.listdir('/sys/class/net') == ['lo']
Path('out.bin').write_bytes(Path('/inputs/in.bin').read_bytes()[::-1])
print('ready')
""")
    assert result["stdout"] == "ready\n"
    assert (tmp_path / "out.bin").read_bytes() == b"\x04\x03\x02\x01"


@pytest.mark.gpu
def test_gpu_container_probe_and_allocate(tmp_path):
    image = os.environ.get("KHAI_TEST_GPU_IMAGE")
    if not image:
        pytest.skip("Set KHAI_TEST_GPU_IMAGE to a cached, digest-pinned image on a CUDA worker")
    result = _run(image, tmp_path, device=0)
    probe = json.loads(result["stdout"])
    assert probe["cuda"] and probe["gpu"] and probe["compute_capability"]
    _run(image, tmp_path, device=0, probe=probe, command="""
import ctypes as c
from pathlib import Path
driver = c.CDLL('libcuda.so.1')
ctx, ptr = c.c_void_p(), c.c_uint64()
assert driver.cuInit(0) == 0
assert driver.cuDevicePrimaryCtxRetain(c.byref(ctx), 0) == 0
assert driver.cuCtxSetCurrent(ctx) == 0
assert driver.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(16)) == 0
assert driver.cuMemFree_v2(ptr) == 0
Path('out.bin').write_bytes(Path('/inputs/in.bin').read_bytes())
""")
    assert (tmp_path / "out.bin").read_bytes() == b"\x01\x02\x03\x04"


# Each macro selects different, exactly representable FP16 multiplicands. A single warp
# computes one 16 × 16 output tile with float accumulation. Every element should equal 96.
_WMMA = r"""
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <mma.h>

static_assert(NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR == 16);

__global__ void tile(float* output) {
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> left;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> right;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum;
    wmma::fill_fragment(left, __float2half_rn(float(VARIANT)));
    wmma::fill_fragment(right, __float2half_rn(float(6 / VARIANT)));
    wmma::fill_fragment(sum, 0.0f);
    wmma::mma_sync(sum, left, right, sum);
    wmma::store_matrix_sync(output, sum, 16, wmma::mem_row_major);
}

extern "C" int smoke(float* host) {
    if (getInferLibVersion() / 100 != 1016) return -1;
    constexpr size_t bytes = 256 * sizeof(float);
    float* gpu = nullptr;
    if (cudaMalloc(&gpu, bytes) != cudaSuccess) return -2;
    tile<<<1, 32>>>(gpu);
    auto status = cudaMemcpy(host, gpu, bytes, cudaMemcpyDeviceToHost);
    cudaFree(gpu);
    return status == cudaSuccess ? VARIANT : -3;
}
"""


@pytest.mark.gpu
def test_thor_wmma_and_tensorrt_variants(tmp_path):
    """CW-13 and CW-14 toolchain smoke on an explicitly selected Thor worker."""
    image = os.environ.get("KHAI_TEST_THOR_IMAGE")
    if not image:
        pytest.skip("Set KHAI_TEST_THOR_IMAGE on a Thor worker with a cached TensorRT 10.16 build image")
    probe = json.loads(_run(image, tmp_path, device=0)["stdout"])
    assert probe["architecture"] == "aarch64" and probe["compute_capability"] == "11.0"
    assert "release 13." in probe["tools"]["nvcc"]
    command = f"source = {_WMMA!r}\n" + """
import ctypes as c
from pathlib import Path
import subprocess
assert c.CDLL("libnvinfer.so.10").getInferLibVersion() // 100 == 1016
Path("tile.cu").write_text(source)
results = []
for variant in (1, 2, 3):
    name = f"./tile{variant}.so"
    subprocess.run([
        "nvcc", "-std=c++17", "-arch=sm_110", "--shared", "-Xcompiler", "-fPIC", "--cudart=static",
        f"-DVARIANT={variant}", "tile.cu", "-lnvinfer", "-o", name,
    ], check=True)
    output = (c.c_float * 256)()
    call = c.CDLL(name).smoke
    call.argtypes = [c.POINTER(c.c_float)]
    assert call(output) == variant
    assert all(value == 96.0 for value in output)
    results.append(bytes(output))
assert results[0] == results[1] == results[2]
Path("out.bin").write_bytes(results[0])
"""
    _run(image, tmp_path, device=0, probe=probe, command=command, timeout=300)
    assert (tmp_path / "out.bin").stat().st_size == 256 * 4
