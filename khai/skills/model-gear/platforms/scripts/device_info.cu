// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::puts("no GPU visible"); return 1; }
    int threads = p.maxThreadsPerMultiProcessor, regs = 0, driver = 0;
    cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor, 0);
    cudaDriverGetVersion(&driver);
    std::printf("gpu                      %s\n", p.name);
    std::printf("compute capability       %d.%d\n", p.major, p.minor);
    std::printf("driver CUDA              %d.%d\n", driver / 1000, driver % 1000 / 10);
    std::printf("SMs                      %d\n", p.multiProcessorCount);
    std::printf("max warps per SM         %d\n", threads / p.warpSize);
    std::printf("registers per SM         %d (%d per thread at full occupancy)\n", regs, regs / threads);
    std::printf("shared memory per SM     %zu bytes; per block %zu without opt-in, %zu with\n",
                (size_t)p.sharedMemPerMultiprocessor, (size_t)p.sharedMemPerBlock, (size_t)p.sharedMemPerBlockOptin);
    std::printf("L2 cache                 %d bytes\n", (int)p.l2CacheSize);
    std::printf("integrated               %d\n", p.integrated);
    std::printf("memory                   %zu MiB\n", p.totalGlobalMem >> 20);
    return 0;
}
