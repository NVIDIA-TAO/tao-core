// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The second example: ExampleWeightedSum, y[n,0,h,w] = sum over c of x[n,c,h,w] * w[n,c,0,0] * scale.
//
// It shows what example_plugin.cu does not: two inputs, an output of another shape, a packed layout (kHWC8) next to
// kLINEAR, scratch memory (workspace), shared memory of a size known at run time, two launches in a row, an integer
// attribute, and a switch to force one layout: build_plugin --define ONLY_FORMAT=1 (kLINEAR) or 2 (kHWC8).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "NvInfer.h"
#include "NvInferPlugin.h"

#ifndef ONLY_FORMAT
#define ONLY_FORMAT 0
#endif

namespace example_layouts {
using namespace nvinfer1;

constexpr char kName[] = "ExampleWeightedSum";
constexpr char kVersion[] = "1";
constexpr int kThreads = 256;

// ---- Kernel 1: the weights in FP32, scaled, into the workspace ----
template <typename T>
__global__ void prepare(const T* __restrict__ w, float* __restrict__ out, int count, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = static_cast<float>(w[i]) * scale;
}

// ---- Kernel 2: one thread per output pixel; the block keeps the weights in shared memory ----
// kPacked: x is [N][H][W][C8], C8 = channels rounded up to 8, else [N][C][H][W].
template <typename T, bool kPacked>
__global__ void __launch_bounds__(kThreads) weightedSum(const T* __restrict__ x, const float* __restrict__ weights,
                                                        T* __restrict__ y, int channels, int pixels) {
    extern __shared__ float cached[];  // channels floats: the size is the launch's third argument
    for (int c = threadIdx.x; c < channels; c += kThreads) cached[c] = weights[blockIdx.y * channels + c];
    __syncthreads();
    const int p = blockIdx.x * kThreads + threadIdx.x;
    if (p >= pixels) return;  // after the barrier: every thread must reach it
    float sum = 0.f;
    if constexpr (kPacked) {
        const int c8 = (channels + 7) / 8;
        const uint4* in = reinterpret_cast<const uint4*>(x) + (static_cast<int64_t>(blockIdx.y) * pixels + p) * c8;
        for (int k = 0; k < c8; ++k) {
            const uint4 packed = in[k];  // 8 FP16 values in one read
            const __half* v = reinterpret_cast<const __half*>(&packed);
            for (int j = 0; j < 8 && k * 8 + j < channels; ++j) sum += static_cast<float>(v[j]) * cached[k * 8 + j];
        }
    } else {
        const T* in = x + static_cast<int64_t>(blockIdx.y) * channels * pixels + p;
        for (int c = 0; c < channels; ++c) sum += static_cast<float>(in[static_cast<int64_t>(c) * pixels]) * cached[c];
    }
    y[static_cast<int64_t>(blockIdx.y) * pixels + p] = static_cast<T>(sum);
}

template <typename T, bool kPacked>
int32_t launch(const void* x, const void* w, void* y, void* workspace, int batch, int channels, int pixels, float scale,
               cudaStream_t stream) {
    const size_t shared = channels * sizeof(float);
    if (shared > 48 * 1024) {  // more than 48 KB needs an opt-in, once per kernel
        static const cudaError_t raised = cudaFuncSetAttribute(
            weightedSum<T, kPacked>, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024);
        if (raised != cudaSuccess || shared > 128 * 1024) return 1;
    }
    auto* weights = static_cast<float*>(workspace);
    const int count = batch * channels;
    prepare<T><<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(static_cast<const T*>(w), weights, count,
                                                                          scale);
    // Launches of one stream run in order: no wait between them
    const dim3 grid((pixels + kThreads - 1) / kThreads, batch);
    weightedSum<T, kPacked><<<grid, kThreads, shared, stream>>>(static_cast<const T*>(x), weights, static_cast<T*>(y),
                                                                channels, pixels);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
}

// ---- The plugin: one class with the three V3 capabilities ----
class WeightedSumPlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                            public IPluginV3OneRuntime {
public:
    WeightedSumPlugin(int64_t channels, float scale)
        : channels_(channels), scale_(scale),
          cacheId_("c" + std::to_string(channels) + "s" + std::to_string(scale)) {}
    WeightedSumPlugin(const WeightedSumPlugin& other) : WeightedSumPlugin(other.channels_, other.scale_) {}

    // IPluginV3
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) WeightedSumPlugin(*this); }

    // Core
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }

    // Build
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t, const DataType* in, int32_t) const noexcept override {
        out[0] = in[0];
        return 0;
    }
    // x [N,C,H,W], w [N,C,1,1] -> [N,1,H,W]. Sizes can be computed: builder.operation(DimensionOperation::kPROD, *a, *b)
    int32_t getOutputShapes(const DimsExprs* in, int32_t nIn, const DimsExprs*, int32_t, DimsExprs* out, int32_t,
                            IExprBuilder& builder) noexcept override {
        if (nIn != 2 || in[0].nbDims != 4) return 1;
        out[0] = in[0];
        out[0].d[1] = builder.constant(1);
        return 0;
    }
    // pos counts the inputs, then the outputs: 0 is x, 1 is w, 2 is y
    bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* io, int32_t,
                                   int32_t) noexcept override {
        const PluginTensorDesc &d = io[pos].desc, &x = io[0].desc;
        if (pos > 0) return d.format == TensorFormat::kLINEAR && d.type == x.type;
        const bool linear =
            d.format == TensorFormat::kLINEAR && (d.type == DataType::kFLOAT || d.type == DataType::kHALF);
        const bool packed = d.format == TensorFormat::kHWC8 && d.type == DataType::kHALF;
        return (linear && ONLY_FORMAT != 2) || (packed && ONLY_FORMAT != 1);
    }
    size_t getWorkspaceSize(const DynamicPluginTensorDesc* in, int32_t, const DynamicPluginTensorDesc*,
                            int32_t) const noexcept override {
        return static_cast<size_t>(in[0].max.d[0]) * channels_ * sizeof(float);  // max: the largest batch
    }
    int32_t configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*,
                            int32_t) noexcept override {
        return 0;  // called for every combination that is timed
    }
    // Without an ID (nullptr) the plugin is timed again in every build. It must change with every attribute.
    const char* getTimingCacheID() noexcept override { return cacheId_.c_str(); }

    // Runtime
    // Called before the first run and after a change of shape: in a loaded engine it shows the layout TensorRT chose
    int32_t onShapeChange(const PluginTensorDesc* in, int32_t, const PluginTensorDesc*, int32_t) noexcept override {
        std::fprintf(stderr, "%s: x has format %d (0 kLINEAR, 2 kHWC8), type %d (0 FP32, 1 FP16), %d channels\n", kName,
                     static_cast<int>(in[0].format), static_cast<int>(in[0].type), static_cast<int>(in[0].dims.d[1]));
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* x, void* const* y,
                    void* workspace, cudaStream_t stream) noexcept override {
        const auto& d = in[0].dims;
        const int pixels = static_cast<int>(d.d[2] * d.d[3]), channels = static_cast<int>(channels_);
        // d.d[1] can be rounded up in a packed layout: the attribute has the real number of channels
        if (d.d[1] != channels && d.d[1] != (channels + 7) / 8 * 8) return 1;
        const int n = static_cast<int>(d.d[0]);
        if (in[0].format == TensorFormat::kHWC8)
            return launch<__half, true>(x[0], x[1], y[0], workspace, n, channels, pixels, scale_, stream);
        return in[0].type == DataType::kHALF
                   ? launch<__half, false>(x[0], x[1], y[0], workspace, n, channels, pixels, scale_, stream)
                   : launch<float, false>(x[0], x[1], y[0], workspace, n, channels, pixels, scale_, stream);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    const PluginFieldCollection* getFieldsToSerialize() noexcept override {  // what createPlugin gets back at load
        fields_.assign({PluginField("channels", &channels_, PluginFieldType::kINT64, 1),
                        PluginField("scale", &scale_, PluginFieldType::kFLOAT32, 1)});
        collection_.nbFields = static_cast<int32_t>(fields_.size());
        collection_.fields = fields_.data();
        return &collection_;
    }

private:
    int64_t channels_;
    float scale_;
    std::string cacheId_;
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
};

// ---- The creator: makes the plugin from the node's attributes, or from the engine file's fields ----
double number(const PluginField& f) {  // ONNX integers may arrive as INT32 or INT64, floats as FLOAT32 or FLOAT64
    switch (f.type) {
    case PluginFieldType::kINT32: return *static_cast<const int32_t*>(f.data);
    case PluginFieldType::kINT64: return static_cast<double>(*static_cast<const int64_t*>(f.data));
    case PluginFieldType::kFLOAT64: return *static_cast<const double*>(f.data);
    default: return *static_cast<const float*>(f.data);
    }
}

class WeightedSumCreator final : public IPluginCreatorV3One {
public:
    WeightedSumCreator() {
        fields_.emplace_back("channels", nullptr, PluginFieldType::kINT64, 1);
        fields_.emplace_back("scale", nullptr, PluginFieldType::kFLOAT32, 1);
        collection_.nbFields = static_cast<int32_t>(fields_.size());
        collection_.fields = fields_.data();
    }
    IPluginV3* createPlugin(const char*, const PluginFieldCollection* fc, TensorRTPhase) noexcept override {
        int64_t channels = 0;
        float scale = 1.f;
        for (int32_t k = 0; fc && k < fc->nbFields; ++k) {
            const PluginField& f = fc->fields[k];
            if (f.data && !std::strcmp(f.name, "channels")) channels = static_cast<int64_t>(number(f));
            if (f.data && !std::strcmp(f.name, "scale")) scale = static_cast<float>(number(f));
        }
        return channels > 0 ? new (std::nothrow) WeightedSumPlugin(channels, scale) : nullptr;  // nullptr: refuse bad attributes
    }
    const PluginFieldCollection* getFieldNames() noexcept override { return &collection_; }
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }

private:
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
};

REGISTER_TENSORRT_PLUGIN(WeightedSumCreator);
}  // namespace example_layouts
