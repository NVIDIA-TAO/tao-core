// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A complete TensorRT plugin to start from: ExampleSoftClip, y = x / (1 + |x| / limit), element by element.
//
// The operation is trivial on purpose; the plumbing is what to copy. It builds for TensorRT 10.3 to 10.16 (IPluginV3).
// To write your own: rename kName, change the attributes, getOutputShapes, the formats and types, and the kernel.
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "NvInfer.h"
#include "NvInferPlugin.h"

// A named namespace: kernels in an anonymous one do not compile together with `using namespace nvinfer1`.
namespace example {
using namespace nvinfer1;

constexpr char kName[] = "ExampleSoftClip";  // the ONNX node's op_type
constexpr char kVersion[] = "1";             // what the ONNX parser looks for by default
constexpr int kThreads = 256;

// ---- The kernel: T is float or __half; the arithmetic is in float ----
template <typename T>
__global__ void __launch_bounds__(kThreads) softClip(const T* __restrict__ x, T* __restrict__ y, int64_t n,
                                                     float inverseLimit) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float v = static_cast<float>(x[i]);
    y[i] = static_cast<T>(v / (1.f + fabsf(v) * inverseLimit));
}

template <typename T>
int32_t launch(const void* x, void* y, int64_t n, float limit, cudaStream_t stream) {
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    softClip<T><<<blocks, kThreads, 0, stream>>>(static_cast<const T*>(x), static_cast<T*>(y), n, 1.f / limit);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;  // no synchronization: TensorRT owns the stream
}

// ---- The plugin: one class with the three V3 capabilities ----
class ExamplePlugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                            public IPluginV3OneRuntime {
public:
    explicit ExamplePlugin(float limit) : limit_(limit), cacheId_("limit" + std::to_string(limit)) {}
    ExamplePlugin(const ExamplePlugin& other) : ExamplePlugin(other.limit_) {}

    // IPluginV3
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ExamplePlugin(*this); }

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
    int32_t getOutputShapes(const DimsExprs* in, int32_t nIn, const DimsExprs*, int32_t, DimsExprs* out, int32_t,
                            IExprBuilder&) noexcept override {
        if (nIn != 1) return 1;
        out[0] = in[0];  // another size: name the builder and set out[0].nbDims, out[0].d[k] = builder.constant(8)
        return 0;
    }
    bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* io, int32_t,
                                   int32_t) noexcept override {
        const PluginTensorDesc& d = io[pos].desc;  // look at io[0..pos] only: the later ones are not set yet
        if (d.format != TensorFormat::kLINEAR) return false;
        if (pos == 0) return d.type == DataType::kFLOAT || d.type == DataType::kHALF;
        return d.type == io[0].desc.type;
    }
    int32_t configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*,
                            int32_t) noexcept override {
        return 0;
    }
    // Without an ID (nullptr) the plugin is timed again in every build. It must change with every attribute.
    const char* getTimingCacheID() noexcept override { return cacheId_.c_str(); }

    // Runtime
    int32_t onShapeChange(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) noexcept override {
        return 0;
    }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* x, void* const* y, void*,
                    cudaStream_t stream) noexcept override {
        int64_t n = 1;
        for (int k = 0; k < in[0].dims.nbDims; ++k) n *= in[0].dims.d[k];
        if (n == 0) return 0;
        return in[0].type == DataType::kHALF ? launch<__half>(x[0], y[0], n, limit_, stream)
                                             : launch<float>(x[0], y[0], n, limit_, stream);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    const PluginFieldCollection* getFieldsToSerialize() noexcept override {  // what createPlugin gets back at load
        fields_.assign(1, PluginField("limit", &limit_, PluginFieldType::kFLOAT32, 1));
        collection_.nbFields = static_cast<int32_t>(fields_.size());
        collection_.fields = fields_.data();
        return &collection_;
    }

private:
    float limit_;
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

class ExampleCreator final : public IPluginCreatorV3One {
public:
    ExampleCreator() {
        fields_.emplace_back("limit", nullptr, PluginFieldType::kFLOAT32, 1);
        collection_.nbFields = static_cast<int32_t>(fields_.size());
        collection_.fields = fields_.data();
    }
    IPluginV3* createPlugin(const char*, const PluginFieldCollection* fc, TensorRTPhase) noexcept override {
        float limit = 1.f;
        for (int32_t k = 0; fc && k < fc->nbFields; ++k) {
            const PluginField& f = fc->fields[k];
            if (f.data && !std::strcmp(f.name, "limit")) limit = static_cast<float>(number(f));
        }
        return limit > 0.f ? new (std::nothrow) ExamplePlugin(limit) : nullptr;  // nullptr: refuse bad attributes
    }
    const PluginFieldCollection* getFieldNames() noexcept override { return &collection_; }
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }

private:
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
};

REGISTER_TENSORRT_PLUGIN(ExampleCreator);
}  // namespace example
