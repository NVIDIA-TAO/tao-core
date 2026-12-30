# inspect: know the model before changing it

## What it does and why

Inspect lists what the model is made of: its modules, the ONNX ops it exports to, which input axes are
dynamic, how many parameters and FLOPs it has, and which ops TensorRT may not run. Do it first, because the
answers decide the rest of the gear: an op TensorRT cannot parse means a graph rewrite or a plugin before any
engine exists; a model whose weights alone exceed the device memory cannot fit by quantization; a model whose
time is in attention needs different precision choices than a convolutional one.

## When it runs

Once per model, before [baseline](../baseline/README.md). Again for each student a search proposes, because
a smaller member of a family can export to different ops.

## Inputs and outputs

- In: the checkpoint and its model configuration; the request's `deployment` block (device, runtime, batch).
- Out: a short record: parameter count and size per dtype, FLOPs per sample at the deployment resolution, the
  module types that hold most parameters, the ONNX op histogram, the dynamic axes, any op on the TensorRT
  limits list, and the device memory needed for the weights.

**KHAI today: not built yet.** No KHAI step inspects a model. The closest records are `export.json`
(`khai.export.v1`: every graph's typed inputs and outputs, with a name for each dynamic dimension) and
`engine.json` (`khai.engine.v1`: the engine's layers by precision), both written after export or compile.

## Procedure

**1. Parameters and size (PyTorch).**

```python
import collections, torch

model.eval()
params = sum(p.numel() for p in model.parameters())
by_dtype = collections.Counter()
for p in model.parameters():
    by_dtype[p.dtype] += p.numel() * p.element_size()
by_type = collections.Counter()
for module in model.modules():
    own = sum(p.numel() for p in module.parameters(recurse=False))
    if own:
        by_type[type(module).__name__] += own
print(f"{params / 1e6:.1f} M parameters", {str(k): f"{v / 2**20:.0f} MiB" for k, v in by_dtype.items()})
print(by_type.most_common(8))
```

**2. FLOPs at the deployment shape.** `torch.utils.flop_counter.FlopCounterMode` (PyTorch 2.1 and later)
counts matmul and convolution FLOPs of one forward pass:

```python
from torch.utils.flop_counter import FlopCounterMode

x = torch.randn(1, 3, 224, 224, device="cuda")   # the deployment resolution
with torch.no_grad(), FlopCounterMode(display=False) as counter:
    model(x)
print(f"{counter.get_total_flops() / 1e9:.2f} GFLOP per sample")
```

FLOPs and bytes give the arithmetic intensity that the roofline in
[cuda-optimization-workflow](../../gpu-kernels/cuda-optimization-workflow.md) compares with the GPU.

**3. ONNX ops and dynamic axes.** Export once ([export](../export/README.md)), then:

```bash
polygraphy inspect model model.onnx --show layers      # inputs, outputs, every node
python3 - <<'EOF'
import collections, onnx
m = onnx.load("model.onnx", load_external_data=False)
print("opset", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
print(collections.Counter(n.op_type for n in m.graph.node).most_common())
for i in m.graph.input:
    print(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
EOF
```

A `dim_param` (a name such as `batch`) is a dynamic dimension; a number is static.

**4. Can TensorRT parse it?** On the deploy image (TensorRT 10.16):

```bash
trtexec --onnx=model.onnx --skipInference --verbose 2>&1 | tee parse.log
```

Look for `getPluginCreator() could not find Plugin <op>` (no importer and no plugin) and for
`must be an initializer` (fold constants first). Check unusual ops against
[tensorrt-plugins](../compile/tensorrt-plugins.md), which lists the limits that often hit vision models
(Resize modes, TopK `K`, ScatterND reductions, GridSample, DeformConv).

## Settings and methods that change it

- The model configuration's export section: `export.opset_version` (default 17 in `ExportConfig`; SigLIP2
  needs at least 14), `export.batch_size` (`-1` asks for a dynamic batch axis), `input_height` and
  `input_width` (`khai/core/cv/config/common/common_config.py`, `config/models/siglip2/deploy.py`).
- SigLIP2's `encoder_type` (`combined` or `separate`) decides whether one graph or a vision and a text graph
  are exported, so it changes what you inspect.
- `compile.tensorrt` takes one dynamic axis only, the batch (`BatchRange`); any other dynamic axis must be
  fixed before compile.

## What to check

- Weights in FP16 fit the device with room for activations at the deployment batch.
- Every ONNX op parses with the deploy image's TensorRT; record the ones that need a rewrite.
- Exactly the batch axis is dynamic; channel and spatial axes are static for a fixed-resolution model.
- The ops that will dominate time (convolutions, attention, large matmuls) and those likely to be precision
  sensitive (Softmax, Sigmoid, normalization, large reductions).

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Parameter count differs from the model card | frozen or tied weights counted twice, or buffers counted | count `parameters()` once; `model.buffers()` are separate |
| FLOP counter reports 0 for some modules | custom ops or fused kernels it does not know | count those by hand from their shapes |
| `onnx.load` fails on a large model | weights in external data files | keep the `.data` files next to the `.onnx`; `load_external_data=False` reads the graph only |
| Many dynamic axes in the ONNX file | export with every axis dynamic | export with only the batch dynamic ([export](../export/README.md)) |
| Parse error on one op | op or attribute outside TensorRT's support | rewrite in PyTorch and re-export, or see [optimize-kernel](../optimize-kernel/README.md) for a plugin |
