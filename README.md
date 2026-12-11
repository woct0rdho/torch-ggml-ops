# torch-ggml-ops

This package provides PyTorch bindings of GGML operators with quantized weights: dense MMQ, batched MMQ, grouped MMQ. All ops support gradients on input activations and `torch.compile(fullgraph=True)`. See https://github.com/woct0rdho/transformers5-qwen3.5-recipe for example usage.

All ops support bf16 input activations.

The kernels are tested on Strix Halo (gfx1151), and they should also work on RDNA3 GPUs. More work is needed to support other GPUs.

The kernel parameters are tuned for weight shapes of Qwen3.5-35B-A3B, DeepSeek-V4-Flash, and Qwen3.8-Flash-Next, with typical context lengths. An autotune system is possible but not yet implemented.

The forward kernels use int8 WMMA, following llama.cpp . The GGUF format is only optimized for forward where each matmul tile requires only one scale, but when doing backward each matmul tile crosses multiple quantized rows and requires multiple scales. So we do not use int8 WMMA, but dequantize each tile to bf16 and run bf16 WMMA. This is still faster and saves VRAM compared to dequantizing the whole weights to bf16.

The backward kernels are implemented with CK Tile, and it should be straightforward to port them to CuTe on Nvidia GPUs.

## Installation

The C++ extension uses Python 3.10 ABI3 and libtorch 2.10 stable ABI. It requires PyTorch >= 2.10 . Build the public kernel bundle with ROCm and PyTorch in the current environment, and install in place:

```bash
pip install --no-build-isolation --no-deps -e .
```

Build the full kernel bundle, including non-public kernels for testing and benchmarking:

```bash
python -m tools.build_kernels --target all
```

Run the test suite:

```bash
pytest tests/
```

Run the GGTensile codegen line coverage test, which combines coverage from all test workers:

```bash
pytest tests/ggtensile -n 8 --cov=tools/ggtensile --cov-fail-under=100
```

Benchmark any two targets (`baseline`, `mmq:hip`, `mmq:ggtensile`, `mmb:hip`) on an operation:

```bash
python -m bench.benchmark --operation dense_fwd --target baseline --target mmq:ggtensile --model-family qwen --output /tmp/bench.json
```

## Expert distribution prior

When optimizing grouped MMQ, you need to know the model and the dataset. By definition, a grouped MMQ kernel's running time depends on the input expert partition. We fit a prior distribution of expert partitions from the model and the dataset, and use the median time over the distribution as the optimization target, see `docs/expert_distribution_prior.md`.

## MMB prepacked kernels

MMB kernels dequantize the weights to bf16 in both fwd and bwd. On RDNA3/3.5, int8 WMMA has the same speed (not 2x) as bf16 and different overheads, so MMB can be faster than MMQ. They also use prepacked weight layouts for faster loading.

## GGTensile

GGTensile is an ongoing work to apply Tensile-like asm-level optimization on MMQ kernels. We already see it's faster than HIP in many cases.
