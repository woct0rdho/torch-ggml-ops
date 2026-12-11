# Kernel bundle, catalogs, and public launch architecture

## Purpose

This document defines how selected kernels across all categories (`mmq:hip`, `mmq:ggtensile`, and `mmb:hip`) are catalogued, compiled into a deterministic gfx1151 bundle, launched by the public PyTorch API, and exercised orthogonally by tests and benchmarks.

The public compute path is exact-key only for MMQ (`dense`, `batched`, `grouped`, `grouped_pair`) and batch-range keyed for prepacked MMB (`grouped`, `grouped_pair`). When both `mmq:ggtensile` and `mmq:hip` cover an exact MMQ key, public selection currently chooses `mmq:ggtensile` at bundle-generation time. Direct launchers in `tools/` allow `tests/` and `bench/` to run every category orthogonally through one shared launch-plan and ABI mechanism.

## Repository and package boundaries

- `torch_ggml_ops/` - wheel-packaged runtime only: public API, autograd wrappers, MMB weight prepack/unpack, generated deployment tile/split-K records (`_deployment_records.py`), compiled `_C.abi3.so`, typing stub `_C.pyi`, and public `kernels/gfx1151/*.hsaco` artifacts. Never imports from `tools/`, `bench/`, or `tests/`.
- `csrc/` - native C++ extension and device kernel headers: `extension.cu`, `validation.cuh`, `routes_dense.cuh`, `routes_grouped.cuh`, `bundle.{h,cpp}`, `bundle_loader.{h,cpp}`, generated `generated/bundle_table.cuh`, plus device headers (`common/`, `mmq/`, `mmb/`).
- `tools/` - repo-only shared infrastructure (not packaged into wheels): canonical schema (`schema.py`), quant metadata (`quant_formats.py`), single-source-of-truth catalogs (`catalogs.py`, `configs/`), HIP wrapper codegen (`hip_wrapper_codegen.py`), GGTensile codegen (`ggtensile/`), unified launch geometry (`launch_plan.py`), kernel ABIs (`abi.py`), HIP runtime loader (`hip_runtime.py`), bundle codegen & cached builder (`bundle_codegen.py`, `build_kernels.py`), problem cases & synthetic inputs (`cases.py`, `case_data.py`), unified direct launcher (`direct_launcher.py`), external numerical oracle (`correctness.py`), test runner (`public_runner.py`), and linters/auditors (`check_headers.py`, `check_cpp_style.py`, `audit_doc_kernels.py`).
- `bench/` - prepared-kernel benchmarking only (`benchmark.py`, `baseline.py`, `timing.py`). Depends only on `tools/`. Never imports from `tests/` and never performs correctness checks.
- `tests/` - correctness, invariant, and codegen test suite. Never imports from `bench/`.

## Public API architecture

The allocating, autograd-capable Python functions exported by `torch_ggml_ops` are:

```python
torch_ggml_ops.mmq(input, packed_weight, quant_type, out_features)
torch_ggml_ops.batched_mmq(input, packed_weight, quant_type, out_features)
torch_ggml_ops.grouped_mmq(
    input, packed_weight, expert_indices, expert_offsets, quant_type, out_features
)
torch_ggml_ops.grouped_mmq_pair(
    input,
    first_packed_weight,
    second_packed_weight,
    expert_indices,
    expert_offsets,
    quant_type,
    out_features,
)
torch_ggml_ops.grouped_mmb_prepacked(
    input, prepacked_weight, expert_indices, expert_offsets, quant_type, out_features
)
torch_ggml_ops.grouped_mmb_prepacked_pair(
    input,
    first_prepacked_weight,
    second_prepacked_weight,
    expert_indices,
    expert_offsets,
    quant_type,
    out_features,
)
```

Load-time weight layout conversion for prepacked MMB:

```python
torch_ggml_ops.prepack_mmb_weight(
    packed_weight, quant_type
)  # [..., out, packed_row] -> [..., bytes_per_expert]
torch_ggml_ops.unpack_mmb_weight(
    prepacked_weight, quant_type, out_features, in_features
)
```

Allocation-free dense MMQ entry points (for enclosing custom autograd functions):

```python
torch_ggml_ops.mmq_inplace(
    input, packed_weight, quant_type, out_features, output, workspace
)
torch_ggml_ops.mmq_grad_input_inplace(
    grad_output, packed_weight, quant_type, in_features, grad_input
)
```

All functional ops preserve PyTorch autograd for `input`, trace cleanly under `torch.compile(fullgraph=True)`, and treat weights and routing metadata as non-differentiable. Paired autograd (`grouped_mmq_pair`, `grouped_mmb_prepacked_pair`) always invokes the fused paired backward kernel. When only one output receives a cotangent, Python supplies an explicit zero tensor for the unused branch.

The extension registers only private, allocation-free native operators (`csrc/extension.cu`):
- `_mmq_launch`, `_mmq_grad_input_launch`, `_mmq_grad_input_split_launch`, `_mmq_grad_input_split_reduce_launch`
- `_batched_mmq_launch`, `_batched_mmq_grad_input_launch`
- `_grouped_mmq_launch`, `_grouped_mmq_grad_input_launch`, `_grouped_mmq_pair_launch`, `_grouped_mmq_pair_grad_input_launch`
- `_grouped_mmb_prepacked_launch`, `_grouped_mmb_prepacked_grad_input_launch`, `_grouped_mmb_prepacked_pair_launch`, `_grouped_mmb_prepacked_pair_grad_input_launch`

### Python allocation and authoritative C++ validation

`torch_ggml_ops/ops.py` allocates outputs, Q8_1 workspaces, split-K partial buffers, and device row-task banks from `torch_ggml_ops/_contract.py` and `torch_ggml_ops/_deployment_records.py`, then delegates directly to the private native operators without duplicating validation in Python.

Workspace and task-bank formulas:
- Dense and batched Q8_1 workspace: `input.numel() // 128 * 144` bytes.
- Routed grouped Q8_1 workspace: `input.numel() // 128 * 144 + 128 * 144` bytes (includes the 128-block guard tail for fragment-activation loaders such as Q2_0).
- Device row-task bank capacity: `(rows - min(rows, route_entries)) // row_task_rows + min(rows, route_entries)` (zero-length tensors when a grouped MMQ deployment uses serial ownership).

`csrc/validation.cuh` is the single authority for validating device placement, dtypes, contiguity, pointer alignment, ranks, shapes, route bounds, workspace/task sizes, and exact deployment membership before any GPU kernel launches. Native code never copies, repairs shapes, allocates tensors, or falls back to another kernel.

## Single-source-of-truth catalogs

Normalized configuration files under `tools/configs/` and `tools/ggtensile/configs/`:
- `tools/configs/workloads.json` - model families, expert counts, group counts, and batch row sizes per problem shape.
- `tools/configs/hip_kernels.json` - build specs for all 164 catalogued HIP kernels (141 MMQ + 23 MMB), maintained in strict 1:1 correspondence with symbols referenced by the HIP catalogs.
- `tools/configs/catalog_mmq_hip.json` - fastest `mmq:hip` kernel per exact shape (`dense`, `batched`) and per routed rule (`grouped`, `grouped_pair`).
- `tools/configs/catalog_mmb_hip.json` - fastest `mmb:hip` kernel per `(operation, quant_type, n, k, m_min, m_max)`.
- `tools/ggtensile/configs/mmq_*_catalog.json` - fastest `mmq:ggtensile` kernel per exact problem key.

`tools/catalogs.py` loads all catalogs and exposes orthogonal selection (`select_kernel(key, category, route_entries=...)`) as well as public MMQ resolution (`public_mmq_deployments()`).

### Public bundle inventory

The public wheel ships 270 independently loadable gfx1151 `.hsaco` code objects in `torch_ggml_ops/kernels/gfx1151/`:

| Artifact class | Count |
| --- | ---: |
| Q8_1 activation producers (`f32_d4`, `f16_d4s4`, `f16_d2s6`) | 3 |
| Grouped row-task setup (`grouped_row_task_setup`) | 1 |
| Dense split-K reduction (`dense_bwd_split_k_reduce`) | 1 |
| GGTensile MMQ kernels (148 exact deployments) | 148 |
| HIP MMQ kernels (serving 301 HIP-only exact deployments) | 94 |
| HIP prepacked MMB kernels (23 catalog entries) | 23 |

All 270 symbols share one generated symbol table (`kKernelSymbols`) in `csrc/generated/bundle_table.cuh`, which also defines `kQuantLayouts` (all 15 GGML formats), strictly sorted `kMmqDeployments` (449 exact records, looked up via `std::lower_bound`), and `kMmbDeployments` (23 range-keyed records). `csrc/bundle.cpp` launches every deployment uniformly from its generated record with zero implementation-specific branching through a lock-free per-device kernel cache in `csrc/bundle_loader.cpp`: HIP and GGTensile kernels share identical positional ABIs across all operations (including the unified 14-argument `GROUPED_PAIR_FWD_ROW_TASK_ABI`). Both `csrc/bundle_loader.cpp` and `tools/hip_runtime.py` automatically opt into >48 KiB dynamic LDS via `hipFuncAttributeMaxDynamicSharedMemorySize` whenever a launch requests it.

## Build and packaging pipeline

`tools/build_kernels.py` is the single kernel builder for HIP MMQ, HIP MMB, GGTensile MMQ, and runtime support kernels:

```bash
# Build public wheel bundle (270 kernels) and regenerate C++/Python tables:
python -m tools.build_kernels --target public

# Build complete catalog cache (all 317 kernels, including non-public HIP kernels):
python -m tools.build_kernels --target all

# Verify generated tables, public bundle, and cache freshness without rebuilding or writing build/kernel_sources/:
python -m tools.build_kernels --target all --check

# Reproducibility check (compiles twice and compares ELF bytes):
python -m tools.build_kernels --target public --verify-reproducible
```

Build properties:
- Content-addressed cache in `build/kernels/gfx1151/` keyed on rendered wrapper/assembly source, per-family device headers (`csrc/common/`, `csrc/mmq/`, `csrc/mmb/`), compiler flags (including `-mno-wavefrontsize64`), and compiler/assembler version.
- All temporary build files live under `build/.staging/` and are deleted after each build.
- Every `.hsaco` is verified via `llvm-readelf` for ELF magic, `gfx1151` flags, and exact single exported global function symbol.
- `setup.py` builds the public bundle during `build_ext`, keeps `package_dir={"": "."}` and `packages=["torch_ggml_ops"]` so editable installs emit a plain `.pth` file compatible with `ty` in external projects, and packages only `torch_ggml_ops/` (never `tools/`, `bench/`, or `tests/`). Source distributions are not supported.

## Exact public compatibility

`M`, `N`, and `K` are exact problem coordinates: `M` is the row/token count, `N` is `out_features`, and `K` is `in_features` in both directions. Forward computes `[M,K] @ [N,K]^T -> [M,N]`. Backward computes `[M,N] @ [N,K] -> [M,K]`.

### Dense MMQ (`mmq`, `mmq_inplace`, `mmq_grad_input_inplace`)

GGTensile serves the keys below. Additional deployed dense keys (Q2_0, Q4_0, Q5_0, IQ4_NL, IQ4_XS, extra shapes of Q3_K/Q4_K/Q5_K/Q6_K/Q8_0, and split-K Q5_K LM-head keys) are served by `mmq:hip` through the same exact table.

| Direction | Quant type | GGTensile exact `(M,N,K)` keys |
| --- | --- | --- |
| Forward | Q3_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(8192,2048)}` |
| Forward | Q4_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512),(2048,4096),(8192,2048)}` |
| Forward | Q5_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512)}` |
| Forward | Q6_K | `(64,248320,2048)`, `(128,248320,2048)`, `(256,248320,2048)` |
| Forward | Q8_0 | `M in {2048,8192,32768}` with `(N,K)` in `{(1024,4096),(32768,1024),(512,4096),(4096,8192),(2048,4096),(4096,2048)}`, `M in {32,64,128,256,512}`, `(N,K)=(129280,4096)` |
| Backward | Q3_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(8192,2048)}` |
| Backward | Q4_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512),(2048,4096),(8192,2048)}` |
| Backward | Q5_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512)}` |
| Backward | Q6_K | `(64,248320,2048)`, `(128,248320,2048)`, `(256,248320,2048)` |
| Backward | Q8_0 | `M in {2048,8192,32768}` with `(N,K)` in `{(512,4096),(1024,4096),(2048,4096),(4096,2048),(4096,8192),(32768,1024)}`, `M in {32,64,128,256,512}`, `(N,K)=(129280,4096)` |

### Routed grouped MMQ (`grouped_mmq`, `grouped_mmq_pair`)

Routed inputs have shape `[R, K]`, packed weights `[E, N, packed_row_bytes]` (`1 <= E <= 4096`), and route tensors `expert_indices` (`int64[G]`) and `expert_offsets` (`int32[G]`) with `1 <= G <= E`.

| Direction | Quant type | Exact support |
| --- | --- | --- |
| Forward | Q4_K, Q5_K, IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(2048,512)` |
| Forward | Q2_K | `R in {12288,49152,196608}`, `(N,K)=(4096,2048)` |
| Forward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)` in `{(2560,640),(640,2560)}` |
| Paired forward | IQ2_S, Q3_K, IQ2_XXS | `R in {16384,65536,262144}`, `(N,K)=(512,2048)` |
| Paired forward | IQ2_XXS | `R in {12288,49152,196608}`, `(N,K)=(2048,4096)` |
| Paired forward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)=(640,2560)` |
| Backward | Q4_K, Q5_K, IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(2048,512)` |
| Backward | Q2_K | `R in {12288,49152,196608}`, `(N,K)=(4096,2048)` |
| Backward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)=(2560,640)` |
| Paired backward | Q3_K, IQ2_S, IQ2_XXS | `R in {16384,65536,262144}`, `(N,K)=(512,2048)` |
| Paired backward | IQ2_XXS | `R in {12288,49152,196608}`, `(N,K)=(2048,4096)` |
| Paired backward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)=(640,2560)` |

### Batched MMQ (`batched_mmq`)

Batched input has shape `[..., groups, K]`, packed weight `[groups, N, packed_row_bytes]`, and output `[..., groups, N]`. The API takes explicit `(input, packed_weight, quant_type, out_features)` and dispatches against `(operation, quant_type, groups, tokens, N, K)`.

| Direction | Quant type | Groups | Exact support |
| --- | --- | ---: | --- |
| Forward | Q8_0 | 8 | Tokens in `{2048,8192,32768}`, `(N,K)=(1024,4096)` |
| Backward | Q8_0 | 8 | Tokens in `{2048,8192,32768}`, `(N,K)=(1024,4096)` |

### Prepacked grouped MMB (`grouped_mmb_prepacked`, `grouped_mmb_prepacked_pair`)

Prepacked MMB weights have shape `[E, bytes_per_expert]` as produced by `prepack_mmb_weight(packed_weight, quant_type)` for `IQ2_XXS` (16), `IQ2_XS` (17), `IQ3_XXS` (18), and `IQ2_S` (22). Bodies are task-bank driven and support arbitrary positive `R` within the matching `[m_min, m_max]` catalog entry:

| Direction | Quant type | `(N,K)` | Batch range split |
| --- | --- | --- | --- |
| Forward | IQ2_S, IQ2_XS | `(2048,512)` | `R <= 65536` (`mt1`) vs `R > 65536` (`mt2`) |
| Forward | IQ3_XXS | `(2048,512)` | any `R` (`t256 nt8 mt1`) |
| Backward | IQ2_S, IQ2_XS, IQ3_XXS | `(2048,512)` | `R <= 32768` (`mt1`) vs `R > 32768` (`mt2`) |
| Paired forward | IQ2_S, IQ2_XS, IQ2_XXS | `(512,2048)` | `R <= 65536` (`mt1`) vs `R > 65536` (`mt2`) |
| Paired backward | IQ2_S, IQ2_XS, IQ2_XXS | `(512,2048)` | `R <= 65536` (`mt1`, `t256 nt8`) vs `R > 65536` (`mt2`) |

## Benchmarking and verification gates

Benchmarks (`python -m bench.benchmark`) compare any two distinct targets from `{baseline, mmq:hip, mmq:ggtensile, mmb:hip}` on prepared inputs (weight dequantization, activation quantization, prepacking, route setup, and output allocation stay outside the timed window). Correctness is verified strictly in `tests/`, never inside `bench/`.

Standard verification commands:
- `ruff check . && ruff format --check . && ty check`
- `python -m tools.check_headers`
- `python -m tools.check_cpp_style`
- `python -m tools.audit_doc_kernels --strict`
- `python -m tools.build_kernels --target all --check`
- `pytest tests/ggtensile -n 8 --cov=tools/ggtensile --cov-fail-under=100`
- `pytest tests/`
