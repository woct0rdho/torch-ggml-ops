# Exact MMQ kernel bundle and public launch design

## Purpose

This document defines how the selected GGTensile MMQ kernels and the selected HIP kernels are turned into a deterministic gfx1151 bundle and launched by the public Python API. Kernel construction, physical planning, search, and performance promotion are documented in `ggtensile_plan.md` and the format-specific experiment records.

The public compute path is exact-key only. A problem whose key a GGTensile catalog carries is served by that kernel and every other deployed problem by its HIP kernel, and the resolution is baked into the generated table at build time, so a launch never picks a kernel from the shape at runtime. There is no nearby-shape selection, heuristic dispatch, online tuning, prepared-weight path, dense shadow, or implicit native allocation.

## Public API architecture

The allocating, autograd-capable Python functions are:

```python
torch_ggml_ops.mmq
torch_ggml_ops.grouped_mmq
torch_ggml_ops.grouped_mmq_pair
torch_ggml_ops.fixed_grouped_mmq
torch_ggml_ops.grouped_mmb_prepacked
torch_ggml_ops.grouped_mmb_prepacked_pair
```

One load-time function turns a weight bank into the layout the prepacked family reads:

```python
torch_ggml_ops.prepack_mmb_weight      # [..., out, packed_row] -> [..., bytes_per_expert]
torch_ggml_ops.unpack_mmb_weight       # the exact inverse, for a check or a rewrite
```

They retain PyTorch autograd for the input tensor. Packed weights and route metadata are nondifferentiable. Paired autograd always uses the fused paired input-gradient kernel, including when one output has no cotangent. Python supplies an explicit zero cotangent for the unused projection.

Two ordinary-MMQ functions expose allocation-free execution to enclosing custom autograd functions:

```python
torch_ggml_ops.mmq_inplace
torch_ggml_ops.mmq_grad_input_inplace
```

Both mutate caller-owned destination tensors and return `None`. `mmq_inplace` also mutates its caller-owned Q8_1 workspace. They do not install autograd edges. Tensor operands may be contiguous nonzero-storage-offset views when their effective data pointers satisfy the required alignment. Native validation remains authoritative.

There are deliberately no public dispatcher operators with these names. Direct legacy calls such as `torch.ops.torch_ggml_ops.mmq` are unsupported. The extension registers only private, allocation-free launch operators:
- `_mmq_launch` and `_mmq_grad_input_launch`.
- `_grouped_mmq_launch` and `_grouped_mmq_grad_input_launch`.
- `_grouped_mmq_pair_launch` and `_grouped_mmq_pair_grad_input_launch`.
- `_fixed_grouped_mmq_launch` and `_fixed_grouped_mmq_grad_input_launch`.

### Python allocation and autograd

`torch_ggml_ops/mmq_cuda.py` derives output and temporary sizes directly from tensor dimensions, allocates every tensor explicitly, and calls one private launch operator. The native operators allocate no tensors.

Forward activation workspaces hold Q8_1 blocks and use:

```text
workspace_bytes = input.numel() / 128 * 144
```

for every valid exact key. Paired Q3_K forward allocates 64-row device tasks. Paired IQ2_S forward allocates 64-row tasks. Their explicit capacity is:

```text
ceil(aggregate_rows / task_rows) + route_entries
```

Serial paired routes receive zero-length task tensors. Output, workspace, task-count, task-expert, and task-range tensors are all visible to the private native launch.

`torch_ggml_ops/mmq_autograd.py` owns the custom autograd functions. Backward passes autograd-owned cotangents directly to the native input-gradient kernels. It does not insert a copy or transpose. Cotangents may be aligned contiguous views, and native validation rejects invalid layouts rather than repairing them.

Python allocation is intentionally not a capability check. An unsupported request may allocate derived tensors first. The native launch validates the complete contract and exact deployment key before launching any GPU kernel.

### Native validation boundary

C++ is authoritative for:
- CUDA/HIP device placement and same-device relationships.
- BF16 activation/gradient/output dtypes.
- uint8 packed-weight and workspace dtypes.
- int64 expert indices and int32 offsets/tasks.
- exact ranks, physical packed shapes, logical output shapes, and element counts.
- contiguous layout. Storage offset itself is unrestricted.
- required effective-pointer alignment.
- positive and bounded dimensions.
- exactly 256 physical experts and 1-256 route entries for routed kernels.
- exact operation, quant type, `M`, `N`, and `K` deployment membership.
- exact row-task ownership, task size, and capacity.

Every failure occurs before quantization, task setup, or multiply launch. Native code never inserts a copy, creates a workspace, repairs a shape, or substitutes a kernel for the selected one.

### The prepacked family

`grouped_mmb_prepacked` and `grouped_mmb_prepacked_pair` are the prepacked category's public surface. They take the same argument list as `grouped_mmq` and `grouped_mmq_pair` - the routed activation, one or two packed banks, the route, the quantization type and `out_features` - and differ in what the bank is: an MMB body reads a byte permutation of the canonical blocks rather than the blocks, so the caller prepacks at load time.

```python
prepacked = torch_ggml_ops.prepack_mmb_weight(packed_weight, quant_type)
output = torch_ggml_ops.grouped_mmb_prepacked(
    input, prepacked, expert_indices, expert_offsets, quant_type, out_features
)
```

The prepack is a permutation and nothing else: every canonical byte appears once, no value is requantized, the byte count is the canonical one, and one copy serves both directions. Its result is `[experts, bytes_per_expert]`, and a launch requires that rank, because the byte count alone cannot tell a prepacked bank from the canonical blocks it permutes - both are the same size. Passing the blocks straight in is therefore an error rather than a wrong answer. `quant_type` is the GGML quantization-type id in both functions, the same integer the MMQ surface takes, and the prepack dispatches on it - `IQ2_XXS` (16), `IQ2_XS` (17), `IQ3_XXS` (18) and `IQ2_S` (22) have a layout. A type without one fails closed, naming the types that have one.

The launch is one private operator per signature, exactly like MMQ's: `_grouped_mmb_launch`, `_grouped_mmb_grad_input_launch`, `_grouped_mmb_pair_launch` and `_grouped_mmb_pair_grad_input_launch`. The native code resolves the deployment record by key, validates the contract, fills the route's device task bank with the same `grouped_row_task_setup` artifact the MMQ row-task bodies use, and multiplies over it. Python allocates the outputs and the task bank - sized from the generated row-tile table - and calls the operator. It validates nothing, because a second copy of the contract could only disagree with the one that matters. Being an operator, a prepacked launch also traces: `torch.compile(fullgraph=True)` captures it like an MMQ launch.

The route, the row-task bank and the outputs are the shapes the MMQ surface uses. `expert_offsets` are the route's cumulative exclusive ends, the task capacity is `ceil(aggregate_rows / task_rows) + route_entries` for the row tile the selected catalog row declares, and the gradient accumulates a paired bank into one output in one launch.

The launch never reads the route back to the host, which is what keeps a layer's call off the synchronisation path: it costs one task-bank allocation and two kernel launches. One consequence is explicit: the setup kernel drops a group whose id is at or above the bank's expert count rather than failing, so a caller that builds routes against a bank it did not prepack should verify the bound once per route, off the launch path - `tools/mmq_hip_row_task.py` is where the direct tier does that. A paired forward whose downstream uses only one output still runs the fused graded body: autograd hands it a `None` cotangent and the function supplies an explicit zero.

Validation is the Python launcher's, and it fails closed on the same contract the native path enforces: device placement, BF16 activations and outputs, uint8 prepacked banks, int64 indices and int32 offsets, contiguity, two dimensions, a bank whose byte count is the row's, a route whose length matches, and a key the catalog serves at that batch. The row is resolved by `(operation, quant_type, out_features, in_features, rows)`, so a key that splits its batch range selects the body that serves that batch, exactly as the routed MMQ rules do.

`tools/mmb_kernels.py` owns the category: `MmbKernel`, the row invariants, `mmb_table()` and `select_mmb_kernel()`. It is repository-side because the wheel re-derives nothing from the shape at launch time: the bundle build turns the catalog into `kMMBDeployments`, the native record array, and into `MMB_ROW_TASK_TILES` in `torch_ggml_ops/deployment_records.py`, which is the only prepacked deployment data the wheel carries. A row is deployed when it is in the catalog and its artifact is in the bundle. `MMB_EXTRA_CATALOG` layers a screening table on top for a re-tune, and the selector never sees it, so a candidate is not deployable by accident.

## Selected inventory

All selected winners are loaded from the strict canonical catalogs in `tools/ggtensile/configs/mmq_*_catalog.json`.

The current public bundle contains 264 independently loadable artifacts, of which 250 are records of the host table and 14 are the prepacked family's artifacts:

| Artifact class | Count |
| --- | ---: |
| Q8_1 activation producers | 5 |
| Grouped row-task setup | 1 |
| Dense split-contraction reduction | 1 |
| Ordinary forward GGTensile | 50 |
| Ordinary backward GGTensile | 50 |
| Grouped forward GGTensile | 12 |
| Grouped paired forward GGTensile | 9 |
| Grouped backward GGTensile | 12 |
| Grouped paired backward GGTensile | 9 |
| Fixed grouped forward GGTensile | 3 |
| Fixed grouped backward GGTensile | 3 |
| HIP kernels | 95 |
| Prepacked MMB | 14 |

The 95 HIP kernels serve 301 exact records: 280 ordinary dense keys, the 15 routed Qwen3.8 Q2_0 keys, and the six routed IQ2_XXS keys of Qwen4-35B-A3B (three paired-forward and three paired-backward). The other 148 records are GGTensile artifacts.

The split-contraction Q5_K LM-head backward keys are among the ordinary dense records and select their partial-tile and reduction kernels through the same table.

The 14 prepacked artifacts are the MMB category's deployed rows. They are not records of the host table and no native launch names one, so they enter neither `csrc/generated/mmq_bundle_table.cuh` nor the symbol array - they ship in `kernels/gfx1151` as artifacts the Python launch resolves by symbol. One row is one body and one geometry, and a key may carry two rows when it splits its batch range.

Resolution happens once, at generation time: a problem whose key is in a GGTensile catalog is served by that kernel, and a deployed problem without one is served by its HIP kernel. Both catalogs stay the single source of truth for their own winner, and the rule prefers GGTensile even where the HIP kernel is currently faster. A launch is therefore one host-table lookup with no runtime arbitration. Every routed and fixed-group problem of the two migrated families has a GGTensile kernel, so for them the HIP-selected records are ordinary dense problems only. The Qwen3.8 Q2_0 routed family is HIP-only and is deployed through the routed rules of the same catalog.

A deployed split-contraction kernel is selected like any other HIP kernel. Its partial tiles and its reduction are two launches over buffers the Python layer allocates, which is what lets an enclosing compiled graph plan them. The public signatures are unchanged, and the C++ record carries the slice count, the reduction kernel index, and the slice width.

Two of the five Q8_1 producers are the grouped body that the F32_D4 and F16_D4S4 quantizers dispatch to while the activation row set is cache resident. The F16_D2S6 producer has no grouped body because its scale spans 64 values. The producer is part of the resolved record: a Q2_K problem takes F16_D2S6, a forward Q4_K or Q5_K problem takes F16_D4S4, and every other forward problem takes F32_D4. A backward problem consumes the BF16 gradient and quantizes nothing.

Each selected route stores one winner only. Artifact files use `<symbol>.hsaco`. Their names come from the canonical typed key. The deployment builder does not emit a manifest or record toolchain, source, object, code-object, or resource provenance. Benchmark medians, model names, rejected alternatives, and tuning heuristics are not deployment fields.

`csrc/generated/mmq_bundle_table.cuh` is generated directly from the typed inventory and contains:
- one ordered symbol array indexed by a numeric `MMQKernelIndex`.
- named indices for the seven setup artifacts.
- one exact deployment record per resolved problem, with the winning implementation and its activation producer.
- exact grid, workgroup, dynamic shared-memory request, ownership, row-task, and split-factor metadata, plus the split-contraction slice count, slice width, and reduction kernel.

The prepacked rows are generated into the same header as `kMMBDeployments`, and into `MMB_ROW_TASK_TILES` in `torch_ggml_ops/deployment_records.py`. A prepacked record is keyed by the shape and the batch range it serves rather than one batch, because its bodies are driven by the task bank: the record carries the kernel index, the grid and the row tile, and the native launch picks the most specific row that covers the batch. `tests/test_mmb_kernels.py` asserts both generated artefacts are a fresh render, so a stale build cannot be committed.

`torch_ggml_ops/deployment_records.py` is generated at the same time from the same resolution. It carries the device row-task tile and the split-contraction slice count of every record that has one, keyed by `(operation, quant_type, rows, out_features, in_features)`. The Python layer sizes its task banks and partial buffers from that table, so the allocation and the launch describe the same deployment. A missing key means the record is one launch over the route bank.

There is no generic `KernelNNN` runtime identity or tuning database.

## Build and package pipeline

`tools/mmq_deployment_bundle.py` is the build entry point. It is run as a module from the repository root, because `bench/` and `tools/` are repository scripts and are never packaged into the wheel. The builder:
- Loads every public canonical catalog from `tools/ggtensile/configs/` and the deployed HIP table from `tools/configs/hip_deployment.json`.
- Initializes every GGTensile writer serially and emits deterministic assembly.
- Assembles and links GGTensile sources for gfx1151, wave32, code-object v5.
- Compiles the five quantizers, row-task setup, the dense split-contraction reduction, the selected HIP kernels, and the prepacked family's deployed rows with HIP using deterministic compiler-unit settings.
- Verifies ELF target data and the single expected exported symbol.
- Generates operation/quant constants, the exact host table, the prepacked record array, and the Python record contract from the typed inventory and the prepacked catalog.
- Installs the complete set transactionally and removes stale artifacts.

Temporary object files are deleted and never packaged. A failed build removes its staging directory. Every invocation regenerates every public kernel. There is no incremental bundle stamp or freshness check.

A module goes where its caller is. Anything the public API needs to run - the prepacked layouts, the kernel category and its generated rows, the HIP module lifetime, the kernarg machine, the route-task bank and the autograd functions - lives in `torch_ggml_ops/`, because `tools/` and `bench/` are not in the wheel. Anything only the build, the screens, the tests or the benchmark needs - the catalogs as files, the wrapper emitters, the GGTensile writers, the kernel build, the case inventory and the deployment bundle - stays in `tools/` and `bench/`. A module both sides need is split rather than copied: the mechanism moves into the package and the repository keeps the data and the names, which is what `tools/mmb_kernels.py` does for the category and `tools/mmq_abi.py` does for the argument machine.

The build entry point is:

```bash
python -m tools.mmq_deployment_bundle --jobs 16
```

`setup.py build_ext`, wheel builds, and editable installs run the public bundle builder before compiling `_C.abi3.so`, then copy the exact public HSACO set into the wheel build tree. The public set is whatever the deployment table selects for the public keys, which is a GGTensile artifact for some keys and a HIP kernel for others, so a HIP kernel that serves a public key ships in the package. The separate HIP kernel build in `build/mmq_hip_kernels/` is the workspace those files are published from, not a second tier. Source distributions are not supported. HSACOs remain ignored by Git.

The HIP kernel build is a separate step. The HSACOs are ignored build outputs and are expected to be rebuilt on a new checkout or after a compiler/source change.

From the repository root, with the gfx1151 ROCm toolchain available:

```bash
python -m tools.build_mmq_hip_kernels --jobs 16
python -m tools.build_mmq_hip_kernels --check
```

Use `--force` when recovering from a stale or partially copied output directory:

```bash
python -m tools.build_mmq_hip_kernels --force --jobs 16
```

`--verify-reproducible` compiles the complete retained inventory twice, compares the resulting bytes, and installs the first build only after the comparison succeeds:

```bash
python -m tools.build_mmq_hip_kernels --verify-reproducible --jobs 16
```

The builder requires `hipcc` (or `--hipcc /path/to/hipcc`) and the matching `amdclang++`, `llvm-readelf`, `llvm-objdump`, and `llvm-objcopy` tools. `amdclang++` may be selected with `GGTENSILE_AMDCLANGXX`. The LLVM tools are normally found beside it or on `PATH`. The checked-in `csrc/mmq_core.cuh`, `csrc/ck/`, and `csrc/vendor/llama_cpp/` headers are the source inputs. No GPU is required to compile, although the device tests still require a compatible gfx1151 system and runtime.

Every header under `csrc/` is self-contained, so include order never matters and a translation unit includes exactly what it uses. `python -m tools.check_mmq_headers` compiles each header as its own translation unit and fails on a missing include, a missing include guard, or an unresolvable quoted include. Each HIP kernel includes only the family header that defines its body, so the generated translation units stay independent of each other. The three vendored `csrc/vendor/llama_cpp/mmq-*.cuh` templates are configuration fragments rather than headers: they expand against the `MMQ_*` settings and helpers that `mmq_core.cuh` defines before including them, and that header is their only include site.

`python -m tools.check_cpp_style` enforces the block convention that Composable Kernel and llama.cpp share on every checked-in C++/CUDA file: four spaces per block level, no tabs, no line shallower than its block level, and local includes before parent-directory includes. Line breaks, line width and vertical alignment are semantic choices and are not checked.

`python -m tools.audit_doc_kernels` re-resolves the `Kernel` column of every `docs/experiment_hip/` record through the deployment - exact key, routed rules, or the MMB category - and reports where a record's claim and the deployment disagree. `--strict` exits nonzero. A record can cover several operations, in which case a direction column picks the one per row, which is how the MMB record carries both directions in one table.

Both checkers are driven from `tests/`: `tests/test_mmq_headers.py`, `tests/test_cpp_style.py` and `tests/test_doc_kernels.py` assert the same functions their commands call, so the gates below are one session rather than a separate script run.

The inventory itself is data. `tools/configs/hip_deployment.json` names the body each exact key selects and lists the bodies the direct launchers use outside a key under `helpers`. `tools/configs/hip_kernel_catalog.json` holds the build parameters of exactly those bodies, one record per symbol. `tools/mmq_hip_kernel_spec.py` loads the two files and renders each wrapper. A candidate that no key selects is not built - the experiment records hold its screen - so adding a candidate means adding its record, and dropping a screen means deleting it.

A successful build atomically installs one bare-symbol file per kernel in that inventory under `build/mmq_hip_kernels/gfx1151/` and writes a freshness stamp there. The current launchers expect names such as `grouped_fwd_serial_q2_k_n4096_k2048_j32.hsaco`. Older prefixed files such as `torch_ggml_ops_mmq_gfx1151_v1_<symbol>.hsaco` do not satisfy lookup and are replaced by a current rebuild. `--check` exits nonzero when the inventory, stamp, compiler, or source inputs are stale.

`tools/configs/hip_deployment.json` is the single source of truth for the fastest HIP kernel of every problem: it names the body each exact key selects. Direct-kernel benchmark runners accept `--hip-root` for the directory containing the built kernel set. Tests and runners otherwise use `GGTENSILE_HIP_KERNEL_ROOT` when set, followed by `build/mmq_hip_kernels/gfx1151` when it is available. A HIP kernel is not a comparison artifact: it is the deployed kernel for every public key the GGTensile catalogs do not carry, and it is copied into the package for those keys. The kernel set also holds the bodies that serve non-public keys the experiment records measure, which is why it is built on its own.

## Runtime loading and launch

The installed layout is:

```text
torch_ggml_ops/
  _C.abi3.so
  kernels/gfx1151/
    <exact-symbol>.hsaco
    ...

# The HIP kernel set the deployment table publishes from:
build/mmq_hip_kernels/gfx1151/
  <kernel-symbol>.hsaco
  ...
```

`csrc/mmq_bundle_loader.cpp` locates `_C.abi3.so` with `dladdr` and resolves the kernel directory relative to the extension, independent of the process working directory. On first use of `(device, kernel index)`, it reads and retains the artifact bytes, loads the module, resolves the exact symbol, and caches the module/function. A mutex serializes first resolution.

`csrc/mmq_bundle.cpp` owns exact-record lookup and ABI argument packing, including the producer index and the dynamic shared-memory request (zero for a GGTensile record, whose artifact owns its LDS in the code object's group segment). Launch uses PyTorch's current stream and the grid/workgroup recorded for the exact route. Grouped serial routes replace the route-count grid dimension with the validated active route count. Static split ownership scales that same grid-Y route dimension by the exact split factor stored in the generated record. Paired packed-split kernels decode both route and split ownership from workgroup Y. Device row-task routes first launch the explicit setup artifact, then launch the exact multiply over bounded task slots. The task bank is a Python-owned buffer the caller passes in. A split-contraction dense backward writes FP32 partial tiles over the record's slice grid and a second launch reduces them into the BF16 gradient.

Artifact read, module load, symbol lookup, or launch failure is fatal and names the failing path or symbol. The loader never probes another artifact or invokes embedded arithmetic.

Both families load their artifacts through the extension, by symbol index, from the directory beside `_C.abi3.so`. The repository's direct tier is the other path: `tools/hip_module.py` loads a bare code object with the runtime API and packs its kernargs with `tools/mmq_abi.py`, and its roots are `GGTENSILE_HIP_KERNEL_ROOT` when it is set, the checkout's `build/mmq_hip_kernels/gfx1151` when the package is imported from one, and the package's own `kernels/gfx1151`. That is what `bench/` times and what a screen uses to run a candidate artifact no bundle record names. `kernel_root()`, `locate_kernel()` and `find_kernel()` in that module are its entry points.

### Two argument contracts, one launcher

Most families share one positional contract between the two implementations, and `tools/mmq_abi.py` states it once. That module is the single owner of the declarations, and the machine that turns a layout into a kernarg segment lives beside it in `tools/hip_module.py`, because the direct tier is what packs arguments in Python. The families that share one contract are: `FixedGroupedForward`, `FixedGroupedBackward`, `GroupedForward`, `GroupedBackward`, `GroupedBackwardPair`, the serial `GroupedForwardPair` and `Ordinary{Forward,Backward}` declare the same names, kinds and order as the GGTensile artifacts they may be swapped with.

One family does not. A `GroupedForwardPair` row-task kernel takes fourteen arguments from a GGTensile artifact - the task bank, then the expert count, the weight rows, the block count and the stride - and eleven from a HIP kernel, which takes the task bank, the activation rows and the stride. The difference is specialization, not capability: the HIP body is instantiated with its weight rows and block count as template constants, so those two runtime scalars, and the expert count they belong with, have nothing left to say. The same substitution appears elsewhere without a contract change, because the runtime argument stays in the ABI and is simply dead: `grouped_mmq_bf16_body` selects `fixed_shape ? fixed_* : runtime`, and every one of the eighteen deployed grouped-forward kernels pins both.

The kernarg buffer is positional and the driver does not compare it with the artifact, so a launcher that carries one list for both implementations writes the expert count into the activation-row slot and the weight rows into the qword that holds the expert stride. The launch then fails on the device with a memory-aperture violation rather than at packing time. The paired row-task launcher branches on the record's implementation for that reason, and a new kernel for an operation that until then only a GGTensile artifact served has to be checked against `tools/mmq_abi.py` the same way.

## Exact public compatibility

`M`, `N`, and `K` below are exact problem coordinates: `M` is the row count, `N` is the weight's `out_features` (its packed rows) and `K` is its `in_features` (the values per packed row), in both directions. Forward computes `[M,K] @ [N,K]^T -> [M,N]`. Backward computes the input gradient `[M,N] @ [N,K] -> [M,K]`. Both directions therefore list the same `(N,K)` for a quant type.

The table lists every GGTensile key. A deployed ordinary dense problem outside it, such as the Q2_0, Q4_0, Q5_0, IQ4_NL, and IQ4_XS matrices, the extra shapes of the shared quant types, and the chunked Q5_K LM-head keys, is served by the HIP kernel its key selects. The Qwen3.8 matrices widen the deployed set with `(N,K)` in `{(12288,2560),(6144,2560),(10240,2560),(640,2560),(2560,640),(512,2560),(2560,6144)}` for Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, IQ4_NL and IQ4_XS, and with `M in {64,128,256}`, `(N,K)=(248320,2560)` for the split-contraction Q5_K LM head in both directions. The two GatedDeltaNet output projections add `(2560,6144)` for Q3_K and IQ4_XS in both directions, which is what closes the last projection family that had no exact key, and `(2048,4096)` for Q3_K in the APEX-I-Mini checkpoint.

A forward key and its backward key are selected independently. If a supported forward is used with an input requiring gradients, its corresponding backward key must also appear below.

HIP kernel symbols spell the same letters, plus a tile geometry that follows the matrix instruction. A kernel that serves one shape spells a family key: a routed kernel `n<out_features>_k<in_features>`, the weight's own letters, identical for the forward and backward symbol of a family, and a fixed-group kernel `g<group count>_k<in_features>`. A dense kernel serves several shapes and carries only the trailing tags: `mt<row block>`, `nt<result columns, or the count of 16-column tiles>`, `ki<contraction stage, or its count>`, `j<token tile>`, `g<group count>`, `pad<LDS padding words>`, `sw<LDS swizzle chunk>`, `mw<m_tiles_per_wave>`, `s<split or stage count>` and `mb<min resident blocks>`.

The instruction computes `D[M,N] = A[M,K] * B[K,N]`, so its `N` is the dimension a tile writes and its `K` the contraction it walks: a backward kernel writes `in_features` and contracts over `out_features`, which makes its `nt`/`ki` the transpose of the family key's `n`/`k`, while a forward kernel's letters agree. The contraction stage is never written as a bare `k`, so `k<value>` in a symbol means `in_features`.

### Ordinary MMQ

| Direction | Quant type | Exact `(M,N,K)` support |
| --- | --- | --- |
| Forward | Q3_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(8192,2048)}` |
| Forward | Q4_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512),(2048,4096),(8192,2048)}` |
| Forward | Q5_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512)}` |
| Forward | Q6_K | `(64,248320,2048)`, `(128,248320,2048)`, `(256,248320,2048)` |
| Forward | Q8_0 | `M in {2048,8192,32768}` with `(N,K)` in `{(1024,4096),(32768,1024),(512,4096),(4096,8192),(2048,4096),(4096,2048)}`. Also `M in {32,64,128,256,512}`, `(N,K)=(129280,4096)` |
| Backward | Q3_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(8192,2048)}` |
| Backward | Q4_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512),(2048,4096),(8192,2048)}` |
| Backward | Q5_K | `M in {2048,8192,32768}`, `(N,K)` in `{(512,2048),(2048,512)}` |
| Backward | Q6_K | `(64,248320,2048)`, `(128,248320,2048)`, `(256,248320,2048)` |
| Backward | Q8_0 | `M in {2048,8192,32768}` with `(N,K)` in `{(512,4096),(1024,4096),(2048,4096),(4096,2048),(4096,8192),(32768,1024)}`. Also `M in {32,64,128,256,512}`, `(N,K)=(129280,4096)` |

Ordinary `Q2_K`, `IQ2_XXS`, and `IQ2_S` have no deployed key. Every ordinary shape not listed is unsupported.

### Routed grouped MMQ

Routed inputs have shape `[R,K]`. Packed weights have physical shape `[E,N,packed_row_bytes]` where `E` is the expert axis of the packed bank (at most 4096), and expert indices and cumulative offsets contain the same number of entries, from 1 through `E`. A routed family is keyed by `(operation, quant_type, R, N, K)`. The expert count is read from the bank, so a bank with fewer experts than the family's model serves the same record as long as the route entries fit it. The contraction width `K` must be a multiple of the 128-value activation block. The deployed Q2_0 bodies carry the remainder of a 256-value stage as a tail, which is what serves `K=640`.

| Direction | Quant type | Exact support | Ownership |
| --- | --- | --- | --- |
| Forward | Q4_K, Q5_K, IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(2048,512)` | Serial routes |
| Forward | Q2_K | `R in {12288,49152,196608}`, `(N,K)=(4096,2048)` | Serial routes |
| Forward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)=(2560,640)` | Serial routes |
| Forward | Q2_0 | `R in {20480,81920}`, `(N,K)=(640,2560)` | Serial routes |
| Forward | Q2_0 | `R=327680`, `(N,K)=(640,2560)` | Serial routes, wide J128 tile |
| Paired forward | IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(512,2048)` | Device tasks, 64 rows/task |
| Paired forward | Q3_K | `R in {16384,65536,262144}`, `(N,K)=(512,2048)` | Device tasks, 64 rows/task |
| Paired forward | IQ2_XXS | `R in {12288,49152,196608}`, `(N,K)=(2048,4096)` | Serial routes |
| Paired forward | Q2_0 | `R in {20480,81920,327680}`, `(N,K)=(640,2560)` | Two single launches, one per packed bank |
| Backward | Q4_K, Q5_K, IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(2048,512)` | Exact serial/static-split policy per key |
| Backward | Q2_K | `R in {12288,49152,196608}`, `(N,K)=(4096,2048)` | Exact serial/static-split policy per key |
| Backward | Q2_0 | `R=20480`, `(N,K)=(2560,640)` | Device tasks, 128 rows/task |
| Backward | Q2_0 | `R in {81920,327680}`, `(N,K)=(2560,640)` | Device tasks, 256 rows/task |
| Paired backward | Q3_K, IQ2_S | `R in {16384,65536,262144}`, `(N,K)=(512,2048)` | Exact pair policy per key |
| Paired backward | IQ2_XXS | `R in {12288,49152,196608}`, `(N,K)=(2048,4096)` | Exact pair policy per key |
| Paired backward | Q2_0 | `R in {20480,81920}`, `(N,K)=(640,2560)` | Device tasks, 128 rows/task |
| Paired backward | Q2_0 | `R=327680`, `(N,K)=(640,2560)` | Device tasks, 256 rows/task |

There is no standalone grouped forward for Q3_K or IQ2_XXS, no standalone grouped backward for Q3_K or IQ2_XXS, and no grouped Q6_K or routed Q8_0 deployment. A paired row without a fused body - the Q2_0 gate/up forward - launches the single-projection body once per packed bank over the same route bank and activation workspace.

### Fixed grouped Q8_0

Fixed grouped input has logical shape `[...,8,4096]`. Packed weight has physical shape `[8,1024,4352]`. Output is `[...,8,1024]`.

| Direction | Exact support |
| --- | --- |
| Forward | Tokens in `{2048,8192,32768}`, 8 groups, `(N,K)=(1024,4096)` |
| Backward | Tokens in `{2048,8192,32768}`, 8 groups, `(N,K)=(1024,4096)` |

Every other token count, group count, dimension, or quant type is unsupported.

### Prepacked MMB

A prepacked key is the same `(operation, quant_type, out_features, in_features)` key as a routed one and is resolved with the batch as a further coordinate, because a row may serve part of the batch range. The deployed rows are the checkpoint's routed experts: `qwen-learned` for the Qwen3 shapes and `qwen4-35b-learned` for Qwen4-35B-A3B.

| Direction | Quant type | `(N,K)` | Batches |
| --- | --- | --- | --- |
| Forward | IQ2_S, IQ2_XS, IQ3_XXS | `(2048,512)` | any `R`. the checkpoint asks 16384, 65536, 262144 |
| Backward | IQ2_S, IQ2_XS, IQ3_XXS | `(2048,512)` | any `R` |
| Paired forward | IQ2_S, IQ2_XS, IQ2_XXS | `(512,2048)` | any `R`. IQ2_XXS and IQ2_XS split at 65535 rows |
| Paired backward | IQ2_S, IQ2_XS, IQ2_XXS | `(512,2048)` | any `R`. IQ2_XXS splits at 65535 rows |

Unlike an MMQ key, a prepacked key is not restricted to a list of row counts: its bodies are driven by the device task bank, which the route sizes at launch. The one exception is the pair row that refines a small batch, which serves `R <= 65535` and sits beside a row that serves every batch, so every `R` resolves to exactly one body. A batch beyond every row's range fails closed.

A shape, quantization type or direction outside this table has no prepacked kernel. `N` must divide by 16 and `K` by 32 for any prepacked bank, and the prepack requires `K` to be a whole number of 256-value blocks.

## Failure and non-goals

Expected hard failures include:
- an unsupported prepacked key, quantization type or batch.
- an unsupported exact deployment key.
- invalid dtype, rank, shape, element count, layout, effective-pointer alignment, or device.
- inconsistent paired problems or route metadata lengths.
- missing, unreadable, invalid, or wrong-symbol artifacts.
- HIP module or kernel-launch errors.
- use on an architecture other than the packaged gfx1151 target.

The bundle does not provide runtime compilation, architecture substitution, online benchmarking, environment-variable tuning, fallback arithmetic, host reads of route values, or a compatibility dispatcher for removed public native operators.

## Test and benchmark data

Correctness, benchmark, and sweep runs do not read a checkpoint. Packed weights are derived from the deployment identity alone: `synthetic_packed()` draws uniform payload bytes from a seeded generator, normalizes each block so the decoded tensor has the root-mean-square of a real checkpoint (`0.02`), and decodes the same bytes to build the reference. The result is finite, heavy-tailed, and reproducible, and it is exactly what the kernel consumed, so NRMSE checks and the BF16 baseline stay meaningful. Measured effect on timing: at `(2048,512,2048)` Q4_K the HIP body reads `21.494` TFLOPS on synthetic weights against `21.373` on a real checkpoint, inside the noise.

## One case inventory, two implementations

`public_deployment_cases()` returns one case per resolved public problem, and each case names the implementation the public launch selects for it:
- `implementation="ggtensile"` when the GGTensile catalogs carry the key. This preference is deliberate: a tuned GGTensile kernel wins whenever one exists.
- `implementation="hip"` otherwise: the key is served by a HIP kernel from the deployment catalog.

The two are treated the same way where the surface is the same. `bench/` times prepared kernels: the activation quantization and the weight dequantization happen outside the timed window, and the compared implementations are the `baseline` BF16 `torch.mm` and the direct kernel (`--implementation hip` or `ggtensile`). It never benchmarks the public operator, because that surface includes the activation producer. Case selection therefore admits only keys with a prepared-kernel launch plan. A HIP-only key is exercised by the correctness tests and the sweep harnesses.

## Test layers

- Kernel correctness (`tests/test_public_deployment_correctness.py`): one case per deployed key, whichever implementation serves it, compared with the external oracle. One launch, one comparison. No re-runs.
- Public-API contract (`tests/test_public_api.py`): the registered operator on one representative key per operation family. Determinism, dependence on every operand, the autograd edge, and fail-closed behaviour for an unsupported key. These are properties of the API, so they do not need one run per deployed kernel.
- Prepacked API (`tests/test_public_mmb_api.py`): the prepack's dispatch and exact inverse, both projections, the paired fused gradient including a missing cotangent, determinism, and fail-closed behaviour for an unsupported key, a short bank, a non-contiguous operand and a bad dtype.
- Prepacked rows (`tests/test_mmb_kernels.py`): every deployed row through the case-scoped launcher, the batch-range resolution, and the package's catalog being the catalog file.
- Deployment and validation (`tests/test_mmq_hip_deployment.py`, `tests/test_mmq_launch_plan.py`, `tests/test_mmq.py`, `tests/test_grouped_mmq.py`): the resolution table, launch plans, argument validation, and compilation.

Splitting the layers is also what keeps the suite fast: enumerating 395 kernels matches the arithmetic (about 145 TFLOP, `7.3 s` at `20 TFLOPS`), while re-running those kernels for API invariants multiplies the launch count for no extra coverage.

Routed cases declare the workload families that ask them (`qwen`, `qwen3.8`, `qwen4-35b`, `deepseek`), and a family selects the expert-prior law. The family set is a property of the deployment key and carries no checkpoint path. A key can serve more than one family - `qwen` and `qwen4-35b` share their expert geometry, their routed shapes and their `IQ2_S` experts - so a shared key privileges no member: `DeploymentCase.sole_family` refuses to pick one, `prepare_case` and `prepare_input` take an explicit `family`, and a law whose family the key does not serve is rejected. `bench` selects a case when the requested `--model-family` is one of its families, so the same record is timed under either law without a side harness.

## Validation gates

Changes to selected keys, bundle generation, launch packing, or public wrappers require:
- strict catalog and deployment-inventory tests.
- a self-contained header layout (`tests/test_mmq_headers.py`).
- the shared block indentation and include order (`tests/test_cpp_style.py`).
- the record kernel columns against the deployment (`tests/test_doc_kernels.py`).
- typed launch-metadata derivation checks.
- exact artifact-count and unique-symbol checks.
- one complete regeneration of the selected bundle from the typed inventory.
- editable or wheel build of the extension.
- native validation tests for dtype, device, contiguity, shape, element count, and effective-pointer alignment.
- packed-reference and independent numerical checks for affected forward/backward families.
- autograd and `torch.compile(fullgraph=True)` checks for ordinary, grouped paired, and fixed paths.
- the prepacked surface's prepack, both projections and its autograd, and the wheel's own artifact lookup.
- the GGTensile codegen line coverage test (`pytest tests/ggtensile -n 8 --cov=tools/ggtensile --cov-fail-under=100`).
- the complete project test suite, pre-commit, and `git diff --check`.

A new selected kernel must first pass the generation and tuning process in `ggtensile_plan.md`. Integration then adds exactly one typed winner, rebuilds the generated table and artifacts, and extends the exact compatibility matrix in this document.
