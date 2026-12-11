"""Code generation for the native C++ bundle table and Python deployment contract."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.catalogs import (
    HIPKernelSpec,
    MmbCatalogEntry,
    hip_kernel_inventory,
    mmb_hip_catalog,
    mmq_ggtensile_catalog,
    public_mmq_deployments,
    support_kernel_specs,
)
from tools.launch_plan import ROW_TASK_SETUP_SYMBOL, SPLIT_K_REDUCE_SYMBOL
from tools.quant_formats import (
    ALL_QUANT_FORMATS,
    QuantType,
    activation_producer_symbol,
    packed_row_bytes,
    quant_type_id,
)
from tools.schema import (
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Category,
    Operation,
)

ROOT = Path(__file__).resolve().parents[1]
GENERATED_HEADER_PATH = ROOT / "csrc" / "generated" / "bundle_table.cuh"
GENERATED_PYTHON_PATH = ROOT / "torch_ggml_ops" / "_deployment_records.py"
INVALID_KERNEL_INDEX = 0xFFFF


@dataclass(frozen=True)
class BundleArtifact:
    """One compiled `.hsaco` artifact (support, HIP MMQ, GGTensile MMQ, or HIP MMB)."""

    symbol: str
    category: Category
    hip_spec: HIPKernelSpec | None = None
    ggtensile_instance: Any = None
    mmb_entry: MmbCatalogEntry | None = None

    @property
    def filename(self) -> str:
        return f"{self.symbol}.hsaco"


def public_bundle_artifacts() -> tuple[BundleArtifact, ...]:
    """Return every `.hsaco` artifact required by the public wheel in stable order."""

    artifacts: list[BundleArtifact] = []
    seen: set[str] = set()

    for spec in support_kernel_specs():
        artifacts.append(BundleArtifact(spec.symbol, MMQ_HIP, hip_spec=spec))
        seen.add(spec.symbol)

    for resolved in public_mmq_deployments():
        if resolved.symbol in seen:
            continue
        artifacts.append(
            BundleArtifact(
                symbol=resolved.symbol,
                category=resolved.category,
                hip_spec=resolved.hip_spec,
                ggtensile_instance=resolved.ggtensile_instance,
            )
        )
        seen.add(resolved.symbol)

    inventory = hip_kernel_inventory()
    for entry in mmb_hip_catalog():
        if entry.symbol in seen:
            continue
        artifacts.append(
            BundleArtifact(
                symbol=entry.symbol,
                category=MMB_HIP,
                hip_spec=inventory[entry.symbol],
                mmb_entry=entry,
            )
        )
        seen.add(entry.symbol)

    return tuple(artifacts)


def all_catalog_artifacts(
    *, extra_specs_path: Path | None = None
) -> tuple[BundleArtifact, ...]:
    """Return every artifact across support, ALL HIP specs, and ALL GGTensile catalogs."""

    artifacts: list[BundleArtifact] = []
    seen: set[str] = set()

    for spec in support_kernel_specs():
        artifacts.append(BundleArtifact(spec.symbol, MMQ_HIP, hip_spec=spec))
        seen.add(spec.symbol)

    for entry in mmq_ggtensile_catalog().values():
        if entry.symbol in seen:
            continue
        artifacts.append(
            BundleArtifact(
                symbol=entry.symbol,
                category=MMQ_GGTENSILE,
                ggtensile_instance=entry.instance,
            )
        )
        seen.add(entry.symbol)

    mmb_by_symbol = {entry.symbol: entry for entry in mmb_hip_catalog()}
    for spec in hip_kernel_inventory(extra_specs_path=extra_specs_path).values():
        if spec.symbol in seen:
            continue
        mmb_entry = mmb_by_symbol.get(spec.symbol)
        artifacts.append(
            BundleArtifact(
                symbol=spec.symbol,
                category=MMB_HIP if mmb_entry is not None else MMQ_HIP,
                hip_spec=spec,
                mmb_entry=mmb_entry,
            )
        )
        seen.add(spec.symbol)

    return tuple(artifacts)


def render_bundle_header(artifacts: tuple[BundleArtifact, ...]) -> str:
    """Render `csrc/generated/bundle_table.cuh` from the resolved public bundle."""

    symbol_index = {artifact.symbol: idx for idx, artifact in enumerate(artifacts)}
    reduce_idx = symbol_index[SPLIT_K_REDUCE_SYMBOL]

    mmq_rows: list[str] = []
    for resolved in public_mmq_deployments():
        key = resolved.key
        plan = resolved.plan
        producer_idx = (
            symbol_index[activation_producer_symbol(key.quant_type)]
            if key.operation.is_forward
            else INVALID_KERNEL_INDEX
        )
        fields = (
            key.operation.cpp_index,
            quant_type_id(key.quant_type),
            key.groups,
            key.rows,
            key.out_features,
            key.in_features,
            symbol_index[resolved.symbol],
            plan.grid_x,
            plan.grid_y,
            plan.grid_z,
            *plan.block,
            plan.dynamic_shared_bytes,
            plan.row_task_rows,
            plan.row_task_capacity,
            plan.grid_y_scale,
            producer_idx,
            plan.split_slices,
            plan.split_chunk,
        )
        mmq_rows.append("    {" + ", ".join(map(str, fields)) + "},")

    mmb_rows: list[str] = []
    for artifact in artifacts:
        entry = artifact.mmb_entry
        if entry is None:
            continue
        written = entry.out_features if entry.config.forward else entry.in_features
        banks = 2 if entry.operation is Operation.GROUPED_PAIR_FWD else 1
        grid_x = banks * written // entry.config.column_tile
        bytes_per_expert = entry.out_features * packed_row_bytes(
            entry.quant_type, entry.in_features
        )
        fields = (
            entry.operation.cpp_index,
            quant_type_id(entry.quant_type),
            entry.out_features,
            entry.in_features,
            entry.m_min,
            0 if entry.m_max is None else entry.m_max,
            symbol_index[entry.symbol],
            grid_x,
            entry.config.threads,
            entry.config.row_tile,
            bytes_per_expert,
        )
        mmb_rows.append("    {" + ", ".join(map(str, fields)) + "},")

    operation_constants = "\n".join(
        f"inline constexpr int {op.cpp_constant} = {op.cpp_index};" for op in Operation
    )
    quant_constants = "\n".join(
        f"inline constexpr int kQuant{quant.name} = {int(quant)};"
        for quant in QuantType
    )
    quant_layout_rows = "\n".join(
        f"    {{{fmt.ggml_id}, {fmt.block_values}, {fmt.block_bytes}}},"
        for fmt in ALL_QUANT_FORMATS.values()
    )
    symbol_rows = "\n".join(f'    "{artifact.symbol}",' for artifact in artifacts)

    return f"""// Generated by tools/build_kernels.py. Do not edit directly.

#pragma once

#include <array>
#include <cstdint>

namespace torch_ggml_ops::bundle {{

using KernelIndex = std::uint16_t;
inline constexpr KernelIndex kInvalidKernelIndex = {INVALID_KERNEL_INDEX}u;

{operation_constants}

{quant_constants}

struct QuantLayout {{
    int quant_type;
    int block_values;
    int block_bytes;
}};

inline constexpr std::array<QuantLayout, {len(ALL_QUANT_FORMATS)}> kQuantLayouts{{{{
{quant_layout_rows}
}}}};

inline constexpr KernelIndex kQuantizeQ81F32D4 = {symbol_index["quantize_bf16_q8_1_f32_d4"]};
inline constexpr KernelIndex kQuantizeQ81F16D4S4 = {symbol_index["quantize_bf16_q8_1_f16_d4s4"]};
inline constexpr KernelIndex kQuantizeQ81F16D2S6 = {symbol_index["quantize_bf16_q8_1_f16_d2s6"]};
inline constexpr KernelIndex kGroupedRowTaskSetup = {symbol_index[ROW_TASK_SETUP_SYMBOL]};
inline constexpr KernelIndex kDenseBackwardSplitKReduce = {reduce_idx};

inline constexpr std::array<const char *, {len(artifacts)}> kKernelSymbols{{{{
{symbol_rows}
}}}};

inline constexpr const char * kernel_symbol(KernelIndex index) {{
    return kKernelSymbols[index];
}}

struct MmqDeploymentRecord {{
    int operation;
    int quant_type;
    int groups;
    int m;
    int n;
    int k;
    KernelIndex kernel;
    unsigned int grid_x;
    unsigned int grid_y;
    unsigned int grid_z;
    unsigned int block_x;
    unsigned int block_y;
    unsigned int block_z;
    unsigned int dynamic_shared_bytes;
    int row_task_rows;
    int row_task_capacity;
    int grid_y_scale;
    KernelIndex producer;
    int split_slices;
    int split_chunk;
}};

inline constexpr std::array<MmqDeploymentRecord, {len(mmq_rows)}> kMmqDeployments{{{{
{chr(10).join(mmq_rows)}
}}}};

struct MmbDeploymentRecord {{
    int operation;
    int quant_type;
    int n;
    int k;
    int m_min;
    int m_max;
    KernelIndex kernel;
    unsigned int grid_x;
    unsigned int block_x;
    int row_task_rows;
    std::int64_t bytes_per_expert;
}};

inline constexpr std::array<MmbDeploymentRecord, {len(mmb_rows)}> kMmbDeployments{{{{
{chr(10).join(mmb_rows)}
}}}};

}} // namespace torch_ggml_ops::bundle
"""


def render_python_records(artifacts: tuple[BundleArtifact, ...]) -> str:
    """Render `torch_ggml_ops/_deployment_records.py` with consistent key ordering."""

    row_tasks: dict[tuple[str, int, int, int, int], int] = {}
    split_slices: dict[tuple[str, int, int, int, int], int] = {}
    for resolved in public_mmq_deployments():
        key = (
            resolved.key.operation.value,
            quant_type_id(resolved.key.quant_type),
            resolved.key.out_features,
            resolved.key.in_features,
            resolved.key.rows,
        )
        if resolved.plan.row_task_rows:
            row_tasks[key] = resolved.plan.row_task_rows
        if resolved.plan.split_slices:
            split_slices[key] = resolved.plan.split_slices

    mmb_tiles: dict[tuple[str, int, int, int, int, int | None], int] = {}
    for artifact in artifacts:
        entry = artifact.mmb_entry
        if entry is None:
            continue
        mmb_tiles[
            (
                entry.operation.value,
                quant_type_id(entry.quant_type),
                entry.out_features,
                entry.in_features,
                entry.m_min,
                entry.m_max,
            )
        ] = entry.config.row_tile

    def _fmt_key(key: tuple[object, ...]) -> str:
        parts = ", ".join(
            f'"{part}"' if isinstance(part, str) else repr(part) for part in key
        )
        return f"({parts})"

    row_lines = "\n".join(
        f"    {_fmt_key(key)}: {value}," for key, value in sorted(row_tasks.items())
    )
    split_lines = "\n".join(
        f"    {_fmt_key(key)}: {value}," for key, value in sorted(split_slices.items())
    )
    mmb_lines = "\n".join(
        f"    {_fmt_key(key)}: {value},"
        for key, value in sorted(
            mmb_tiles.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                item[0][2],
                item[0][3],
                item[0][4],
                1 << 62 if item[0][5] is None else item[0][5],
            ),
        )
    )
    return f'''"""Generated by tools/build_kernels.py. Do not edit directly.

Device row-task tiles and split-K slice counts for public deployments.
All keys share the canonical prefix `(operation, quant_type, out_features, in_features)`.
"""

MMQ_ROW_TASK_TILES: dict[tuple[str, int, int, int, int], int] = {{
{row_lines}
}}

MMQ_SPLIT_SLICES: dict[tuple[str, int, int, int, int], int] = {{
{split_lines}
}}

MMB_ROW_TASK_TILES: dict[tuple[str, int, int, int, int, int | None], int] = {{
{mmb_lines}
}}
'''
