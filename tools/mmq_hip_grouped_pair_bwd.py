"""Launchers for the deployed paired grouped-backward HIP kernels.

Every body is chosen by `tools.mmq_hip_deployment`. This module only binds a
symbol to its launch geometry and validation.
"""

import ctypes
from pathlib import Path
from typing import ClassVar

import torch

from tools.hip_module import HIPModule, HIPRuntimeError
from tools.mmq_abi import (
    GROUPED_BACKWARD_PAIR_ABI,
    GROUPED_BACKWARD_PAIR_ROW_TASK_ABI,
)
from tools.mmq_hip_row_task import RowTaskWorkspace
from tools.mmq_runtime import find_installed_kernel


class _InstalledGroupedBackwardPairRouteKernel(HIPModule):
    """Launch one installed paired-backward body that walks the route bank.

    Geometry is read from the arguments instead of being declared per symbol:
    the two gradient widths, the expert count, the packed row stride and the
    expert stride are all properties of the tensors a caller already allocated.
    The same quant type can be deployed at two geometries (IQ2_XXS is a
    2048x4096 DeepSeek pair and a 512x2048 Qwen pair), so a constant here would
    be wrong for the second one.
    """

    _SYMBOLS: ClassVar[tuple[str, ...]] = ()
    COLUMN_TILE = 64
    THREADS = 128

    def __init__(
        self,
        symbol: str,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        if symbol not in self._SYMBOLS:
            raise HIPRuntimeError(
                f"no installed paired-backward route kernel for symbol {symbol!r}"
            )
        self.symbol = symbol
        super().__init__(
            code_object or find_installed_kernel(symbol),
            hip_library,
            symbol,
        )

    def launch(
        self,
        first_grad_output: torch.Tensor,
        second_grad_output: torch.Tensor,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        grad_input: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        tensors = (
            first_grad_output,
            second_grad_output,
            first_packed_weight,
            second_packed_weight,
            grad_input,
            expert_indices,
            expert_offsets,
        )
        if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
            raise HIPRuntimeError(
                "installed paired-backward kernel requires contiguous HIP tensors"
            )
        if any(tensor.storage_offset() != 0 for tensor in tensors):
            raise HIPRuntimeError(
                "installed paired-backward tensors need zero storage offsets"
            )
        if (
            first_grad_output.dtype != torch.bfloat16
            or second_grad_output.dtype != torch.bfloat16
            or first_packed_weight.dtype != torch.uint8
            or second_packed_weight.dtype != torch.uint8
            or grad_input.dtype != torch.bfloat16
            or expert_indices.dtype != torch.int64
            or expert_offsets.dtype != torch.int32
        ):
            raise HIPRuntimeError("installed paired-backward tensor dtypes are invalid")
        if (
            first_grad_output.dim() != 2
            or grad_input.dim() != 2
            or first_packed_weight.dim() != 3
        ):
            raise HIPRuntimeError(
                "paired-backward arguments must be 2-D gradients and a 3-D packed bank"
            )
        rows = int(first_grad_output.shape[0])
        out_features = int(first_grad_output.shape[1])
        in_features = int(grad_input.shape[1])
        num_experts = int(first_packed_weight.shape[0])
        bytes_per_expert = int(first_packed_weight.stride(0))
        if tuple(second_grad_output.shape) != (rows, out_features):
            raise HIPRuntimeError("the two gradient projections disagree in shape")
        if tuple(grad_input.shape) != (rows, in_features):
            raise HIPRuntimeError("paired-backward gradient input has the wrong shape")
        if first_packed_weight.shape != second_packed_weight.shape:
            raise HIPRuntimeError("the two packed banks disagree in shape")
        if expert_indices.ndim != 1 or expert_offsets.ndim != 1:
            raise HIPRuntimeError(
                "paired-backward route metadata must be one-dimensional"
            )
        route_entries = expert_indices.numel()
        if route_entries <= 0 or route_entries > num_experts:
            raise HIPRuntimeError("paired-backward route entry count is invalid")
        if expert_offsets.numel() != route_entries:
            raise HIPRuntimeError("paired-backward route metadata lengths differ")
        if len({tensor.device for tensor in tensors}) != 1:
            raise HIPRuntimeError(
                "installed paired-backward tensors must share one device"
            )
        if in_features % self.COLUMN_TILE:
            raise HIPRuntimeError(
                "paired-backward output width is not a multiple of the column tile"
            )
        arguments = GROUPED_BACKWARD_PAIR_ABI.pack(
            {
                "first_grad_output": first_grad_output.data_ptr(),
                "second_grad_output": second_grad_output.data_ptr(),
                "first_packed_weight": first_packed_weight.data_ptr(),
                "second_packed_weight": second_packed_weight.data_ptr(),
                "grad_input": grad_input.data_ptr(),
                "expert_indices": expert_indices.data_ptr(),
                "expert_offsets": expert_offsets.data_ptr(),
                "num_experts": num_experts,
                "rows": rows,
                "bytes_per_expert": bytes_per_expert,
            }
        )
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                in_features // self.COLUMN_TILE,
                route_entries,
                1,
                self.THREADS,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )


class InstalledGroupedBackwardPairQ3KKernel(_InstalledGroupedBackwardPairRouteKernel):
    """Launch one installed Q3_K paired-backward body."""

    _SYMBOLS: ClassVar[tuple[str, ...]] = (
        "grouped_bwd_pair_q3_k_n512_k2048_mt64_nt64",
        "grouped_bwd_pair_q3_k_n512_k2048_mt128_nt64",
        "grouped_bwd_pair_q3_k_n512_k2048_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt128_nt64_s2_skip",
    )


class InstalledGroupedBackwardPairIQ2SKernel(_InstalledGroupedBackwardPairRouteKernel):
    """Launch one installed IQ2_S paired-backward body."""

    _SYMBOLS: ClassVar[tuple[str, ...]] = (
        "grouped_bwd_pair_iq2_s_n512_k2048_mt64_nt64",
        "grouped_bwd_pair_iq2_s_n512_k2048_mt128_nt64",
        "grouped_bwd_pair_iq2_s_n512_k2048_mt128_nt64_s2",
        "grouped_bwd_pair_iq2_s_n512_k2048_mt256_nt64_s3_skip",
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt128_nt64_s2_skip",
    )


class InstalledGroupedBackwardPairIQ2XXSKernel(
    _InstalledGroupedBackwardPairRouteKernel
):
    """Launch one installed IQ2_XXS paired-backward body."""

    _SYMBOLS: ClassVar[tuple[str, ...]] = (
        "grouped_bwd_pair_iq2_xxs_n2048_k4096_mt64_nt64",
        "grouped_bwd_tuned_pair_iq2_xxs_n2048_k4096_mt128_nt64",
        "grouped_bwd_pair_iq2_xxs_n2048_k4096_mt128_nt64_s2",
        "grouped_bwd_pair_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip",
    )


class InstalledGroupedBackwardPairRowTaskKernel(HIPModule):
    """Launch one installed device row-task paired-backward body.

    The body consumes the task descriptor bank built by
    `grouped_row_task_setup`: one task per row tile of each active expert. Its
    grid is `(output columns / column tile, task capacity, 1)`. Workgroups whose
    task index is past the decoded task count return without touching memory.

    Geometry is read from the arguments rather than declared per symbol: the
    gradient widths, the expert count and the expert stride are properties of
    the tensors a caller already allocated, so a second shape of the same quant
    type needs a catalog entry and nothing here.
    """

    _SYMBOLS: ClassVar[tuple[str, ...]] = (
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt64_nt64_s2_skip_mb3_q2_0_sw4_g4_abar_pad8",
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt256_nt64_s2_skip",
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt256_nt64_s2_skip_g4",
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt256_nt64_s2_skip_ki64_g4_mb3_abar",
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt128_nt64_s2_skip_abar",
        "grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip_g4_abar",
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt128_nt64_s2_skip",
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt128_nt64_s2_skip_g4",
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt128_nt64_s2_skip_g4_abar",
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt256_nt64_s2_skip_g4",
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt128_nt64_s2_skip_g4_abar",
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt128_nt64_s2_skip_g4_mb3_abar",
    )
    PHYSICAL_EXPERTS = 256
    # Column tile of the body behind each symbol. The deployed family shape is
    # sixteen columns times four tiles. A body built with a different tile
    # count must declare it here, because the grid is derived from it.
    # Task row tile of the body behind each symbol. A body that consumes a wider
    # task than the deployed 128 rows must declare it here, because the task
    # bank it is launched with has to match.
    ROW_TILES: ClassVar[dict[str, int]] = {
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt64_nt64_s2_skip_mb3_q2_0_sw4_g4_abar_pad8": 64,
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt256_nt64_s2_skip": 256,
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt256_nt64_s2_skip_g4": 256,
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt256_nt64_s2_skip_g4": 256,
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt256_nt64_s2_skip_ki64_g4_mb3_abar": 256,
    }
    THREADS: ClassVar[dict[str, int]] = {
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt64_nt64_s2_skip_mb3_q2_0_sw4_g4_abar_pad8": 64,
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt256_nt64_s2_skip": 256,
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt256_nt64_s2_skip_g4": 256,
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt256_nt64_s2_skip_g4": 256,
        "grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt256_nt64_s2_skip_g4": 256,
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt256_nt64_s2_skip_ki64_g4_mb3_abar": 256,
    }
    COLUMN_TILES: ClassVar[dict[str, int]] = {
        "grouped_bwd_pair_task_q3_k_n512_k2048_mt256_nt64_s2_skip": 64,
        "grouped_bwd_pair_task_iq2_s_n512_k2048_mt256_nt64_s2_skip_g4": 64,
        "grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt256_nt64_s2_skip_g4": 64,
        "grouped_bwd_pair_task_q2_0_n640_k2560_mt256_nt64_s2_skip_ki64_g4_mb3_abar": 64,
    }
    ROW_TASK_ROWS = 128

    @property
    def column_tile(self) -> int:
        return self.COLUMN_TILES.get(self.symbol, 64)

    @property
    def threads(self) -> int:
        return self.THREADS.get(self.symbol, 128)

    @property
    def row_tile(self) -> int:
        return self.ROW_TILES.get(self.symbol, self.ROW_TASK_ROWS)

    @classmethod
    def record_geometry(
        cls, symbol: str, out_features: int, in_features: int
    ) -> tuple[tuple[int, int, int], tuple[int, int, int], int, int]:
        """Return `(grid, block, shared_bytes, row_task_rows)` for one record.

        The device grid is derived from the same constants the launch uses, so
        the generated deployment record and the runtime agree without loading
        the artifact. The grid's Y dimension is the task capacity, which every
        launch replaces with the capacity of its own route bank.
        """

        if symbol not in cls._SYMBOLS:
            raise HIPRuntimeError(
                f"no installed paired row-task kernel for symbol {symbol!r}"
            )
        column_tile = cls.COLUMN_TILES.get(symbol, 64)
        if in_features % column_tile:
            raise HIPRuntimeError(
                "paired row-task output width is not a multiple of the column tile"
            )
        return (
            (in_features // column_tile, 0, 1),
            (cls.THREADS.get(symbol, 128), 1, 1),
            0,
            cls.ROW_TILES.get(symbol, cls.ROW_TASK_ROWS),
        )

    def __init__(
        self,
        symbol: str,
        code_object: Path | None = None,
        hip_library: Path | None = None,
    ) -> None:
        if symbol not in self._SYMBOLS:
            raise HIPRuntimeError(
                f"no installed paired row-task kernel for symbol {symbol!r}"
            )
        self.symbol = symbol
        super().__init__(
            code_object or find_installed_kernel(symbol),
            hip_library,
            symbol,
        )

    def launch(
        self,
        first_grad_output: torch.Tensor,
        second_grad_output: torch.Tensor,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        grad_input: torch.Tensor,
        tasks: RowTaskWorkspace,
        *,
        stream: int,
    ) -> None:
        if not self._module or not self._function:
            raise HIPRuntimeError("HIP module is closed")
        tensors = (
            first_grad_output,
            second_grad_output,
            first_packed_weight,
            second_packed_weight,
            grad_input,
            tasks.storage,
            tasks.task_count,
            tasks.task_experts,
            tasks.task_row_starts,
            tasks.task_row_ends,
        )
        if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
            raise HIPRuntimeError(
                "paired row-task kernel requires contiguous HIP tensors"
            )
        if (
            first_grad_output.dim() != 2
            or grad_input.dim() != 2
            or first_packed_weight.dim() != 3
        ):
            raise HIPRuntimeError(
                "paired row-task arguments must be 2-D gradients and a 3-D packed bank"
            )
        rows = int(first_grad_output.shape[0])
        out_features = int(first_grad_output.shape[1])
        in_features = int(grad_input.shape[1])
        num_experts = int(first_packed_weight.shape[0])
        bytes_per_expert = int(first_packed_weight.stride(0))
        if tuple(second_grad_output.shape) != (rows, out_features):
            raise HIPRuntimeError("the two gradient projections disagree in shape")
        if tuple(grad_input.shape) != (rows, in_features):
            raise HIPRuntimeError("paired row-task output shape is invalid")
        if first_packed_weight.shape != second_packed_weight.shape:
            raise HIPRuntimeError("the two packed banks disagree in shape")
        if int(tasks.row_task_rows) != self.row_tile:
            raise HIPRuntimeError("paired row-task tile does not match the body")
        arguments = GROUPED_BACKWARD_PAIR_ROW_TASK_ABI.pack(
            {
                "first_grad_output": first_grad_output.data_ptr(),
                "second_grad_output": second_grad_output.data_ptr(),
                "first_packed_weight": first_packed_weight.data_ptr(),
                "second_packed_weight": second_packed_weight.data_ptr(),
                "grad_input": grad_input.data_ptr(),
                "task_count": tasks.task_count.data_ptr(),
                "task_experts": tasks.task_experts.data_ptr(),
                "task_row_starts": tasks.task_row_starts.data_ptr(),
                "task_row_ends": tasks.task_row_ends.data_ptr(),
                "num_experts": num_experts,
                "rows": rows,
                "bytes_per_expert": bytes_per_expert,
            }
        )
        if in_features % self.column_tile:
            raise HIPRuntimeError(
                "paired row-task output width is not a multiple of the column tile"
            )
        self._check(
            self._lib.hipModuleLaunchKernel(
                self._function,
                in_features // self.column_tile,
                tasks.capacity,
                1,
                self.threads,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                arguments.parameters,
                None,
            ),
            "hipModuleLaunchKernel",
        )
