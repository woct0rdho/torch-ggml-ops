"""Public allocating wrappers and autograd functions for MMQ and prepacked MMB ops.

Tensor and deployment validation is owned authoritatively by the native C++
extension (`csrc/validation.cuh`). This layer only allocates outputs/workspaces
for torch.compile planning and wires autograd backward passes.
"""

import torch

from ._contract import (
    grouped_quant_workspace_elements,
    quant_workspace_elements,
    row_task_capacity,
)
from ._deployment_records import (
    MMB_ROW_TASK_TILES,
    MMQ_ROW_TASK_TILES,
    MMQ_SPLIT_SLICES,
)


def _task_bank(
    rows: int, route_entries: int, row_tile: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    capacity = row_task_capacity(rows, route_entries, row_tile) if row_tile else 0
    count = torch.empty(1 if row_tile else 0, dtype=torch.int32, device=device)
    experts = torch.empty(capacity, dtype=torch.int32, device=device)
    row_starts = torch.empty(capacity, dtype=torch.int32, device=device)
    row_ends = torch.empty(capacity, dtype=torch.int32, device=device)
    return count, experts, row_starts, row_ends


def _mmb_row_task_tile(
    operation: str, quant_type: int, out_features: int, in_features: int, rows: int
) -> int:
    best_tile = 0
    best_min = -1
    best_max: int | None = None
    for (op, q, n, k, m_min, m_max), tile in MMB_ROW_TASK_TILES.items():
        if (op, q, n, k) != (operation, quant_type, out_features, in_features):
            continue
        if rows < m_min or (m_max is not None and rows > m_max):
            continue
        narrower = (
            best_tile == 0
            or m_min > best_min
            or (
                m_min == best_min
                and m_max is not None
                and (best_max is None or m_max < best_max)
            )
        )
        if narrower:
            best_tile = tile
            best_min = m_min
            best_max = m_max
    return best_tile


def _dim_or_zero(tensor: torch.Tensor, index: int) -> int:
    return int(tensor.shape[index]) if tensor.ndim > index else 0


def _normalize_pair_grads(
    first: torch.Tensor | None, second: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if first is None and second is None:
        return None
    if first is None:
        assert second is not None
        first = torch.zeros_like(second)
    if second is None:
        second = torch.zeros_like(first)
    return first, second


def mmq_inplace(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    out_features: int,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    torch.ops.torch_ggml_ops._mmq_launch.default(
        input, packed_weight, quant_type, out_features, output, workspace
    )


def _mmq_forward(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> torch.Tensor:
    output = torch.empty(
        (*input.shape[:-1], out_features), dtype=input.dtype, device=input.device
    )
    workspace = torch.empty(
        quant_workspace_elements(input.numel()),
        dtype=torch.uint8,
        device=input.device,
    )
    mmq_inplace(input, packed_weight, quant_type, out_features, output, workspace)
    return output


def mmq_grad_input_inplace(
    grad_output: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    in_features: int,
    grad_input: torch.Tensor,
) -> None:
    out_features = _dim_or_zero(packed_weight, 0)
    rows = grad_output.numel() // out_features if out_features > 0 else 0
    slices = MMQ_SPLIT_SLICES.get(
        ("dense_bwd", quant_type, out_features, in_features, rows), 0
    )
    if slices:
        partials = torch.empty(
            (slices, rows, in_features),
            dtype=torch.float32,
            device=grad_output.device,
        )
        torch.ops.torch_ggml_ops._mmq_grad_input_split_launch.default(
            grad_output, packed_weight, quant_type, in_features, partials
        )
        torch.ops.torch_ggml_ops._mmq_grad_input_split_reduce_launch.default(
            partials, grad_input, rows, in_features, slices
        )
        return
    torch.ops.torch_ggml_ops._mmq_grad_input_launch.default(
        grad_output, packed_weight, quant_type, in_features, grad_input
    )


def _mmq_backward(
    grad_output: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    grad_input = torch.empty(
        (*grad_output.shape[:-1], in_features),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    mmq_grad_input_inplace(
        grad_output, packed_weight, quant_type, in_features, grad_input
    )
    return grad_input


class _MmqFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        packed_weight: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> torch.Tensor:
        ctx.quant_type = quant_type
        ctx.in_features = int(input.shape[-1]) if input.ndim >= 1 else 0
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(packed_weight)
        return _mmq_forward(input, packed_weight, quant_type, out_features)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            (packed_weight,) = ctx.saved_tensors
            grad_input = _mmq_backward(
                grad_output, packed_weight, ctx.quant_type, ctx.in_features
            )
        return grad_input, None, None, None


def _batched_mmq_forward(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> torch.Tensor:
    output = torch.empty(
        (*input.shape[:-1], out_features), dtype=input.dtype, device=input.device
    )
    workspace = torch.empty(
        quant_workspace_elements(input.numel()),
        dtype=torch.uint8,
        device=input.device,
    )
    torch.ops.torch_ggml_ops._batched_mmq_launch.default(
        input, packed_weight, quant_type, out_features, output, workspace
    )
    return output


def _batched_mmq_backward(
    grad_output: torch.Tensor,
    packed_weight: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    grad_input = torch.empty(
        (*grad_output.shape[:-1], in_features),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    torch.ops.torch_ggml_ops._batched_mmq_grad_input_launch.default(
        grad_output, packed_weight, quant_type, in_features, grad_input
    )
    return grad_input


class _BatchedMmqFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        packed_weight: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> torch.Tensor:
        ctx.quant_type = quant_type
        ctx.in_features = int(input.shape[-1]) if input.ndim >= 1 else 0
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(packed_weight)
        return _batched_mmq_forward(input, packed_weight, quant_type, out_features)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            (packed_weight,) = ctx.saved_tensors
            grad_input = _batched_mmq_backward(
                grad_output, packed_weight, ctx.quant_type, ctx.in_features
            )
        return grad_input, None, None, None


def _grouped_mmq_forward(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(input, 0)
    in_features = _dim_or_zero(input, 1)
    output = torch.empty((rows, out_features), dtype=input.dtype, device=input.device)
    workspace = torch.empty(
        grouped_quant_workspace_elements(input.numel()),
        dtype=torch.uint8,
        device=input.device,
    )
    tile = MMQ_ROW_TASK_TILES.get(
        ("grouped_fwd", quant_type, out_features, in_features, rows), 0
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, input.device)
    torch.ops.torch_ggml_ops._grouped_mmq_launch.default(
        input,
        packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        output,
        workspace,
        *tasks,
    )
    return output


def _grouped_mmq_backward(
    grad_output: torch.Tensor,
    packed_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(grad_output, 0)
    out_features = _dim_or_zero(packed_weight, 1)
    grad_input = torch.empty(
        (rows, in_features), dtype=grad_output.dtype, device=grad_output.device
    )
    tile = MMQ_ROW_TASK_TILES.get(
        ("grouped_bwd", quant_type, out_features, in_features, rows), 0
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, grad_output.device)
    torch.ops.torch_ggml_ops._grouped_mmq_grad_input_launch.default(
        grad_output,
        packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input


class _GroupedMmqFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        packed_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> torch.Tensor:
        ctx.quant_type = quant_type
        ctx.in_features = _dim_or_zero(input, 1)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(packed_weight, expert_indices, expert_offsets)
        return _grouped_mmq_forward(
            input,
            packed_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            packed_weight, expert_indices, expert_offsets = ctx.saved_tensors
            grad_input = _grouped_mmq_backward(
                grad_output,
                packed_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None


def _grouped_mmq_pair_forward(
    input: torch.Tensor,
    first_packed_weight: torch.Tensor,
    second_packed_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = _dim_or_zero(input, 0)
    in_features = _dim_or_zero(input, 1)
    first_output = torch.empty(
        (rows, out_features), dtype=input.dtype, device=input.device
    )
    second_output = torch.empty_like(first_output)
    workspace = torch.empty(
        grouped_quant_workspace_elements(input.numel()),
        dtype=torch.uint8,
        device=input.device,
    )
    tile = MMQ_ROW_TASK_TILES.get(
        ("grouped_pair_fwd", quant_type, out_features, in_features, rows), 0
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, input.device)
    torch.ops.torch_ggml_ops._grouped_mmq_pair_launch.default(
        input,
        first_packed_weight,
        second_packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        first_output,
        second_output,
        workspace,
        *tasks,
    )
    return first_output, second_output


def _grouped_mmq_pair_backward(
    first_grad_output: torch.Tensor,
    second_grad_output: torch.Tensor,
    first_packed_weight: torch.Tensor,
    second_packed_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(first_grad_output, 0)
    out_features = _dim_or_zero(first_packed_weight, 1)
    grad_input = torch.empty(
        (rows, in_features),
        dtype=first_grad_output.dtype,
        device=first_grad_output.device,
    )
    tile = MMQ_ROW_TASK_TILES.get(
        ("grouped_pair_bwd", quant_type, out_features, in_features, rows), 0
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, first_grad_output.device)
    torch.ops.torch_ggml_ops._grouped_mmq_pair_grad_input_launch.default(
        first_grad_output,
        second_grad_output,
        first_packed_weight,
        second_packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input


class _GroupedMmqPairFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        first_packed_weight: torch.Tensor,
        second_packed_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.quant_type = quant_type
        ctx.in_features = _dim_or_zero(input, 1)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                first_packed_weight,
                second_packed_weight,
                expert_indices,
                expert_offsets,
            )
        return _grouped_mmq_pair_forward(
            input,
            first_packed_weight,
            second_packed_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_input = None
        if ctx.needs_input_grad[0]:
            pair = _normalize_pair_grads(*grad_outputs)
            if pair is None:
                return grad_input, None, None, None, None, None, None
            (
                first_packed_weight,
                second_packed_weight,
                expert_indices,
                expert_offsets,
            ) = ctx.saved_tensors
            grad_input = _grouped_mmq_pair_backward(
                pair[0],
                pair[1],
                first_packed_weight,
                second_packed_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None, None


def _grouped_mmb_prepacked_forward(
    input: torch.Tensor,
    prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(input, 0)
    in_features = _dim_or_zero(input, 1)
    output = torch.empty((rows, out_features), dtype=input.dtype, device=input.device)
    tile = _mmb_row_task_tile(
        "grouped_fwd", quant_type, out_features, in_features, rows
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, input.device)
    torch.ops.torch_ggml_ops._grouped_mmb_prepacked_launch.default(
        input,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        output,
        *tasks,
    )
    return output


def _grouped_mmb_prepacked_backward(
    grad_output: torch.Tensor,
    prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(grad_output, 0)
    out_features = _dim_or_zero(grad_output, 1)
    grad_input = torch.empty(
        (rows, in_features), dtype=grad_output.dtype, device=grad_output.device
    )
    tile = _mmb_row_task_tile(
        "grouped_bwd", quant_type, out_features, in_features, rows
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, grad_output.device)
    torch.ops.torch_ggml_ops._grouped_mmb_prepacked_grad_input_launch.default(
        grad_output,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input


class _GroupedMmbPrepackedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        prepacked_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> torch.Tensor:
        ctx.quant_type = quant_type
        ctx.in_features = _dim_or_zero(input, 1)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(prepacked_weight, expert_indices, expert_offsets)
        return _grouped_mmb_prepacked_forward(
            input,
            prepacked_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            prepacked_weight, expert_indices, expert_offsets = ctx.saved_tensors
            grad_input = _grouped_mmb_prepacked_backward(
                grad_output,
                prepacked_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None


def _grouped_mmb_prepacked_pair_forward(
    input: torch.Tensor,
    first_prepacked_weight: torch.Tensor,
    second_prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = _dim_or_zero(input, 0)
    in_features = _dim_or_zero(input, 1)
    first_output = torch.empty(
        (rows, out_features), dtype=input.dtype, device=input.device
    )
    second_output = torch.empty_like(first_output)
    tile = _mmb_row_task_tile(
        "grouped_pair_fwd", quant_type, out_features, in_features, rows
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, input.device)
    torch.ops.torch_ggml_ops._grouped_mmb_prepacked_pair_launch.default(
        input,
        first_prepacked_weight,
        second_prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        first_output,
        second_output,
        *tasks,
    )
    return first_output, second_output


def _grouped_mmb_prepacked_pair_backward(
    first_grad_output: torch.Tensor,
    second_grad_output: torch.Tensor,
    first_prepacked_weight: torch.Tensor,
    second_prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    in_features: int,
) -> torch.Tensor:
    rows = _dim_or_zero(first_grad_output, 0)
    out_features = _dim_or_zero(first_grad_output, 1)
    grad_input = torch.empty(
        (rows, in_features),
        dtype=first_grad_output.dtype,
        device=first_grad_output.device,
    )
    tile = _mmb_row_task_tile(
        "grouped_pair_bwd", quant_type, out_features, in_features, rows
    )
    tasks = _task_bank(rows, expert_indices.numel(), tile, first_grad_output.device)
    torch.ops.torch_ggml_ops._grouped_mmb_prepacked_pair_grad_input_launch.default(
        first_grad_output,
        second_grad_output,
        first_prepacked_weight,
        second_prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input


class _GroupedMmbPrepackedPairFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        first_prepacked_weight: torch.Tensor,
        second_prepacked_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.quant_type = quant_type
        ctx.in_features = _dim_or_zero(input, 1)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
            )
        return _grouped_mmb_prepacked_pair_forward(
            input,
            first_prepacked_weight,
            second_prepacked_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_input = None
        if ctx.needs_input_grad[0]:
            pair = _normalize_pair_grads(*grad_outputs)
            if pair is None:
                return grad_input, None, None, None, None, None, None
            (
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
            ) = ctx.saved_tensors
            grad_input = _grouped_mmb_prepacked_pair_backward(
                pair[0],
                pair[1],
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None, None


mmq = _MmqFunction.apply
batched_mmq = _BatchedMmqFunction.apply
grouped_mmq = _GroupedMmqFunction.apply
grouped_mmq_pair = _GroupedMmqPairFunction.apply
grouped_mmb_prepacked = _GroupedMmbPrepackedFunction.apply
grouped_mmb_prepacked_pair = _GroupedMmbPrepackedPairFunction.apply
