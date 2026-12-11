"""Allocate the operands of a prepacked launch, and launch it.

This is the allocating layer beside `torch_ggml_ops.mmq_cuda`, and it does the
same thing: size the outputs and the route's task bank from the tensors' own
shapes, then call one private launch operator. A prepacked body reads raw BF16
activations, so unlike MMQ this layer allocates no Q8_1 workspace.

Nothing is validated here. The native operator owns the contract - dtype, device,
contiguity, alignment, the prepacked bank's size, the route's bounds, the task
bank's capacity and the deployment record itself - and it fails closed before it
launches anything, so a second check in Python would only be a copy that can
disagree.
"""

import torch

from .deployment_records import MMB_ROW_TASK_TILES
from .runtime_contract import paired_row_task_capacity


def row_task_tile(
    operation: str, quant_type: int, out_features: int, in_features: int, rows: int
) -> int:
    """Return the rows one workgroup covers, for the bank this launch needs.

    A prepacked record serves a batch range, so its tile is keyed by the top of
    that range: the narrowest bucket that covers `rows` wins, and `0` is the row
    that serves every batch of its shape. The native launch resolves the same
    record, and it rejects a bank whose capacity is not this tile's.
    """

    key = (operation, quant_type, out_features, in_features)
    buckets = sorted(
        (
            (rows_max, tile)
            for (
                row_operation,
                row_quant,
                row_out,
                row_in,
                rows_max,
            ), tile in MMB_ROW_TASK_TILES.items()
            if (row_operation, row_quant, row_out, row_in) == key
        ),
        key=lambda bucket: (bucket[0] == 0, bucket[0]),
    )
    for rows_max, tile in buckets:
        if rows_max == 0 or rows <= rows_max:
            return tile
    # An unserved key has no tile, and this layer does not diagnose it: the
    # native launch owns the deployment key and reports it. Sizing nothing at
    # all is how a zero-length bank reaches that check.
    return 0


def _task_bank(
    rows: int, route_entries: int, row_tile: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the four planes of one route's device task bank."""

    capacity = (
        paired_row_task_capacity(rows, route_entries, row_tile) if row_tile else 0
    )
    count = torch.empty(1 if row_tile else 0, dtype=torch.int32, device=device)
    experts = torch.empty(capacity, dtype=torch.int32, device=device)
    row_starts = torch.empty(capacity, dtype=torch.int32, device=device)
    row_ends = torch.empty(capacity, dtype=torch.int32, device=device)
    return count, experts, row_starts, row_ends


def grouped_mmb_prepacked_cuda(
    input: torch.Tensor,
    prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> torch.Tensor:
    rows, in_features = input.shape
    output = torch.empty((rows, out_features), dtype=input.dtype, device=input.device)
    tasks = _task_bank(
        rows,
        expert_indices.numel(),
        row_task_tile("GroupedForward", quant_type, out_features, in_features, rows),
        input.device,
    )
    torch.ops.torch_ggml_ops._grouped_mmb_launch.default(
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


def grouped_mmb_prepacked_grad_input(
    grad_output: torch.Tensor,
    prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    rows = grad_output.shape[0]
    grad_input = torch.empty(
        (rows, in_features), dtype=grad_output.dtype, device=grad_output.device
    )
    tasks = _task_bank(
        rows,
        expert_indices.numel(),
        row_task_tile("GroupedBackward", quant_type, out_features, in_features, rows),
        grad_output.device,
    )
    torch.ops.torch_ggml_ops._grouped_mmb_grad_input_launch.default(
        grad_output,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input


def grouped_mmb_prepacked_pair_cuda(
    input: torch.Tensor,
    first_prepacked_weight: torch.Tensor,
    second_prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, in_features = input.shape
    first_output = torch.empty(
        (rows, out_features), dtype=input.dtype, device=input.device
    )
    second_output = torch.empty_like(first_output)
    tasks = _task_bank(
        rows,
        expert_indices.numel(),
        row_task_tile(
            "GroupedForwardPair", quant_type, out_features, in_features, rows
        ),
        input.device,
    )
    torch.ops.torch_ggml_ops._grouped_mmb_pair_launch.default(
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


def grouped_mmb_prepacked_pair_grad_input(
    first_grad_output: torch.Tensor,
    second_grad_output: torch.Tensor,
    first_prepacked_weight: torch.Tensor,
    second_prepacked_weight: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    quant_type: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    rows = first_grad_output.shape[0]
    grad_input = torch.empty(
        (rows, in_features),
        dtype=first_grad_output.dtype,
        device=first_grad_output.device,
    )
    tasks = _task_bank(
        rows,
        expert_indices.numel(),
        row_task_tile(
            "GroupedBackwardPair", quant_type, out_features, in_features, rows
        ),
        first_grad_output.device,
    )
    torch.ops.torch_ggml_ops._grouped_mmb_pair_grad_input_launch.default(
        first_grad_output,
        second_grad_output,
        first_prepacked_weight,
        second_prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        in_features,
        grad_input,
        *tasks,
    )
    return grad_input
