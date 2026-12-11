"""Shared runtime sizing contract between Python callers and native C++ validation."""

QUANT_WORKSPACE_BLOCK_VALUES = 128
QUANT_WORKSPACE_BLOCK_BYTES = 144
# Trailing guard band for grouped MMQ_FRAGMENT_ACT kernels that load a full J
# tile of activation metadata/blocks past the last active row of an expert.
QUANT_WORKSPACE_FRAGMENT_TAIL_BYTES = 128 * QUANT_WORKSPACE_BLOCK_BYTES


def quant_workspace_elements(numel: int) -> int:
    """Return the exact uint8 byte count of one dense/batched Q8_1 workspace."""

    return numel // QUANT_WORKSPACE_BLOCK_VALUES * QUANT_WORKSPACE_BLOCK_BYTES


def grouped_quant_workspace_elements(numel: int) -> int:
    """Return the uint8 byte count of one routed grouped Q8_1 workspace with guard tail."""

    return quant_workspace_elements(numel) + QUANT_WORKSPACE_FRAGMENT_TAIL_BYTES


def row_task_capacity(
    aggregate_rows: int, route_entries: int, row_task_rows: int
) -> int:
    """Tight upper bound on device row-task descriptors for one routed batch."""

    active_upper = min(aggregate_rows, route_entries)
    return (aggregate_rows - active_upper) // row_task_rows + active_upper
