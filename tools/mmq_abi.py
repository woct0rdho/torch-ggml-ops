"""Typed kernel argument layouts shared by emission, launch, and inspection.

The machine that turns a layout into a kernarg segment is the package's
(`tools.hip_module`), because the wheel launches kernels with it. What lives
here is the declaration of every public signature: the argument order, kind and
width that the emitted wrappers and the launch sites must agree on.
"""

from tools.hip_module import (
    KernelAbi,
    KernelValueType,
    pointer_argument,
    value_argument,
)

ORDINARY_FORWARD_ABI = KernelAbi(
    (
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("output", KernelValueType.BFloat16),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("nrows_activation_padded", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
    )
)

DENSE_BACKWARD_SPLIT_K_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("partials", KernelValueType.Struct),
        value_argument("rows", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("in_features", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("split_chunk", KernelValueType.UInt32),
    )
)

SPLIT_K_REDUCE_ABI = KernelAbi(
    (
        pointer_argument("partials", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("rows", KernelValueType.UInt32),
        value_argument("in_features", KernelValueType.UInt32),
        value_argument("splits", KernelValueType.UInt32),
    )
)

ORDINARY_BACKWARD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("rows", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("in_features", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
    )
)

GROUPED_BACKWARD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("rows", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_BACKWARD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_BACKWARD_PAIR_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_packed_weight", KernelValueType.Struct),
        pointer_argument("second_packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("rows", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_BACKWARD_PAIR_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_packed_weight", KernelValueType.Struct),
        pointer_argument("second_packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        pointer_argument("num_experts", KernelValueType.Int32),
        pointer_argument("rows", KernelValueType.Int32),
        pointer_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_FORWARD_ABI = KernelAbi(
    (
        pointer_argument("weights", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_FORWARD_PAIR_ABI = KernelAbi(
    (
        pointer_argument("weights_first", KernelValueType.Struct),
        pointer_argument("weights_second", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst_first", KernelValueType.BFloat16),
        pointer_argument("dst_second", KernelValueType.BFloat16),
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_FORWARD_PAIR_BANK_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("weights_first", KernelValueType.Struct),
        pointer_argument("weights_second", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst_first", KernelValueType.BFloat16),
        pointer_argument("dst_second", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_FORWARD_PAIR_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("weights_first", KernelValueType.Struct),
        pointer_argument("weights_second", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst_first", KernelValueType.BFloat16),
        pointer_argument("dst_second", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.UInt32),
        value_argument("nrows_weight", KernelValueType.UInt32),
        value_argument("nrows_activation", KernelValueType.UInt32),
        value_argument("blocks_per_weight_row", KernelValueType.UInt32),
        value_argument("bytes_per_expert", KernelValueType.UInt64),
    )
)

GROUPED_FORWARD_ROW_TASK_ABI = KernelAbi(
    (
        pointer_argument("weights", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("nrows_activation", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

# The prepacked family's three signatures are declared in
# `tools.mmb_hip_launch`, beside the launcher that packs them, because the
# wheel launches them. They are not entries of this file: what the public
# signatures here describe is the native launch contract, which an MMB artifact
# is not part of.

# The device route-task setup kernel: the route, the bank it fills, and the
# expert bound and row tile the bank is sized for.
GROUPED_MMB_ABI = KernelAbi(
    (
        pointer_argument("activations", KernelValueType.BFloat16),
        pointer_argument("prepacked", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_MMB_PAIR_FORWARD_ABI = KernelAbi(
    (
        pointer_argument("first_prepacked", KernelValueType.Struct),
        pointer_argument("second_prepacked", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.BFloat16),
        pointer_argument("first_dst", KernelValueType.BFloat16),
        pointer_argument("second_dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)

GROUPED_MMB_PAIR_BACKWARD_ABI = KernelAbi(
    (
        pointer_argument("first_grad_output", KernelValueType.BFloat16),
        pointer_argument("second_grad_output", KernelValueType.BFloat16),
        pointer_argument("first_prepacked", KernelValueType.Struct),
        pointer_argument("second_prepacked", KernelValueType.Struct),
        pointer_argument("dst", KernelValueType.BFloat16),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("bytes_per_expert", KernelValueType.Int64),
    )
)


ROW_TASK_SETUP_ABI = KernelAbi(
    (
        pointer_argument("expert_indices", KernelValueType.Int64),
        pointer_argument("expert_offsets", KernelValueType.Int32),
        pointer_argument("task_count", KernelValueType.Int32),
        pointer_argument("task_experts", KernelValueType.Int32),
        pointer_argument("task_row_starts", KernelValueType.Int32),
        pointer_argument("task_row_ends", KernelValueType.Int32),
        value_argument("num_experts", KernelValueType.Int32),
        value_argument("num_groups", KernelValueType.Int32),
        value_argument("nrows_activation", KernelValueType.Int32),
        value_argument("row_tile", KernelValueType.Int32),
    )
)

Q8_1_QUANTIZER_ABI = KernelAbi(
    (
        pointer_argument("input", KernelValueType.BFloat16),
        pointer_argument("output", KernelValueType.Struct),
        value_argument("rows", KernelValueType.Int64),
        value_argument("rows_padded", KernelValueType.Int64),
        value_argument("k", KernelValueType.Int64),
    )
)

FIXED_GROUPED_FORWARD_ABI = KernelAbi(
    (
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("activations", KernelValueType.Struct),
        pointer_argument("output", KernelValueType.BFloat16),
        value_argument("tokens", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("bytes_per_group", KernelValueType.UInt64),
    )
)

FIXED_GROUPED_BACKWARD_ABI = KernelAbi(
    (
        pointer_argument("grad_output", KernelValueType.BFloat16),
        pointer_argument("packed_weight", KernelValueType.Struct),
        pointer_argument("grad_input", KernelValueType.BFloat16),
        value_argument("tokens", KernelValueType.UInt32),
        value_argument("out_features", KernelValueType.UInt32),
        value_argument("bytes_per_group", KernelValueType.UInt64),
    )
)
