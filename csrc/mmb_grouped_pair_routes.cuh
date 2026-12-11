#pragma once

#include "mmb_grouped_validation.cuh"
#include "mmq_bundle.h"

#include <torch/csrc/stable/accelerator.h>

namespace {

// The paired prepacked projections. The forward writes both banks' outputs in
// one launch, with the bank in the low bit of the fastest grid axis. The
// gradient accumulates both into one output.
void grouped_mmb_pair_launch_cuda(
        const Tensor & input,
        const Tensor & first_prepacked_weight,
        const Tensor & second_prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        int64_t quant_type,
        int64_t out_features,
        Tensor first_output,
        Tensor second_output,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMMBShape shape = validate_grouped_mmb(
        torch_ggml_ops::mmq_bundle::kGroupedForwardPair,
        input,
        first_prepacked_weight,
        expert_indices,
        expert_offsets,
        out_features,
        input.size(1));
    torch_ggml_ops::mmq_bundle::require_prepacked_deployment(
        torch_ggml_ops::mmq_bundle::kGroupedForwardPair,
        static_cast<std::int32_t>(quant_type),
        shape.rows, shape.out_features, shape.in_features);
    STD_TORCH_CHECK(
        second_prepacked_weight.numel() == first_prepacked_weight.numel(),
        "both prepacked banks hold the same experts and shape");
    validate_grouped_mmb_output(
        first_output, input, shape.rows, shape.out_features, "first_output");
    validate_grouped_mmb_output(
        second_output, input, shape.rows, shape.out_features, "second_output");
    validate_grouped_mmb_tasks(
        task_count, task_experts, task_row_starts, task_row_ends, input);
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    torch_ggml_ops::mmq_bundle::launch_grouped_mmb_pair_forward_row_tasks(
        static_cast<std::int32_t>(quant_type),
        static_cast<const __hip_bfloat16 *>(input.const_data_ptr()),
        static_cast<const char *>(first_prepacked_weight.const_data_ptr()),
        static_cast<const char *>(second_prepacked_weight.const_data_ptr()),
        static_cast<__hip_bfloat16 *>(first_output.mutable_data_ptr()),
        static_cast<__hip_bfloat16 *>(second_output.mutable_data_ptr()),
        static_cast<const int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        static_cast<std::int64_t>(first_prepacked_weight.numel()) /
            shape.num_experts,
        task_count.mutable_data_ptr(),
        task_experts.mutable_data_ptr(),
        task_row_starts.mutable_data_ptr(),
        task_row_ends.mutable_data_ptr(),
        static_cast<int>(task_experts.numel()),
        current_stream(input));
}

void grouped_mmb_pair_grad_input_launch_cuda(
        const Tensor & first_grad_output,
        const Tensor & second_grad_output,
        const Tensor & first_prepacked_weight,
        const Tensor & second_prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        int64_t quant_type,
        int64_t out_features,
        int64_t in_features,
        Tensor grad_input,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMMBShape shape = validate_grouped_mmb(
        torch_ggml_ops::mmq_bundle::kGroupedBackwardPair,
        first_grad_output,
        first_prepacked_weight,
        expert_indices,
        expert_offsets,
        out_features,
        in_features);
    torch_ggml_ops::mmq_bundle::require_prepacked_deployment(
        torch_ggml_ops::mmq_bundle::kGroupedBackwardPair,
        static_cast<std::int32_t>(quant_type),
        shape.rows, shape.out_features, shape.in_features);
    STD_TORCH_CHECK(
        second_grad_output.get_device_index() ==
            first_grad_output.get_device_index(),
        "both cotangents must be on the same device");
    STD_TORCH_CHECK(
        second_grad_output.dim() == 2 &&
            second_grad_output.size(0) == shape.rows &&
            second_grad_output.size(1) == shape.out_features,
        "second_grad_output must have shape [rows, out_features]");
    STD_TORCH_CHECK(
        second_prepacked_weight.numel() == first_prepacked_weight.numel(),
        "both prepacked banks hold the same experts and shape");
    validate_grouped_mmb_output(
        grad_input, first_grad_output, shape.rows, shape.in_features, "grad_input");
    validate_grouped_mmb_tasks(
        task_count, task_experts, task_row_starts, task_row_ends,
        first_grad_output);
    torch::stable::accelerator::DeviceGuard guard(
        first_grad_output.get_device_index());
    torch_ggml_ops::mmq_bundle::launch_grouped_mmb_pair_backward_row_tasks(
        static_cast<std::int32_t>(quant_type),
        static_cast<const __hip_bfloat16 *>(first_grad_output.const_data_ptr()),
        static_cast<const __hip_bfloat16 *>(second_grad_output.const_data_ptr()),
        static_cast<const char *>(first_prepacked_weight.const_data_ptr()),
        static_cast<const char *>(second_prepacked_weight.const_data_ptr()),
        static_cast<__hip_bfloat16 *>(grad_input.mutable_data_ptr()),
        static_cast<const int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        static_cast<std::int64_t>(first_prepacked_weight.numel()) /
            shape.num_experts,
        task_count.mutable_data_ptr(),
        task_experts.mutable_data_ptr(),
        task_row_starts.mutable_data_ptr(),
        task_row_ends.mutable_data_ptr(),
        static_cast<int>(task_experts.numel()),
        current_stream(first_grad_output));
}

} // namespace
