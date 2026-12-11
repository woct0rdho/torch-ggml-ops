#pragma once

#include "mmb_grouped_validation.cuh"
#include "mmq_bundle.h"

#include <torch/csrc/stable/accelerator.h>

namespace {

// One prepacked projection over one route bank: fill the bank's task
// descriptors on the device, then multiply over them. The records this resolves
// are keyed by the shape and the batch range the row serves, so the same call
// serves every batch its row covers.
void grouped_mmb_launch_cuda(
        const Tensor & input,
        const Tensor & prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        int64_t quant_type,
        int64_t out_features,
        Tensor output,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMMBShape shape = validate_grouped_mmb(
        torch_ggml_ops::mmq_bundle::kGroupedForward,
        input,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        out_features,
        input.size(1));
    torch_ggml_ops::mmq_bundle::require_prepacked_deployment(
        torch_ggml_ops::mmq_bundle::kGroupedForward,
        static_cast<std::int32_t>(quant_type),
        shape.rows, shape.out_features, shape.in_features);
    validate_grouped_mmb_output(
        output, input, shape.rows, shape.out_features, "output");
    validate_grouped_mmb_tasks(
        task_count, task_experts, task_row_starts, task_row_ends, input);
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    torch_ggml_ops::mmq_bundle::launch_grouped_mmb_row_tasks(
        static_cast<std::int32_t>(quant_type),
        static_cast<const __hip_bfloat16 *>(input.const_data_ptr()),
        static_cast<const char *>(prepacked_weight.const_data_ptr()),
        static_cast<__hip_bfloat16 *>(output.mutable_data_ptr()),
        static_cast<const int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        static_cast<std::int64_t>(prepacked_weight.numel()) / shape.num_experts,
        task_count.mutable_data_ptr(),
        task_experts.mutable_data_ptr(),
        task_row_starts.mutable_data_ptr(),
        task_row_ends.mutable_data_ptr(),
        static_cast<int>(task_experts.numel()),
        current_stream(input));
}

void grouped_mmb_grad_input_launch_cuda(
        const Tensor & grad_output,
        const Tensor & prepacked_weight,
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
        torch_ggml_ops::mmq_bundle::kGroupedBackward,
        grad_output,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        out_features,
        in_features);
    torch_ggml_ops::mmq_bundle::require_prepacked_deployment(
        torch_ggml_ops::mmq_bundle::kGroupedBackward,
        static_cast<std::int32_t>(quant_type),
        shape.rows, shape.out_features, shape.in_features);
    validate_grouped_mmb_output(
        grad_input, grad_output, shape.rows, shape.in_features, "grad_input");
    validate_grouped_mmb_tasks(
        task_count, task_experts, task_row_starts, task_row_ends, grad_output);
    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    torch_ggml_ops::mmq_bundle::launch_grouped_mmb_grad_input_row_tasks(
        static_cast<std::int32_t>(quant_type),
        static_cast<const __hip_bfloat16 *>(grad_output.const_data_ptr()),
        static_cast<const char *>(prepacked_weight.const_data_ptr()),
        static_cast<__hip_bfloat16 *>(grad_input.mutable_data_ptr()),
        static_cast<const int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        static_cast<std::int64_t>(prepacked_weight.numel()) / shape.num_experts,
        task_count.mutable_data_ptr(),
        task_experts.mutable_data_ptr(),
        task_row_starts.mutable_data_ptr(),
        task_row_ends.mutable_data_ptr(),
        static_cast<int>(task_experts.numel()),
        current_stream(grad_output));
}

} // namespace
