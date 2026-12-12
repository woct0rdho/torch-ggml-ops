#pragma once

#include "bundle.h"
#include "validation.cuh"

#include <torch/csrc/stable/accelerator.h>

#include <cstdint>

namespace torch_ggml_ops::ops {

inline void validate_grouped_serial_grid(
        const bundle::MmqDeploymentRecord & record,
        const GroupedMmqShape & shape) {
    STD_TORCH_CHECK(
        static_cast<std::int64_t>(shape.num_groups) * record.grid_y_scale <=
            kMaxGroupedRoutes,
        "grouped launch grid_y exceeds launch limit");
}

inline int resolve_mmq_task_capacity(
        const bundle::MmqDeploymentRecord & record,
        const GroupedMmqShape & shape) {
    if (record.row_task_rows == 0) {
        return 0;
    }
    const int max_tasks =
        row_task_capacity_for(shape.rows, shape.num_groups, record.row_task_rows);
    STD_TORCH_CHECK(
        max_tasks <= kMaxGroupedRoutes,
        "grouped row-task capacity exceeds launch limit");
    STD_TORCH_CHECK(
        record.row_task_capacity == 0 || max_tasks <= record.row_task_capacity,
        "grouped row-task capacity exceeds deployment bound");
    return max_tasks;
}

inline void validate_2d_output(
        const Tensor & output,
        const Tensor & reference,
        int rows,
        int columns,
        const char * name) {
    validate_explicit_buffer(
        output,
        reference,
        ScalarType::BFloat16,
        static_cast<std::int64_t>(rows) * columns,
        name);
    STD_TORCH_CHECK(
        output.dim() == 2 && output.size(0) == rows && output.size(1) == columns,
        name,
        " must have shape [rows, columns]");
}

inline void launch_row_task_setup(
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        Tensor & task_count,
        Tensor & task_experts,
        Tensor & task_row_starts,
        Tensor & task_row_ends,
        int num_experts,
        int num_groups,
        int rows,
        int row_tile,
        int task_capacity,
        hipStream_t stream) {
    bundle::launch_grouped_row_task_setup(
        static_cast<const std::int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const std::int32_t *>(expert_offsets.const_data_ptr()),
        static_cast<std::int32_t *>(task_count.mutable_data_ptr()),
        static_cast<std::int32_t *>(task_experts.mutable_data_ptr()),
        static_cast<std::int32_t *>(task_row_starts.mutable_data_ptr()),
        static_cast<std::int32_t *>(task_row_ends.mutable_data_ptr()),
        num_experts,
        num_groups,
        rows,
        row_tile,
        task_capacity,
        stream);
}

inline void grouped_mmq_launch(
        const Tensor & input,
        const Tensor & packed_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor output,
        Tensor workspace,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmqShape shape = validate_grouped_mmq(
        input, packed_weight, expert_indices, expert_offsets, quant_type, out_features, false);
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kGroupedFwd,
        static_cast<std::int32_t>(quant_type),
        1,
        shape.rows,
        shape.out_features,
        shape.in_features);
    const int max_tasks = resolve_mmq_task_capacity(record, shape);
    validate_2d_output(output, input, shape.rows, shape.out_features, "output");
    validate_explicit_vector(
        workspace, input, ScalarType::Byte, shape.workspace_bytes, "workspace");
    validate_task_bank(
        task_count, task_experts, task_row_starts, task_row_ends, input, max_tasks);

    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    bundle::launch_quantize(
        record.producer,
        input.const_data_ptr(),
        workspace.mutable_data_ptr(),
        shape.rows,
        shape.rows,
        shape.in_features,
        stream);
    if (max_tasks > 0) {
        launch_row_task_setup(
            expert_indices,
            expert_offsets,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            shape.num_experts,
            shape.num_groups,
            shape.rows,
            record.row_task_rows,
            max_tasks,
            stream);
        bundle::launch_grouped_forward_row_tasks(
            record,
            static_cast<const char *>(packed_weight.const_data_ptr()),
            static_cast<const int *>(workspace.const_data_ptr()),
            output.mutable_data_ptr(),
            static_cast<const std::int32_t *>(task_count.const_data_ptr()),
            static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
            max_tasks,
            shape.rows,
            shape.bytes_per_expert,
            stream);
        return;
    }
    validate_grouped_serial_grid(record, shape);
    bundle::launch_grouped_forward(
        record,
        static_cast<const char *>(packed_weight.const_data_ptr()),
        static_cast<const int *>(workspace.const_data_ptr()),
        output.mutable_data_ptr(),
        static_cast<const std::int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const std::int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmq_grad_input_launch(
        const Tensor & grad_output,
        const Tensor & packed_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmqShape shape = validate_grouped_mmq(
        grad_output, packed_weight, expert_indices, expert_offsets, quant_type, in_features, true);
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kGroupedBwd,
        static_cast<std::int32_t>(quant_type),
        1,
        shape.rows,
        shape.out_features,
        shape.in_features);
    const int max_tasks = resolve_mmq_task_capacity(record, shape);
    validate_2d_output(
        grad_input, grad_output, shape.rows, shape.in_features, "grad_input");
    validate_task_bank(
        task_count, task_experts, task_row_starts, task_row_ends, grad_output, max_tasks);

    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    hipStream_t stream = current_stream(grad_output);
    if (max_tasks > 0) {
        launch_row_task_setup(
            expert_indices,
            expert_offsets,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            shape.num_experts,
            shape.num_groups,
            shape.rows,
            record.row_task_rows,
            max_tasks,
            stream);
        bundle::launch_grouped_backward_row_tasks(
            record,
            grad_output.const_data_ptr(),
            static_cast<const char *>(packed_weight.const_data_ptr()),
            grad_input.mutable_data_ptr(),
            static_cast<const std::int32_t *>(task_count.const_data_ptr()),
            static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
            max_tasks,
            shape.bytes_per_expert,
            stream);
        return;
    }
    validate_grouped_serial_grid(record, shape);
    bundle::launch_grouped_backward(
        record,
        grad_output.const_data_ptr(),
        static_cast<const char *>(packed_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        static_cast<const std::int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const std::int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmq_pair_launch(
        const Tensor & input,
        const Tensor & first_packed_weight,
        const Tensor & second_packed_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor first_output,
        Tensor second_output,
        Tensor workspace,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmqShape shape = validate_grouped_mmq(
        input, first_packed_weight, expert_indices, expert_offsets, quant_type, out_features, false);
    const GroupedMmqShape second_shape = validate_grouped_mmq(
        input, second_packed_weight, expert_indices, expert_offsets, quant_type, out_features, false);
    STD_TORCH_CHECK(
        shape.num_experts == second_shape.num_experts &&
            shape.bytes_per_expert == second_shape.bytes_per_expert,
        "paired packed weights must share identical shapes");
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kGroupedPairFwd,
        static_cast<std::int32_t>(quant_type),
        1,
        shape.rows,
        shape.out_features,
        shape.in_features);
    const int max_tasks = resolve_mmq_task_capacity(record, shape);
    validate_2d_output(
        first_output, input, shape.rows, shape.out_features, "first_output");
    validate_2d_output(
        second_output, input, shape.rows, shape.out_features, "second_output");
    validate_explicit_vector(
        workspace, input, ScalarType::Byte, shape.workspace_bytes, "workspace");
    validate_task_bank(
        task_count, task_experts, task_row_starts, task_row_ends, input, max_tasks);

    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    bundle::launch_quantize(
        record.producer,
        input.const_data_ptr(),
        workspace.mutable_data_ptr(),
        shape.rows,
        shape.rows,
        shape.in_features,
        stream);
    if (max_tasks > 0) {
        launch_row_task_setup(
            expert_indices,
            expert_offsets,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            shape.num_experts,
            shape.num_groups,
            shape.rows,
            record.row_task_rows,
            max_tasks,
            stream);
        bundle::launch_grouped_pair_forward_row_tasks(
            record,
            static_cast<const char *>(first_packed_weight.const_data_ptr()),
            static_cast<const char *>(second_packed_weight.const_data_ptr()),
            static_cast<const int *>(workspace.const_data_ptr()),
            first_output.mutable_data_ptr(),
            second_output.mutable_data_ptr(),
            static_cast<const std::int32_t *>(task_count.const_data_ptr()),
            static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
            max_tasks,
            shape.rows,
            shape.bytes_per_expert,
            stream);
        return;
    }
    validate_grouped_serial_grid(record, shape);
    bundle::launch_grouped_pair_forward(
        record,
        static_cast<const char *>(first_packed_weight.const_data_ptr()),
        static_cast<const char *>(second_packed_weight.const_data_ptr()),
        static_cast<const int *>(workspace.const_data_ptr()),
        first_output.mutable_data_ptr(),
        second_output.mutable_data_ptr(),
        static_cast<const std::int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const std::int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.out_features,
        shape.in_features,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmq_pair_grad_input_launch(
        const Tensor & first_grad_output,
        const Tensor & second_grad_output,
        const Tensor & first_packed_weight,
        const Tensor & second_packed_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmqShape shape = validate_grouped_mmq(
        first_grad_output,
        first_packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        true);
    const GroupedMmqShape second_shape = validate_grouped_mmq(
        second_grad_output,
        second_packed_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        true);
    STD_TORCH_CHECK(
        shape.rows == second_shape.rows &&
            shape.out_features == second_shape.out_features &&
            shape.num_experts == second_shape.num_experts &&
            shape.bytes_per_expert == second_shape.bytes_per_expert,
        "paired grouped backward tensors have inconsistent shapes");
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kGroupedPairBwd,
        static_cast<std::int32_t>(quant_type),
        1,
        shape.rows,
        shape.out_features,
        shape.in_features);
    const int max_tasks = resolve_mmq_task_capacity(record, shape);
    validate_2d_output(
        grad_input, first_grad_output, shape.rows, shape.in_features, "grad_input");
    validate_task_bank(
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        first_grad_output,
        max_tasks);

    torch::stable::accelerator::DeviceGuard guard(
        first_grad_output.get_device_index());
    hipStream_t stream = current_stream(first_grad_output);
    if (max_tasks > 0) {
        launch_row_task_setup(
            expert_indices,
            expert_offsets,
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            shape.num_experts,
            shape.num_groups,
            shape.rows,
            record.row_task_rows,
            max_tasks,
            stream);
        bundle::launch_grouped_pair_backward_row_tasks(
            record,
            first_grad_output.const_data_ptr(),
            second_grad_output.const_data_ptr(),
            static_cast<const char *>(first_packed_weight.const_data_ptr()),
            static_cast<const char *>(second_packed_weight.const_data_ptr()),
            grad_input.mutable_data_ptr(),
            static_cast<const std::int32_t *>(task_count.const_data_ptr()),
            static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
            static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
            max_tasks,
            shape.num_experts,
            shape.rows,
            shape.bytes_per_expert,
            stream);
        return;
    }
    validate_grouped_serial_grid(record, shape);
    bundle::launch_grouped_pair_backward(
        record,
        first_grad_output.const_data_ptr(),
        second_grad_output.const_data_ptr(),
        static_cast<const char *>(first_packed_weight.const_data_ptr()),
        static_cast<const char *>(second_packed_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        static_cast<const std::int64_t *>(expert_indices.const_data_ptr()),
        static_cast<const std::int32_t *>(expert_offsets.const_data_ptr()),
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmb_prepacked_launch(
        const Tensor & input,
        const Tensor & prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor output,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmbShape shape = validate_grouped_mmb(
        bundle::kGroupedFwd,
        input,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends);
    validate_2d_output(output, input, shape.rows, shape.out_features, "output");
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    launch_row_task_setup(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.record->row_task_rows,
        shape.task_capacity,
        stream);
    bundle::launch_grouped_mmb_single(
        *shape.record,
        input.const_data_ptr(),
        static_cast<const char *>(prepacked_weight.const_data_ptr()),
        output.mutable_data_ptr(),
        static_cast<const std::int32_t *>(task_count.const_data_ptr()),
        static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
        shape.task_capacity,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmb_prepacked_grad_input_launch(
        const Tensor & grad_output,
        const Tensor & prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmbShape shape = validate_grouped_mmb(
        bundle::kGroupedBwd,
        grad_output,
        prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends);
    validate_2d_output(
        grad_input, grad_output, shape.rows, shape.in_features, "grad_input");
    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    hipStream_t stream = current_stream(grad_output);
    launch_row_task_setup(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.record->row_task_rows,
        shape.task_capacity,
        stream);
    bundle::launch_grouped_mmb_single(
        *shape.record,
        grad_output.const_data_ptr(),
        static_cast<const char *>(prepacked_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        static_cast<const std::int32_t *>(task_count.const_data_ptr()),
        static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
        shape.task_capacity,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmb_prepacked_pair_launch(
        const Tensor & input,
        const Tensor & first_prepacked_weight,
        const Tensor & second_prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor first_output,
        Tensor second_output,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmbShape shape = validate_grouped_mmb(
        bundle::kGroupedPairFwd,
        input,
        first_prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        out_features,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends);
    validate_mmb_bank(
        second_prepacked_weight, input, "second_prepacked_weight");
    STD_TORCH_CHECK(
        second_prepacked_weight.size(0) == shape.num_experts &&
            second_prepacked_weight.size(1) == shape.bytes_per_expert,
        "second_prepacked_weight shape must match first_prepacked_weight");
    validate_2d_output(
        first_output, input, shape.rows, shape.out_features, "first_output");
    validate_2d_output(
        second_output, input, shape.rows, shape.out_features, "second_output");
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    launch_row_task_setup(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.record->row_task_rows,
        shape.task_capacity,
        stream);
    bundle::launch_grouped_mmb_pair_forward(
        *shape.record,
        static_cast<const char *>(first_prepacked_weight.const_data_ptr()),
        static_cast<const char *>(second_prepacked_weight.const_data_ptr()),
        input.const_data_ptr(),
        first_output.mutable_data_ptr(),
        second_output.mutable_data_ptr(),
        static_cast<const std::int32_t *>(task_count.const_data_ptr()),
        static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
        shape.task_capacity,
        shape.bytes_per_expert,
        stream);
}

inline void grouped_mmb_prepacked_pair_grad_input_launch(
        const Tensor & first_grad_output,
        const Tensor & second_grad_output,
        const Tensor & first_prepacked_weight,
        const Tensor & second_prepacked_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input,
        Tensor task_count,
        Tensor task_experts,
        Tensor task_row_starts,
        Tensor task_row_ends) {
    const GroupedMmbShape shape = validate_grouped_mmb(
        bundle::kGroupedPairBwd,
        first_grad_output,
        first_prepacked_weight,
        expert_indices,
        expert_offsets,
        quant_type,
        in_features,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends);
    validate_cuda_tensor(
        second_grad_output,
        first_grad_output,
        ScalarType::BFloat16,
        kVectorAlignment,
        "second_grad_output");
    STD_TORCH_CHECK(
        second_grad_output.dim() == 2 &&
            second_grad_output.size(0) == shape.rows &&
            second_grad_output.size(1) == shape.out_features,
        "second_grad_output must have shape [rows, out_features]");
    validate_mmb_bank(
        second_prepacked_weight, first_grad_output, "second_prepacked_weight");
    STD_TORCH_CHECK(
        second_prepacked_weight.size(0) == shape.num_experts &&
            second_prepacked_weight.size(1) == shape.bytes_per_expert,
        "second_prepacked_weight shape must match first_prepacked_weight");
    validate_2d_output(
        grad_input, first_grad_output, shape.rows, shape.in_features, "grad_input");
    torch::stable::accelerator::DeviceGuard guard(
        first_grad_output.get_device_index());
    hipStream_t stream = current_stream(first_grad_output);
    launch_row_task_setup(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        shape.num_experts,
        shape.num_groups,
        shape.rows,
        shape.record->row_task_rows,
        shape.task_capacity,
        stream);
    bundle::launch_grouped_mmb_pair_backward(
        *shape.record,
        first_grad_output.const_data_ptr(),
        second_grad_output.const_data_ptr(),
        static_cast<const char *>(first_prepacked_weight.const_data_ptr()),
        static_cast<const char *>(second_prepacked_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        static_cast<const std::int32_t *>(task_count.const_data_ptr()),
        static_cast<const std::int32_t *>(task_experts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_starts.const_data_ptr()),
        static_cast<const std::int32_t *>(task_row_ends.const_data_ptr()),
        shape.task_capacity,
        shape.bytes_per_expert,
        stream);
}

} // namespace torch_ggml_ops::ops
