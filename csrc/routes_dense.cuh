#pragma once

#include "bundle.h"
#include "validation.cuh"

#include <torch/csrc/stable/accelerator.h>

#include <cstdint>
#include <limits>

namespace torch_ggml_ops::ops {

inline void mmq_launch(
        const Tensor & input,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor output,
        Tensor workspace) {
    const DenseMmqShape shape =
        validate_dense_mmq(input, packed_weight, quant_type, out_features);
    validate_explicit_buffer(
        output,
        input,
        ScalarType::BFloat16,
        static_cast<std::int64_t>(shape.rows) * shape.out_features,
        "output");
    validate_replaced_final_dimension(output, input, shape.out_features, "output");
    validate_explicit_vector(
        workspace, input, ScalarType::Byte, shape.workspace_bytes, "workspace");
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    bundle::launch_quantize(
        shape.record->producer,
        input.const_data_ptr(),
        workspace.mutable_data_ptr(),
        shape.rows,
        shape.rows,
        shape.in_features,
        stream);
    bundle::launch_dense_forward(
        *shape.record,
        static_cast<const char *>(packed_weight.const_data_ptr()),
        static_cast<const int *>(workspace.const_data_ptr()),
        output.mutable_data_ptr(),
        shape.rows,
        shape.rows,
        shape.out_features,
        shape.in_features,
        stream);
}

inline void mmq_grad_input_launch(
        const Tensor & grad_output,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input) {
    const DenseMmqShape shape = validate_dense_mmq_backward(
        grad_output, packed_weight, quant_type, in_features);
    STD_TORCH_CHECK(
        shape.record->split_slices == 0,
        "this dense backward deployment uses split-K; call _mmq_grad_input_split_launch");
    validate_explicit_buffer(
        grad_input,
        grad_output,
        ScalarType::BFloat16,
        static_cast<std::int64_t>(shape.rows) * shape.in_features,
        "grad_input");
    validate_replaced_final_dimension(
        grad_input, grad_output, shape.in_features, "grad_input");
    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    bundle::launch_dense_backward(
        *shape.record,
        grad_output.const_data_ptr(),
        static_cast<const char *>(packed_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        shape.rows,
        shape.out_features,
        shape.in_features,
        shape.weight_block_values,
        current_stream(grad_output));
}

inline void mmq_grad_input_split_launch(
        const Tensor & grad_output,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor partials) {
    const DenseMmqShape shape = validate_dense_mmq_backward(
        grad_output, packed_weight, quant_type, in_features);
    const int slices = shape.record->split_slices;
    STD_TORCH_CHECK(
        slices > 0,
        "this dense backward deployment is not a split-K kernel");
    validate_explicit_buffer(
        partials,
        grad_output,
        ScalarType::Float,
        static_cast<std::int64_t>(slices) * shape.rows * shape.in_features,
        "partials");
    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    bundle::launch_dense_backward_split(
        *shape.record,
        grad_output.const_data_ptr(),
        static_cast<const char *>(packed_weight.const_data_ptr()),
        partials.mutable_data_ptr(),
        shape.rows,
        shape.out_features,
        shape.in_features,
        shape.weight_block_values,
        current_stream(grad_output));
}

inline void mmq_grad_input_split_reduce_launch(
        const Tensor & partials,
        Tensor grad_input,
        std::int64_t rows,
        std::int64_t in_features,
        std::int64_t slices) {
    STD_TORCH_CHECK(
        rows > 0 && in_features > 0 && slices > 0,
        "split-K reduction requires positive rows, in_features, and slices");
    STD_TORCH_CHECK(
        rows <= std::numeric_limits<int>::max() &&
            in_features <= std::numeric_limits<int>::max() &&
            slices <= std::numeric_limits<int>::max(),
        "split-K reduction dimensions exceed kernel limits");
    validate_explicit_buffer(
        partials,
        partials,
        ScalarType::Float,
        slices * rows * in_features,
        "partials");
    validate_explicit_buffer(
        grad_input,
        partials,
        ScalarType::BFloat16,
        rows * in_features,
        "grad_input");
    torch::stable::accelerator::DeviceGuard guard(partials.get_device_index());
    bundle::launch_dense_backward_split_reduce(
        partials.const_data_ptr(),
        grad_input.mutable_data_ptr(),
        static_cast<int>(rows),
        static_cast<int>(in_features),
        static_cast<int>(slices),
        current_stream(partials));
}

inline void batched_mmq_launch(
        const Tensor & input,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t out_features,
        Tensor output,
        Tensor workspace) {
    const BatchedMmqShape shape = validate_batched_mmq(
        input, packed_weight, quant_type, out_features, false);
    validate_explicit_buffer(
        output,
        input,
        ScalarType::BFloat16,
        static_cast<std::int64_t>(shape.total_rows) * shape.out_features,
        "output");
    validate_replaced_final_dimension(output, input, shape.out_features, "output");
    validate_explicit_vector(
        workspace, input, ScalarType::Byte, shape.workspace_bytes, "workspace");
    torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
    hipStream_t stream = current_stream(input);
    bundle::launch_quantize(
        shape.record->producer,
        input.const_data_ptr(),
        workspace.mutable_data_ptr(),
        shape.total_rows,
        shape.total_rows,
        shape.in_features,
        stream);
    bundle::launch_batched_forward(
        *shape.record,
        static_cast<const char *>(packed_weight.const_data_ptr()),
        static_cast<const int *>(workspace.const_data_ptr()),
        output.mutable_data_ptr(),
        shape.tokens,
        shape.out_features,
        shape.bytes_per_group,
        stream);
}

inline void batched_mmq_grad_input_launch(
        const Tensor & grad_output,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t in_features,
        Tensor grad_input) {
    const BatchedMmqShape shape = validate_batched_mmq(
        grad_output, packed_weight, quant_type, in_features, true);
    validate_explicit_buffer(
        grad_input,
        grad_output,
        ScalarType::BFloat16,
        static_cast<std::int64_t>(shape.total_rows) * shape.in_features,
        "grad_input");
    validate_replaced_final_dimension(
        grad_input, grad_output, shape.in_features, "grad_input");
    torch::stable::accelerator::DeviceGuard guard(grad_output.get_device_index());
    bundle::launch_batched_backward(
        *shape.record,
        grad_output.const_data_ptr(),
        static_cast<const char *>(packed_weight.const_data_ptr()),
        grad_input.mutable_data_ptr(),
        shape.tokens,
        shape.out_features,
        shape.bytes_per_group,
        current_stream(grad_output));
}

} // namespace torch_ggml_ops::ops
