#pragma once

#include "bundle.h"

#include <hip/hip_runtime.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>

#include <cstdint>
#include <limits>

namespace torch_ggml_ops::ops {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr std::int64_t kQuantWorkspaceBlockValues = 128;
constexpr std::int64_t kQuantWorkspaceBlockBytes = 144;
constexpr std::int64_t kQuantWorkspaceFragmentTailBytes =
    128 * kQuantWorkspaceBlockBytes;
constexpr std::int64_t kMaxGroupedExperts = 4096;
constexpr std::int64_t kMaxGroupedRoutes = 65535;
constexpr std::uintptr_t kVectorAlignment = 16;

inline hipStream_t current_stream(const Tensor & tensor) {
    void * stream_pointer = nullptr;
    TORCH_ERROR_CODE_CHECK(
        aoti_torch_get_current_cuda_stream(tensor.get_device_index(), &stream_pointer));
    return static_cast<hipStream_t>(stream_pointer);
}

inline const bundle::QuantLayout & require_quant_layout(std::int64_t quant_type) {
    STD_TORCH_CHECK(
        quant_type >= std::numeric_limits<std::int32_t>::min() &&
            quant_type <= std::numeric_limits<std::int32_t>::max(),
        "quant_type is out of range");
    const bundle::QuantLayout * layout =
        bundle::find_quant_layout(static_cast<std::int32_t>(quant_type));
    STD_TORCH_CHECK(layout != nullptr, "unsupported quant_type=", quant_type);
    return *layout;
}

inline std::int64_t packed_row_bytes(
        const bundle::QuantLayout & layout,
        std::int64_t in_features) {
    STD_TORCH_CHECK(
        in_features > 0 && in_features % layout.block_values == 0,
        "in_features=",
        in_features,
        " must be a positive multiple of block_values=",
        layout.block_values,
        " for quant_type=",
        layout.quant_type);
    return (in_features / layout.block_values) * layout.block_bytes;
}

inline void validate_alignment(
        const Tensor & tensor,
        std::uintptr_t alignment,
        const char * name) {
    STD_TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % alignment == 0,
        name,
        " data pointer must be ",
        alignment,
        "-byte aligned");
}

inline void validate_cuda_tensor(
        const Tensor & tensor,
        const Tensor & reference,
        ScalarType dtype,
        std::uintptr_t alignment,
        const char * name) {
    STD_TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(
        tensor.get_device_index() == reference.get_device_index(),
        name,
        " must be on the same device as the reference tensor");
    STD_TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
    STD_TORCH_CHECK(
        tensor.is_contiguous(),
        name,
        " must be contiguous. torch_ggml_ops will not insert a hidden copy");
    validate_alignment(tensor, alignment, name);
}

inline void validate_explicit_buffer(
        const Tensor & buffer,
        const Tensor & reference,
        ScalarType dtype,
        std::int64_t elements,
        const char * name) {
    validate_cuda_tensor(buffer, reference, dtype, kVectorAlignment, name);
    STD_TORCH_CHECK(buffer.numel() == elements, name, " has an invalid element count");
}

inline void validate_explicit_vector(
        const Tensor & buffer,
        const Tensor & reference,
        ScalarType dtype,
        std::int64_t elements,
        const char * name) {
    validate_explicit_buffer(buffer, reference, dtype, elements, name);
    STD_TORCH_CHECK(
        buffer.dim() == 1 && buffer.size(0) == elements,
        name,
        " must be a 1-D tensor with exact element count");
}

inline void validate_replaced_final_dimension(
        const Tensor & output,
        const Tensor & reference,
        std::int64_t final_dimension,
        const char * name) {
    STD_TORCH_CHECK(output.dim() == reference.dim(), name, " has an invalid rank");
    for (std::int64_t dimension = 0; dimension + 1 < reference.dim(); ++dimension) {
        STD_TORCH_CHECK(
            output.size(dimension) == reference.size(dimension),
            name,
            " has an invalid shape");
    }
    STD_TORCH_CHECK(
        output.size(output.dim() - 1) == final_dimension,
        name,
        " has an invalid final dimension");
}

inline void validate_task_bank(
        const Tensor & task_count,
        const Tensor & task_experts,
        const Tensor & task_row_starts,
        const Tensor & task_row_ends,
        const Tensor & reference,
        std::int64_t expected_capacity) {
    const std::int64_t expected_count = expected_capacity == 0 ? 0 : 1;
    validate_explicit_vector(
        task_count, reference, ScalarType::Int, expected_count, "task_count");
    validate_explicit_vector(
        task_experts, reference, ScalarType::Int, expected_capacity, "task_experts");
    validate_explicit_vector(
        task_row_starts,
        reference,
        ScalarType::Int,
        expected_capacity,
        "task_row_starts");
    validate_explicit_vector(
        task_row_ends, reference, ScalarType::Int, expected_capacity, "task_row_ends");
}

inline int row_task_capacity_for(int rows, int num_groups, int row_task_rows) {
    const int active_upper = rows < num_groups ? rows : num_groups;
    return (rows - active_upper) / row_task_rows + active_upper;
}

struct DenseMmqShape {
    int rows;
    int out_features;
    int in_features;
    std::int64_t workspace_bytes;
    int weight_block_values;
    const bundle::MmqDeploymentRecord * record;
};

inline DenseMmqShape validate_dense_mmq(
        const Tensor & input,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t out_features) {
    const bundle::QuantLayout & layout = require_quant_layout(quant_type);
    validate_cuda_tensor(input, input, ScalarType::BFloat16, kVectorAlignment, "input");
    validate_cuda_tensor(
        packed_weight, input, ScalarType::Byte, kVectorAlignment, "packed_weight");
    STD_TORCH_CHECK(input.dim() >= 1, "input must have at least one dimension");
    STD_TORCH_CHECK(
        packed_weight.dim() == 2,
        "packed_weight must have shape [out_features, row_bytes]");
    const std::int64_t in_features = input.size(input.dim() - 1);
    STD_TORCH_CHECK(
        in_features > 0 && in_features % kQuantWorkspaceBlockValues == 0,
        "in_features must be a positive multiple of 128");
    STD_TORCH_CHECK(out_features > 0, "out_features must be positive");
    const std::int64_t rows = input.numel() / in_features;
    STD_TORCH_CHECK(rows > 0, "zero-row inputs are not supported");
    STD_TORCH_CHECK(
        rows <= std::numeric_limits<int>::max() &&
            in_features <= std::numeric_limits<int>::max() &&
            out_features <= std::numeric_limits<int>::max(),
        "dense MMQ dimensions exceed kernel limits");
    const std::int64_t row_bytes = packed_row_bytes(layout, in_features);
    STD_TORCH_CHECK(
        packed_weight.size(0) == out_features &&
            packed_weight.size(1) == row_bytes,
        "packed_weight shape does not match [out_features, row_bytes]");
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kDenseFwd,
        layout.quant_type,
        1,
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features));
    return {
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features),
        rows * (in_features / kQuantWorkspaceBlockValues) * kQuantWorkspaceBlockBytes,
        layout.block_values,
        &record,
    };
}

inline DenseMmqShape validate_dense_mmq_backward(
        const Tensor & grad_output,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t in_features) {
    const bundle::QuantLayout & layout = require_quant_layout(quant_type);
    validate_cuda_tensor(
        grad_output, grad_output, ScalarType::BFloat16, kVectorAlignment, "grad_output");
    validate_cuda_tensor(
        packed_weight, grad_output, ScalarType::Byte, kVectorAlignment, "packed_weight");
    STD_TORCH_CHECK(
        grad_output.dim() >= 1, "grad_output must have at least one dimension");
    STD_TORCH_CHECK(
        packed_weight.dim() == 2,
        "packed_weight must have shape [out_features, row_bytes]");
    STD_TORCH_CHECK(
        in_features > 0 && in_features % kQuantWorkspaceBlockValues == 0,
        "in_features must be a positive multiple of 128");
    const std::int64_t out_features = grad_output.size(grad_output.dim() - 1);
    STD_TORCH_CHECK(out_features > 0, "out_features must be positive");
    const std::int64_t rows = grad_output.numel() / out_features;
    STD_TORCH_CHECK(rows > 0, "zero-row grad_output tensors are not supported");
    STD_TORCH_CHECK(
        rows <= std::numeric_limits<int>::max() &&
            in_features <= std::numeric_limits<int>::max() &&
            out_features <= std::numeric_limits<int>::max(),
        "dense MMQ backward dimensions exceed kernel limits");
    const std::int64_t row_bytes = packed_row_bytes(layout, in_features);
    STD_TORCH_CHECK(
        packed_weight.size(0) == out_features &&
            packed_weight.size(1) == row_bytes,
        "packed_weight shape does not match [out_features, row_bytes]");
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        bundle::kDenseBwd,
        layout.quant_type,
        1,
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features));
    return {
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features),
        0,
        layout.block_values,
        &record,
    };
}

struct BatchedMmqShape {
    int tokens;
    int groups;
    int total_rows;
    int out_features;
    int in_features;
    std::int64_t bytes_per_group;
    std::int64_t workspace_bytes;
    const bundle::MmqDeploymentRecord * record;
};

inline BatchedMmqShape validate_batched_mmq(
        const Tensor & tensor,
        const Tensor & packed_weight,
        std::int64_t quant_type,
        std::int64_t feature_extent,
        bool backward) {
    const bundle::QuantLayout & layout = require_quant_layout(quant_type);
    const char * tensor_name = backward ? "grad_output" : "input";
    validate_cuda_tensor(
        tensor, tensor, ScalarType::BFloat16, kVectorAlignment, tensor_name);
    validate_cuda_tensor(
        packed_weight, tensor, ScalarType::Byte, kVectorAlignment, "packed_weight");
    STD_TORCH_CHECK(
        tensor.dim() >= 2, tensor_name, " must have at least two dimensions [..., groups, features]");
    STD_TORCH_CHECK(
        packed_weight.dim() == 3,
        "batched packed_weight must have shape [groups, out_features, row_bytes]");
    const std::int64_t groups = packed_weight.size(0);
    STD_TORCH_CHECK(groups > 0, "groups must be positive");
    STD_TORCH_CHECK(
        tensor.size(tensor.dim() - 2) == groups,
        tensor_name,
        " group dimension does not match packed_weight.size(0)");
    const std::int64_t out_features =
        backward ? tensor.size(tensor.dim() - 1) : feature_extent;
    const std::int64_t in_features =
        backward ? feature_extent : tensor.size(tensor.dim() - 1);
    STD_TORCH_CHECK(out_features > 0, "out_features must be positive");
    STD_TORCH_CHECK(
        in_features > 0 && in_features % kQuantWorkspaceBlockValues == 0,
        "in_features must be a positive multiple of 128");
    const std::int64_t width = backward ? out_features : in_features;
    const std::int64_t total_rows = tensor.numel() / width;
    const std::int64_t tokens = total_rows / groups;
    STD_TORCH_CHECK(tokens > 0, "batched token count must be positive");
    STD_TORCH_CHECK(
        tokens <= std::numeric_limits<int>::max() &&
            groups <= std::numeric_limits<int>::max() &&
            total_rows <= std::numeric_limits<int>::max() &&
            out_features <= std::numeric_limits<int>::max() &&
            in_features <= std::numeric_limits<int>::max(),
        "batched MMQ dimensions exceed kernel limits");
    const std::int64_t row_bytes = packed_row_bytes(layout, in_features);
    STD_TORCH_CHECK(
        packed_weight.size(1) == out_features &&
            packed_weight.size(2) == row_bytes,
        "batched packed_weight shape does not match [groups, out_features, row_bytes]");
    const std::int64_t bytes_per_group = out_features * row_bytes;
    const bundle::MmqDeploymentRecord & record = bundle::require_mmq_deployment(
        backward ? bundle::kBatchedBwd : bundle::kBatchedFwd,
        layout.quant_type,
        static_cast<int>(groups),
        static_cast<int>(tokens),
        static_cast<int>(out_features),
        static_cast<int>(in_features));
    const std::int64_t workspace_bytes = backward
        ? 0
        : total_rows * (in_features / kQuantWorkspaceBlockValues) *
              kQuantWorkspaceBlockBytes;
    return {
        static_cast<int>(tokens),
        static_cast<int>(groups),
        static_cast<int>(total_rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features),
        bytes_per_group,
        workspace_bytes,
        &record,
    };
}

struct GroupedMmqShape {
    int rows;
    int out_features;
    int in_features;
    int num_experts;
    int num_groups;
    std::int64_t bytes_per_expert;
    std::int64_t workspace_bytes;
};

inline void validate_route_tensors(
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        const Tensor & reference,
        std::int64_t num_experts) {
    validate_cuda_tensor(
        expert_indices, reference, ScalarType::Long, alignof(std::int64_t), "expert_indices");
    validate_cuda_tensor(
        expert_offsets, reference, ScalarType::Int, alignof(std::int32_t), "expert_offsets");
    STD_TORCH_CHECK(expert_indices.dim() == 1, "expert_indices must be 1-D");
    STD_TORCH_CHECK(expert_offsets.dim() == 1, "expert_offsets must be 1-D");
    STD_TORCH_CHECK(
        expert_indices.numel() == expert_offsets.numel(),
        "expert_indices and expert_offsets must have equal lengths");
    const std::int64_t num_groups = expert_indices.numel();
    STD_TORCH_CHECK(num_groups > 0, "grouped ops require at least one route entry");
    STD_TORCH_CHECK(
        num_groups <= num_experts,
        "route entry count cannot exceed the bank's expert count");
    STD_TORCH_CHECK(
        num_groups <= kMaxGroupedRoutes,
        "route entry count exceeds launch limit");
}

inline GroupedMmqShape validate_grouped_mmq(
        const Tensor & tensor,
        const Tensor & packed_weight,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t feature_extent,
        bool backward) {
    const bundle::QuantLayout & layout = require_quant_layout(quant_type);
    const char * tensor_name = backward ? "grad_output" : "input";
    validate_cuda_tensor(
        tensor, tensor, ScalarType::BFloat16, kVectorAlignment, tensor_name);
    validate_cuda_tensor(
        packed_weight, tensor, ScalarType::Byte, kVectorAlignment, "packed_weight");
    STD_TORCH_CHECK(
        tensor.dim() == 2,
        tensor_name,
        backward ? " must have shape [rows, out_features]"
                 : " must have shape [rows, in_features]");
    STD_TORCH_CHECK(
        packed_weight.dim() == 3,
        "grouped packed_weight must have shape [experts, out_features, row_bytes]");
    const std::int64_t num_experts = packed_weight.size(0);
    STD_TORCH_CHECK(
        num_experts > 0 && num_experts <= kMaxGroupedExperts,
        "expert count must be in 1..",
        kMaxGroupedExperts);
    validate_route_tensors(expert_indices, expert_offsets, tensor, num_experts);

    const std::int64_t rows = tensor.size(0);
    const std::int64_t out_features = backward ? tensor.size(1) : feature_extent;
    const std::int64_t in_features = backward ? feature_extent : tensor.size(1);
    const std::int64_t num_groups = expert_indices.numel();
    STD_TORCH_CHECK(rows > 0, "zero-row tensors are not supported");
    STD_TORCH_CHECK(out_features > 0, "out_features must be positive");
    STD_TORCH_CHECK(
        in_features > 0 && in_features % kQuantWorkspaceBlockValues == 0,
        "in_features must be a positive multiple of 128");
    STD_TORCH_CHECK(
        rows <= std::numeric_limits<int>::max() &&
            out_features <= std::numeric_limits<int>::max() &&
            in_features <= std::numeric_limits<int>::max(),
        "grouped MMQ dimensions exceed kernel limits");
    const std::int64_t row_bytes = packed_row_bytes(layout, in_features);
    STD_TORCH_CHECK(
        packed_weight.size(1) == out_features &&
            packed_weight.size(2) == row_bytes,
        "grouped packed_weight shape does not match [experts, out_features, row_bytes]");
    const std::int64_t bytes_per_expert = out_features * row_bytes;
    const std::int64_t workspace_bytes = backward
        ? 0
        : rows * (in_features / kQuantWorkspaceBlockValues) *
              kQuantWorkspaceBlockBytes +
              kQuantWorkspaceFragmentTailBytes;
    return {
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features),
        static_cast<int>(num_experts),
        static_cast<int>(num_groups),
        bytes_per_expert,
        workspace_bytes,
    };
}

struct GroupedMmbShape {
    int rows;
    int out_features;
    int in_features;
    int num_experts;
    int num_groups;
    std::int64_t bytes_per_expert;
    int task_capacity;
    const bundle::MmbDeploymentRecord * record;
};

inline void validate_mmb_bank(
        const Tensor & bank,
        const Tensor & reference,
        const char * name) {
    validate_cuda_tensor(bank, reference, ScalarType::Byte, kVectorAlignment, name);
    STD_TORCH_CHECK(
        bank.dim() == 2,
        name,
        " must have shape [experts, bytes_per_expert], as returned by prepack_mmb_weight");
}

inline GroupedMmbShape validate_grouped_mmb(
        int operation,
        const Tensor & activation,
        const Tensor & bank,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        std::int64_t quant_type,
        std::int64_t feature_extent,
        const Tensor & task_count,
        const Tensor & task_experts,
        const Tensor & task_row_starts,
        const Tensor & task_row_ends) {
    const bundle::QuantLayout & layout = require_quant_layout(quant_type);
    const bool forward =
        operation == bundle::kGroupedFwd || operation == bundle::kGroupedPairFwd;
    validate_cuda_tensor(
        activation,
        activation,
        ScalarType::BFloat16,
        kVectorAlignment,
        forward ? "input" : "grad_output");
    STD_TORCH_CHECK(
        activation.dim() == 2,
        forward ? "input must have shape [rows, in_features]"
                : "grad_output must have shape [rows, out_features]");
    validate_mmb_bank(bank, activation, "prepacked_weight");

    const std::int64_t num_experts = bank.size(0);
    STD_TORCH_CHECK(
        num_experts > 0 && num_experts <= kMaxGroupedExperts,
        "prepacked_weight expert count must be in 1..",
        kMaxGroupedExperts);
    validate_route_tensors(expert_indices, expert_offsets, activation, num_experts);

    const std::int64_t rows = activation.size(0);
    const std::int64_t resolved_in = forward ? activation.size(1) : feature_extent;
    const std::int64_t resolved_out = forward ? feature_extent : activation.size(1);
    STD_TORCH_CHECK(
        rows > 0 && rows <= std::numeric_limits<int>::max() &&
            resolved_out > 0 && resolved_out <= std::numeric_limits<int>::max() &&
            resolved_in > 0 && resolved_in <= std::numeric_limits<int>::max(),
        "grouped MMB dimensions must be positive and fit kernel limits");

    const bundle::MmbDeploymentRecord & record = bundle::require_mmb_deployment(
        operation,
        layout.quant_type,
        static_cast<int>(rows),
        static_cast<int>(resolved_out),
        static_cast<int>(resolved_in));
    const std::int64_t bytes_per_expert = bank.size(1);
    STD_TORCH_CHECK(
        bytes_per_expert == record.bytes_per_expert,
        "prepacked_weight has ",
        bytes_per_expert,
        " bytes per expert, expected ",
        record.bytes_per_expert);

    const int num_groups = static_cast<int>(expert_indices.numel());
    const int expected_capacity =
        row_task_capacity_for(static_cast<int>(rows), num_groups, record.row_task_rows);
    STD_TORCH_CHECK(
        expected_capacity <= kMaxGroupedRoutes,
        "grouped row-task capacity exceeds launch limit");
    validate_task_bank(
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        activation,
        expected_capacity);

    return {
        static_cast<int>(rows),
        static_cast<int>(resolved_out),
        static_cast<int>(resolved_in),
        static_cast<int>(num_experts),
        num_groups,
        bytes_per_expert,
        expected_capacity,
        &record,
    };
}

} // namespace torch_ggml_ops::ops
