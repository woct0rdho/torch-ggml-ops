#pragma once

#include "mmq_bundle.h"
#include "mmq_tensor_validation.cuh"

#include <initializer_list>
#include <limits>

namespace {

namespace bundle = torch_ggml_ops::mmq_bundle;

// Runtime bounds of a prepacked launch. The route count is the grid's Y
// dimension and the expert count strides the prepacked banks, so both are
// validated against the same limits the MMQ bodies use, rather than the looser
// bounds a prepacked body happens to tolerate.
constexpr int64_t kMaxGroupedMMBExperts = 4096;
constexpr int64_t kMaxGroupedMMBRoutes = 65535;

// A prepacked body loads whole 16-byte rows from its bank and stores 16-byte
// tiles, so every buffer it reads or writes has to be vector aligned. A
// contiguous tensor is aligned. A contiguous view with a nonzero storage
// offset is not, which is why the check is on the effective pointer.
constexpr int64_t kGroupedMMBAlignment = 16;

void validate_grouped_mmb_alignment(const Tensor & tensor, const char * name) {
    STD_TORCH_CHECK(
        reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % kGroupedMMBAlignment == 0,
        name,
        " must be ",
        kGroupedMMBAlignment,
        "-byte aligned");
}

void validate_grouped_mmb_activation(const Tensor & activation, const char * name) {
    STD_TORCH_CHECK(activation.is_cuda(), name, " must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(
        activation.scalar_type() == ScalarType::BFloat16,
        name,
        " must have dtype torch.bfloat16");
    STD_TORCH_CHECK(
        activation.is_contiguous(),
        name,
        " must be contiguous. torch_ggml_ops will not insert a hidden copy");
    STD_TORCH_CHECK(activation.dim() == 2, name, " must have shape [rows, in_features]");
    validate_grouped_mmb_alignment(activation, name);
}

void validate_grouped_mmb_bank(
        const Tensor & bank, const Tensor & activation, const char * name) {
    STD_TORCH_CHECK(bank.is_cuda(), name, " must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(
        bank.scalar_type() == ScalarType::Byte, name, " must have dtype torch.uint8");
    STD_TORCH_CHECK(
        bank.is_contiguous(),
        name,
        " must be contiguous. torch_ggml_ops will not insert a hidden copy");
    // A prepacked bank is `[experts, bytes_per_expert]`. The canonical blocks it
    // permutes have the same byte count, so the rank is what tells the two
    // apart: a canonical bank would launch and decode a layout nothing wrote.
    STD_TORCH_CHECK(
        bank.dim() == 2,
        name,
        " must have shape [experts, bytes_per_expert], which is what "
        "torch_ggml_ops.prepack_mmb_weight returns");
    STD_TORCH_CHECK(
        bank.get_device_index() == activation.get_device_index(),
        name,
        " must be on the same device as the activations");
    validate_grouped_mmb_alignment(bank, name);
}

void validate_grouped_mmb_output(
        const Tensor & output,
        const Tensor & activation,
        int64_t rows,
        int64_t columns,
        const char * name) {
    STD_TORCH_CHECK(output.is_cuda(), name, " must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(
        output.scalar_type() == ScalarType::BFloat16,
        name,
        " must have dtype torch.bfloat16");
    STD_TORCH_CHECK(
        output.is_contiguous(),
        name,
        " must be contiguous. torch_ggml_ops will not insert a hidden copy");
    STD_TORCH_CHECK(
        output.dim() == 2 && output.size(0) == rows && output.size(1) == columns,
        name,
        " must have shape [rows, ",
        columns,
        "]");
    STD_TORCH_CHECK(
        output.get_device_index() == activation.get_device_index(),
        name,
        " must be on the same device as the activations");
    validate_grouped_mmb_alignment(output, name);
}

void validate_grouped_mmb_route(
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        const Tensor & activation) {
    STD_TORCH_CHECK(
        expert_indices.is_cuda(), "expert_indices must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(expert_offsets.is_cuda(), "expert_offsets must be a CUDA/HIP tensor");
    STD_TORCH_CHECK(
        expert_indices.scalar_type() == ScalarType::Long,
        "expert_indices must have dtype torch.int64");
    STD_TORCH_CHECK(
        expert_offsets.scalar_type() == ScalarType::Int,
        "expert_offsets must have dtype torch.int32");
    STD_TORCH_CHECK(
        expert_indices.is_contiguous(),
        "expert_indices must be contiguous. torch_ggml_ops will not insert a hidden copy");
    STD_TORCH_CHECK(
        expert_offsets.is_contiguous(),
        "expert_offsets must be contiguous. torch_ggml_ops will not insert a hidden copy");
    STD_TORCH_CHECK(expert_indices.dim() == 1, "expert_indices must be one-dimensional");
    STD_TORCH_CHECK(expert_offsets.dim() == 1, "expert_offsets must be one-dimensional");
    STD_TORCH_CHECK(
        expert_indices.numel() == expert_offsets.numel(),
        "expert_indices and expert_offsets must have equal lengths");
    STD_TORCH_CHECK(
        expert_indices.numel() > 0,
        "a prepacked launch requires at least one route entry");
    STD_TORCH_CHECK(
        expert_indices.get_device_index() == activation.get_device_index() &&
        expert_offsets.get_device_index() == activation.get_device_index(),
        "the route metadata must be on the same device as the activations");
}

void validate_grouped_mmb_tasks(
        const Tensor & task_count,
        const Tensor & task_experts,
        const Tensor & task_row_starts,
        const Tensor & task_row_ends,
        const Tensor & activation) {
    for (const Tensor * tensor :
         {&task_count, &task_experts, &task_row_starts, &task_row_ends}) {
        STD_TORCH_CHECK(tensor->is_cuda(), "the task bank must be a CUDA/HIP tensor");
        STD_TORCH_CHECK(
            tensor->scalar_type() == ScalarType::Int,
            "the task bank must have dtype torch.int32");
        STD_TORCH_CHECK(tensor->is_contiguous(), "the task bank must be contiguous");
        STD_TORCH_CHECK(
            tensor->get_device_index() == activation.get_device_index(),
            "the task bank must be on the same device as the activations");
    }
    STD_TORCH_CHECK(
        task_count.dim() == 1 && task_count.numel() == 1,
        "task_count must hold one descriptor");
    STD_TORCH_CHECK(task_experts.dim() == 1, "task_experts must be one-dimensional");
    STD_TORCH_CHECK(
        task_row_starts.dim() == 1, "task_row_starts must be one-dimensional");
    STD_TORCH_CHECK(task_row_ends.dim() == 1, "task_row_ends must be one-dimensional");
    // The bundle compares the bank's length against the row tile of the record it
    // resolves, which is where the capacity is known.
    STD_TORCH_CHECK(
        task_experts.numel() == task_row_starts.numel() &&
        task_experts.numel() == task_row_ends.numel(),
        "the task bank planes must have equal lengths");
}

// The numbers one prepacked launch is resolved and launched with. The two
// feature extents are the weight's, which is what the record is keyed by: the
// forward reads `in_features` off the activation and takes `out_features` from
// the call, the backward reads `out_features` off the gradient and takes
// `in_features` from the call, exactly as the MMQ signatures do.
struct GroupedMMBShape {
    int operation;
    int rows;
    int out_features;
    int in_features;
    int num_experts;
    int num_groups;
};

GroupedMMBShape validate_grouped_mmb(
        int operation,
        const Tensor & activation,
        const Tensor & bank,
        const Tensor & expert_indices,
        const Tensor & expert_offsets,
        int64_t out_features,
        int64_t in_features) {
    validate_grouped_mmb_activation(activation, "activations");
    validate_grouped_mmb_bank(bank, activation, "prepacked_weight");
    validate_grouped_mmb_route(expert_indices, expert_offsets, activation);

    const int64_t rows = activation.size(0);
    const int64_t num_experts = bank.size(0);
    const int64_t num_groups = expert_indices.numel();
    STD_TORCH_CHECK(
        rows > 0 && rows <= std::numeric_limits<int>::max(),
        "rows must be positive and fit the launch grid");
    STD_TORCH_CHECK(
        out_features > 0 && out_features <= std::numeric_limits<int>::max(),
        "out_features must be positive and fit the launch grid");
    STD_TORCH_CHECK(
        in_features > 0 && in_features <= std::numeric_limits<int>::max(),
        "in_features must be positive and fit the launch grid");
    const bool forward =
        operation == bundle::kGroupedForward ||
        operation == bundle::kGroupedForwardPair;
    STD_TORCH_CHECK(
        activation.size(1) == (forward ? in_features : out_features),
        forward ? "the forward activation must have in_features columns"
                : "the input gradient must have out_features columns");
    STD_TORCH_CHECK(
        num_experts > 0 && num_experts <= kMaxGroupedMMBExperts,
        "the prepacked bank holds ",
        num_experts,
        " experts, which is outside 1..",
        kMaxGroupedMMBExperts);
    STD_TORCH_CHECK(
        num_groups <= num_experts,
        "a prepacked route names each expert once, so ",
        num_groups,
        " entries cannot exceed the bank's ",
        num_experts,
        " experts");
    STD_TORCH_CHECK(
        num_groups <= kMaxGroupedMMBRoutes,
        "prepacked route entries exceed the launch limit");
    STD_TORCH_CHECK(
        bank.numel() % num_experts == 0,
        "the prepacked bank does not divide into whole experts");
    return GroupedMMBShape{
        operation,
        static_cast<int>(rows),
        static_cast<int>(out_features),
        static_cast<int>(in_features),
        static_cast<int>(num_experts),
        static_cast<int>(num_groups),
    };
}

} // namespace
