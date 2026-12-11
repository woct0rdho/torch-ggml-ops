#include "bundle.h"
#include "bundle_loader.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

namespace torch_ggml_ops::bundle {
namespace {

static_assert(kKernelSymbols.size() < kInvalidKernelIndex);

using MmqKey = std::tuple<int, int, int, int, int, int>;

constexpr MmqKey mmq_record_key(const MmqDeploymentRecord & record) {
    return MmqKey{
        record.operation,
        record.quant_type,
        record.groups,
        record.m,
        record.n,
        record.k,
    };
}

constexpr bool mmq_deployments_strictly_sorted() {
    for (std::size_t index = 1; index < kMmqDeployments.size(); ++index) {
        if (!(mmq_record_key(kMmqDeployments[index - 1]) <
              mmq_record_key(kMmqDeployments[index]))) {
            return false;
        }
    }
    return true;
}

static_assert(
    mmq_deployments_strictly_sorted(),
    "kMmqDeployments must be strictly sorted by (operation, quant_type, groups, m, n, k)");

using detail::fail;

void launch_mmq_record(
        const MmqDeploymentRecord & record,
        unsigned int grid_y,
        hipStream_t stream,
        void ** arguments) {
    detail::launch_kernel(
        record.kernel,
        record.grid_x,
        grid_y,
        record.grid_z,
        record.block_x,
        record.block_y,
        record.block_z,
        record.dynamic_shared_bytes,
        stream,
        arguments);
}

void launch_mmb_record(
        const MmbDeploymentRecord & record,
        int task_capacity,
        hipStream_t stream,
        void ** arguments) {
    detail::launch_kernel(
        record.kernel,
        record.grid_x,
        static_cast<unsigned int>(task_capacity),
        1,
        record.block_x,
        1,
        1,
        0,
        stream,
        arguments);
}

} // namespace

const QuantLayout * find_quant_layout(std::int32_t quant_type) {
    for (const QuantLayout & layout : kQuantLayouts) {
        if (layout.quant_type == quant_type) {
            return &layout;
        }
    }
    return nullptr;
}

const MmqDeploymentRecord & require_mmq_deployment(
        int operation,
        std::int32_t quant_type,
        int groups,
        int rows,
        int out_features,
        int in_features) {
    const MmqKey target{
        operation,
        static_cast<int>(quant_type),
        groups,
        rows,
        out_features,
        in_features,
    };
    const auto it = std::lower_bound(
        kMmqDeployments.begin(),
        kMmqDeployments.end(),
        target,
        [](const MmqDeploymentRecord & record, const MmqKey & key) {
            return mmq_record_key(record) < key;
        });
    if (it != kMmqDeployments.end() && mmq_record_key(*it) == target) {
        return *it;
    }
    fail(
        "unsupported exact MMQ deployment key operation=" +
        std::to_string(operation) + " quant_type=" +
        std::to_string(quant_type) + " groups=" + std::to_string(groups) +
        " M=" + std::to_string(rows) + " N=" + std::to_string(out_features) +
        " K=" + std::to_string(in_features));
}

const MmbDeploymentRecord & require_mmb_deployment(
        int operation,
        std::int32_t quant_type,
        int rows,
        int out_features,
        int in_features) {
    const MmbDeploymentRecord * best = nullptr;
    for (const MmbDeploymentRecord & record : kMmbDeployments) {
        if (record.operation != operation ||
            record.quant_type != quant_type ||
            record.n != out_features ||
            record.k != in_features) {
            continue;
        }
        if (rows < record.m_min) {
            continue;
        }
        if (record.m_max != 0 && rows > record.m_max) {
            continue;
        }
        const bool narrower =
            best == nullptr || record.m_min > best->m_min ||
            (record.m_min == best->m_min && record.m_max != 0 &&
             (best->m_max == 0 || record.m_max < best->m_max));
        if (narrower) {
            best = &record;
        }
    }
    if (best == nullptr) {
        fail(
            "unsupported prepacked MMB deployment key operation=" +
            std::to_string(operation) + " quant_type=" +
            std::to_string(quant_type) + " M=" + std::to_string(rows) +
            " N=" + std::to_string(out_features) + " K=" +
            std::to_string(in_features));
    }
    return *best;
}

void launch_quantize(
        KernelIndex producer,
        const void * input,
        void * output,
        std::int64_t rows,
        std::int64_t rows_padded,
        std::int64_t in_features,
        hipStream_t stream) {
    const std::int64_t threads_needed = ((in_features / 4) + 31) / 32 * 32;
    const unsigned int block_x = static_cast<unsigned int>(
        std::clamp<std::int64_t>(threads_needed, 32, 512));
    void * arguments[]{&input, &output, &rows, &rows_padded, &in_features};
    detail::launch_kernel(
        producer,
        static_cast<unsigned int>(rows),
        1,
        1,
        block_x,
        1,
        1,
        0,
        stream,
        arguments);
}

void launch_grouped_row_task_setup(
        const std::int64_t * expert_indices,
        const std::int32_t * expert_offsets,
        std::int32_t * task_count,
        std::int32_t * task_experts,
        std::int32_t * task_row_starts,
        std::int32_t * task_row_ends,
        int num_experts,
        int num_groups,
        int rows,
        int row_tile,
        int task_capacity,
        hipStream_t stream) {
    void * arguments[]{
        &expert_indices, &expert_offsets, &task_count, &task_experts,
        &task_row_starts, &task_row_ends, &num_experts, &num_groups,
        &rows, &row_tile, &task_capacity,
    };
    detail::launch_kernel(
        kGroupedRowTaskSetup,
        1,
        1,
        1,
        256,
        1,
        1,
        0,
        stream,
        arguments);
}

void launch_dense_forward(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        int rows,
        int rows_padded,
        int out_features,
        int in_features,
        hipStream_t stream) {
    unsigned int nrows_weight = static_cast<unsigned int>(out_features);
    unsigned int nrows_activation = static_cast<unsigned int>(rows);
    unsigned int nrows_activation_padded = static_cast<unsigned int>(rows_padded);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / 256);
    void * arguments[]{
        &packed_weight, &activations, &output, &nrows_weight,
        &nrows_activation, &nrows_activation_padded, &blocks_per_weight_row,
    };
    launch_mmq_record(record, record.grid_y, stream, arguments);
}

void launch_dense_backward(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        int rows,
        int out_features,
        int in_features,
        int weight_block_values,
        hipStream_t stream) {
    unsigned int rows_value = static_cast<unsigned int>(rows);
    unsigned int out_features_value = static_cast<unsigned int>(out_features);
    unsigned int in_features_value = static_cast<unsigned int>(in_features);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / weight_block_values);
    void * arguments[]{
        &grad_output, &packed_weight, &grad_input, &rows_value,
        &out_features_value, &in_features_value, &blocks_per_weight_row,
    };
    launch_mmq_record(record, record.grid_y, stream, arguments);
}

void launch_dense_backward_split(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * partials,
        int rows,
        int out_features,
        int in_features,
        int weight_block_values,
        hipStream_t stream) {
    if (record.split_slices <= 0) {
        fail("exact dense-backward deployment is not a split-K kernel");
    }
    unsigned int rows_value = static_cast<unsigned int>(rows);
    unsigned int out_features_value = static_cast<unsigned int>(out_features);
    unsigned int in_features_value = static_cast<unsigned int>(in_features);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / weight_block_values);
    unsigned int split_chunk = static_cast<unsigned int>(record.split_chunk);
    void * arguments[]{
        &grad_output, &packed_weight, &partials, &rows_value,
        &out_features_value, &in_features_value, &blocks_per_weight_row,
        &split_chunk,
    };
    launch_mmq_record(record, record.grid_y, stream, arguments);
}

void launch_dense_backward_split_reduce(
        const void * partials,
        void * grad_input,
        int rows,
        int in_features,
        int slices,
        hipStream_t stream) {
    const std::int64_t count = static_cast<std::int64_t>(rows) * in_features;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<std::int64_t>(1024, std::max<std::int64_t>(1, (count + 255) / 256)));
    void * arguments[]{
        &partials, &grad_input, &rows, &in_features, &slices,
    };
    detail::launch_kernel(
        kDenseBackwardSplitKReduce,
        blocks,
        1,
        1,
        256,
        1,
        1,
        0,
        stream,
        arguments);
}

void launch_batched_forward(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        int tokens,
        int out_features,
        std::int64_t bytes_per_group,
        hipStream_t stream) {
    unsigned int tokens_value = static_cast<unsigned int>(tokens);
    unsigned int out_features_value = static_cast<unsigned int>(out_features);
    std::uint64_t bytes_value = static_cast<std::uint64_t>(bytes_per_group);
    void * arguments[]{
        &packed_weight, &activations, &output, &tokens_value,
        &out_features_value, &bytes_value,
    };
    launch_mmq_record(record, record.grid_y, stream, arguments);
}

void launch_batched_backward(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        int tokens,
        int out_features,
        std::int64_t bytes_per_group,
        hipStream_t stream) {
    unsigned int tokens_value = static_cast<unsigned int>(tokens);
    unsigned int out_features_value = static_cast<unsigned int>(out_features);
    std::uint64_t bytes_value = static_cast<std::uint64_t>(bytes_per_group);
    void * arguments[]{
        &grad_output, &packed_weight, &grad_input, &tokens_value,
        &out_features_value, &bytes_value,
    };
    launch_mmq_record(record, record.grid_y, stream, arguments);
}

void launch_grouped_forward(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        const std::int64_t * expert_indices,
        const std::int32_t * expert_offsets,
        int num_experts,
        int num_groups,
        int rows,
        int out_features,
        int in_features,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    unsigned int num_experts_value = static_cast<unsigned int>(num_experts);
    unsigned int nrows_weight = static_cast<unsigned int>(out_features);
    unsigned int nrows_activation = static_cast<unsigned int>(rows);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / 256);
    std::uint64_t bytes_value = static_cast<std::uint64_t>(bytes_per_expert);
    void * arguments[]{
        &packed_weight, &activations, &output, &expert_indices,
        &expert_offsets, &num_experts_value, &nrows_weight,
        &nrows_activation, &blocks_per_weight_row, &bytes_value,
    };
    launch_mmq_record(
        record,
        static_cast<unsigned int>(num_groups * record.grid_y_scale),
        stream,
        arguments);
}

void launch_grouped_forward_row_tasks(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        int rows,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &packed_weight, &activations, &output, &task_count, &task_experts,
        &task_row_starts, &task_row_ends, &rows, &bytes_per_expert,
    };
    launch_mmq_record(
        record, static_cast<unsigned int>(task_capacity), stream, arguments);
}

void launch_grouped_backward(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        const std::int64_t * expert_indices,
        const std::int32_t * expert_offsets,
        int num_experts,
        int num_groups,
        int rows,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &grad_output, &packed_weight, &grad_input, &expert_indices,
        &expert_offsets, &num_experts, &rows, &bytes_per_expert,
    };
    launch_mmq_record(
        record,
        static_cast<unsigned int>(num_groups * record.grid_y_scale),
        stream,
        arguments);
}

void launch_grouped_backward_row_tasks(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &grad_output, &packed_weight, &grad_input, &task_count, &task_experts,
        &task_row_starts, &task_row_ends, &bytes_per_expert,
    };
    launch_mmq_record(
        record, static_cast<unsigned int>(task_capacity), stream, arguments);
}

void launch_grouped_pair_forward(
        const MmqDeploymentRecord & record,
        const char * first_packed_weight,
        const char * second_packed_weight,
        const int * activations,
        void * first_output,
        void * second_output,
        const std::int64_t * expert_indices,
        const std::int32_t * expert_offsets,
        int num_experts,
        int num_groups,
        int rows,
        int out_features,
        int in_features,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    unsigned int num_experts_value = static_cast<unsigned int>(num_experts);
    unsigned int nrows_weight = static_cast<unsigned int>(out_features);
    unsigned int nrows_activation = static_cast<unsigned int>(rows);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / 256);
    std::uint64_t bytes_value = static_cast<std::uint64_t>(bytes_per_expert);
    void * arguments[]{
        &first_packed_weight, &second_packed_weight, &activations,
        &first_output, &second_output, &expert_indices, &expert_offsets,
        &num_experts_value, &nrows_weight, &nrows_activation,
        &blocks_per_weight_row, &bytes_value,
    };
    launch_mmq_record(
        record,
        static_cast<unsigned int>(num_groups * record.grid_y_scale),
        stream,
        arguments);
}

void launch_grouped_pair_forward_row_tasks(
        const MmqDeploymentRecord & record,
        const char * first_packed_weight,
        const char * second_packed_weight,
        const int * activations,
        void * first_output,
        void * second_output,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        int num_experts,
        int rows,
        int out_features,
        int in_features,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    unsigned int num_experts_value = static_cast<unsigned int>(num_experts);
    unsigned int nrows_weight = static_cast<unsigned int>(out_features);
    unsigned int nrows_activation = static_cast<unsigned int>(rows);
    unsigned int blocks_per_weight_row =
        static_cast<unsigned int>(in_features / 256);
    std::uint64_t bytes_value = static_cast<std::uint64_t>(bytes_per_expert);
    void * arguments[]{
        &first_packed_weight, &second_packed_weight, &activations,
        &first_output, &second_output, &task_count, &task_experts,
        &task_row_starts, &task_row_ends, &num_experts_value,
        &nrows_weight, &nrows_activation, &blocks_per_weight_row,
        &bytes_value,
    };
    launch_mmq_record(
        record, static_cast<unsigned int>(task_capacity), stream, arguments);
}

void launch_grouped_pair_backward(
        const MmqDeploymentRecord & record,
        const void * first_grad_output,
        const void * second_grad_output,
        const char * first_packed_weight,
        const char * second_packed_weight,
        void * grad_input,
        const std::int64_t * expert_indices,
        const std::int32_t * expert_offsets,
        int num_experts,
        int num_groups,
        int rows,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &first_grad_output, &second_grad_output,
        &first_packed_weight, &second_packed_weight, &grad_input,
        &expert_indices, &expert_offsets, &num_experts, &rows,
        &bytes_per_expert,
    };
    launch_mmq_record(
        record,
        static_cast<unsigned int>(num_groups * record.grid_y_scale),
        stream,
        arguments);
}

void launch_grouped_pair_backward_row_tasks(
        const MmqDeploymentRecord & record,
        const void * first_grad_output,
        const void * second_grad_output,
        const char * first_packed_weight,
        const char * second_packed_weight,
        void * grad_input,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        int num_experts,
        int rows,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &first_grad_output, &second_grad_output,
        &first_packed_weight, &second_packed_weight, &grad_input,
        &task_count, &task_experts, &task_row_starts, &task_row_ends,
        &num_experts, &rows, &bytes_per_expert,
    };
    launch_mmq_record(
        record, static_cast<unsigned int>(task_capacity), stream, arguments);
}

void launch_grouped_mmb_single(
        const MmbDeploymentRecord & record,
        const void * activations,
        const char * prepacked_weight,
        void * output,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &activations, &prepacked_weight, &output,
        &task_count, &task_experts, &task_row_starts, &task_row_ends,
        &bytes_per_expert,
    };
    launch_mmb_record(record, task_capacity, stream, arguments);
}

void launch_grouped_mmb_pair_forward(
        const MmbDeploymentRecord & record,
        const char * first_prepacked_weight,
        const char * second_prepacked_weight,
        const void * activations,
        void * first_output,
        void * second_output,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &first_prepacked_weight, &second_prepacked_weight, &activations,
        &first_output, &second_output,
        &task_count, &task_experts, &task_row_starts, &task_row_ends,
        &bytes_per_expert,
    };
    launch_mmb_record(record, task_capacity, stream, arguments);
}

void launch_grouped_mmb_pair_backward(
        const MmbDeploymentRecord & record,
        const void * first_grad_output,
        const void * second_grad_output,
        const char * first_prepacked_weight,
        const char * second_prepacked_weight,
        void * grad_input,
        const std::int32_t * task_count,
        const std::int32_t * task_experts,
        const std::int32_t * task_row_starts,
        const std::int32_t * task_row_ends,
        int task_capacity,
        std::int64_t bytes_per_expert,
        hipStream_t stream) {
    void * arguments[]{
        &first_grad_output, &second_grad_output,
        &first_prepacked_weight, &second_prepacked_weight, &grad_input,
        &task_count, &task_experts, &task_row_starts, &task_row_ends,
        &bytes_per_expert,
    };
    launch_mmb_record(record, task_capacity, stream, arguments);
}

} // namespace torch_ggml_ops::bundle
