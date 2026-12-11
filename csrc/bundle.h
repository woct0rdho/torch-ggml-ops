#pragma once

#include "generated/bundle_table.cuh"

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace torch_ggml_ops::bundle {

const QuantLayout * find_quant_layout(std::int32_t quant_type);

const MmqDeploymentRecord & require_mmq_deployment(
        int operation,
        std::int32_t quant_type,
        int groups,
        int rows,
        int out_features,
        int in_features);

const MmbDeploymentRecord & require_mmb_deployment(
        int operation,
        std::int32_t quant_type,
        int rows,
        int out_features,
        int in_features);

void launch_quantize(
        KernelIndex producer,
        const void * input,
        void * output,
        std::int64_t rows,
        std::int64_t rows_padded,
        std::int64_t in_features,
        hipStream_t stream);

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
        hipStream_t stream);

void launch_dense_forward(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        int rows,
        int rows_padded,
        int out_features,
        int in_features,
        hipStream_t stream);

void launch_dense_backward(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        int rows,
        int out_features,
        int in_features,
        int weight_block_values,
        hipStream_t stream);

void launch_dense_backward_split(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * partials,
        int rows,
        int out_features,
        int in_features,
        int weight_block_values,
        hipStream_t stream);

void launch_dense_backward_split_reduce(
        const void * partials,
        void * grad_input,
        int rows,
        int in_features,
        int slices,
        hipStream_t stream);

void launch_batched_forward(
        const MmqDeploymentRecord & record,
        const char * packed_weight,
        const int * activations,
        void * output,
        int tokens,
        int out_features,
        std::int64_t bytes_per_group,
        hipStream_t stream);

void launch_batched_backward(
        const MmqDeploymentRecord & record,
        const void * grad_output,
        const char * packed_weight,
        void * grad_input,
        int tokens,
        int out_features,
        std::int64_t bytes_per_group,
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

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
        hipStream_t stream);

} // namespace torch_ggml_ops::bundle
