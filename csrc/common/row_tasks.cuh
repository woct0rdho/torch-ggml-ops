#pragma once

#include "gguf_types.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace torch_ggml_ops::common {

// Build flat device row-task descriptors from `(expert_indices, expert_offsets)`
// in one 256-thread workgroup using wave32 shuffle prefix scans.
//
// Each active group is split into tiles of at most `row_tile` rows. Output
// writes are strictly bounded by `task_capacity` so malformed route offsets
// cannot overwrite adjacent memory.
static __device__ __forceinline__ void grouped_mmq_build_row_tasks_body(
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int32_t * __restrict__ task_count,
        int32_t * __restrict__ task_experts,
        int32_t * __restrict__ task_row_starts,
        int32_t * __restrict__ task_row_ends,
        int num_experts,
        int num_groups,
        int nrows_activation,
        int row_tile,
        int task_capacity) {
    constexpr int THREADS = 256;
    constexpr int WAVES = THREADS / WARP_SIZE;
    __shared__ int wave_totals[WAVES];
    const int slot = threadIdx.x;
    const int wave = slot / WARP_SIZE;
    const int lane = slot % WARP_SIZE;
    int task_base = 0;

    for (int chunk = 0; chunk < num_groups; chunk += THREADS) {
        const int group = chunk + slot;
        int row_begin = 0;
        int row_end = 0;
        int expert = -1;
        int group_tasks = 0;
        if (group < num_groups && row_tile > 0) {
            row_begin = group == 0 ? 0 : expert_offsets[group - 1];
            row_end = expert_offsets[group];
            const int64_t expert64 = expert_indices[group];
            if (expert64 >= 0 && expert64 < num_experts && row_begin >= 0 &&
                row_end > row_begin && row_end <= nrows_activation) {
                expert = static_cast<int>(expert64);
                group_tasks = (row_end - row_begin + row_tile - 1) / row_tile;
            }
        }

        // Intra-wave inclusive prefix scan using wave32 shuffles (no LDS/barrier).
        int inclusive = group_tasks;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const int up = __shfl_up(inclusive, offset, WARP_SIZE);
            if (lane >= offset) {
                inclusive += up;
            }
        }
        if (lane == WARP_SIZE - 1) {
            wave_totals[wave] = inclusive;
        }
        lds_barrier();

        int wave_prefix = 0;
        int chunk_total = 0;
#pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            const int wt = wave_totals[w];
            if (w < wave) {
                wave_prefix += wt;
            }
            chunk_total += wt;
        }

        const int task_begin = task_base + wave_prefix + (inclusive - group_tasks);
        if (group < num_groups && group_tasks > 0) {
            for (int task = 0; task < group_tasks; ++task) {
                const int task_index = task_begin + task;
                if (task_index >= task_capacity) {
                    break;
                }
                const int task_row_start = row_begin + task * row_tile;
                task_experts[task_index] = expert;
                task_row_starts[task_index] = task_row_start;
                task_row_ends[task_index] = min(task_row_start + row_tile, row_end);
            }
        }

        task_base += chunk_total;
        if (chunk + THREADS < num_groups) {
            lds_barrier();
        }
    }

    if (slot == 0) {
        task_count[0] = min(task_base, task_capacity);
    }
}

} // namespace torch_ggml_ops::common
