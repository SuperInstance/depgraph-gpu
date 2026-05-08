// topsort.cu — Parallel topological sort (Kahn's algorithm)
// Target: sm_86 (RTX 4050 Ada), CUDA 11.5
//
// Algorithm: multi-wave Kahn's.
// Each wave processes all nodes with in_degree == 0 in parallel.
// After each wave, atomically decrement in-degrees of successors.
// Nodes that reach in_degree == 0 join the next wave.
// A cycle exists if total processed < num_nodes after all waves complete.

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void topsort_init_queue(
    const uint32_t* in_degrees,
    uint32_t* ready_queue,
    uint32_t* ready_count,
    uint32_t  num_nodes)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nodes) return;

    if (in_degrees[tid] == 0) {
        uint32_t pos = atomicAdd(ready_count, 1u);
        ready_queue[pos] = tid;
    }
}

extern "C" __global__ void topsort_step(
    const uint32_t* csr_offsets,
    const uint32_t* csr_edges,
    uint32_t*       in_degrees,
    const uint32_t* current_wave,
    const uint32_t  wave_size,
    uint32_t*       next_wave,
    uint32_t*       next_wave_size,
    uint32_t*       result,
    uint32_t*       result_count)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wave_size) return;

    uint32_t node = current_wave[tid];

    // Append to result in order-stable position
    uint32_t out_pos = atomicAdd(result_count, 1u);
    result[out_pos] = node;

    // Decrement in-degrees of all successors
    uint32_t edge_start = csr_offsets[node];
    uint32_t edge_end   = csr_offsets[node + 1];

    for (uint32_t e = edge_start; e < edge_end; e++) {
        uint32_t neighbor = csr_edges[e];
        // atomicSub returns old value; new value = old - 1
        uint32_t old_deg = atomicSub(&in_degrees[neighbor], 1u);
        if (old_deg == 1) {
            // This neighbor just reached 0 — add to next wave
            uint32_t q_pos = atomicAdd(next_wave_size, 1u);
            next_wave[q_pos] = neighbor;
        }
    }
}
