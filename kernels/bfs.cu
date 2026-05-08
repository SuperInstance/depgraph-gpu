// bfs.cu — Parallel BFS for transitive closure
// Each frontier node fans out its edges in parallel.
// Uses a visited bitset (one bit per node) for O(n/32) memory.

#include <cuda_runtime.h>
#include <stdint.h>

// Atomically set bit `node` in the visited bitset.
// Returns 1 if this was the first visit, 0 if already visited.
__device__ int mark_visited(uint32_t* visited, uint32_t node) {
    uint32_t word = node / 32;
    uint32_t bit  = 1u << (node % 32);
    uint32_t old  = atomicOr(&visited[word], bit);
    return (old & bit) == 0 ? 1 : 0;
}

extern "C" __global__ void bfs_frontier_expand(
    const uint32_t* csr_offsets,
    const uint32_t* csr_edges,
    const uint32_t* frontier,
    const uint32_t  frontier_size,
    uint32_t*       next_frontier,
    uint32_t*       next_frontier_size,
    uint32_t*       visited,
    uint32_t        num_nodes)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= frontier_size) return;

    uint32_t node = frontier[tid];
    uint32_t edge_start = csr_offsets[node];
    uint32_t edge_end   = csr_offsets[node + 1];

    for (uint32_t e = edge_start; e < edge_end; e++) {
        uint32_t neighbor = csr_edges[e];
        if (mark_visited(visited, neighbor)) {
            uint32_t pos = atomicAdd(next_frontier_size, 1u);
            next_frontier[pos] = neighbor;
        }
    }
}
