//! cuda/mod.rs — GPU context management and dispatch.
//!
//! Architecture decision: the GPU path and CPU path share the same
//! Graph struct (CSR layout). The GPU code uploads CSR directly —
//! no re-encoding needed. CPU fallback runs petgraph or our own
//! BFS/Kahn when CUDA is unavailable.

use crate::graph::Graph;
use anyhow::Result;
use std::collections::HashSet;

#[cfg(feature = "gpu")]
use cudarc::driver::{CudaDevice, CudaFunction, LaunchAsync, LaunchConfig};

pub struct GpuContext {
    #[cfg(feature = "gpu")]
    device: std::sync::Arc<CudaDevice>,
    pub available: bool,
}

impl GpuContext {
    /// Try to initialize CUDA. Falls back gracefully if no GPU.
    pub fn new() -> Self {
        #[cfg(feature = "gpu")]
        {
            match CudaDevice::new(0) {
                Ok(dev) => {
                    tracing::info!("CUDA device 0 initialized: {:?}", dev.name());
                    return GpuContext { device: dev, available: true };
                }
                Err(e) => {
                    tracing::warn!("CUDA unavailable ({}), using CPU fallback", e);
                }
            }
        }
        GpuContext {
            #[cfg(feature = "gpu")]
            device: unreachable!(),
            available: false,
        }
    }

    /// Topological sort — GPU if available, else CPU Kahn's.
    pub fn topological_sort(&self, graph: &Graph) -> Result<Vec<u32>> {
        #[cfg(feature = "gpu")]
        if self.available {
            return crate::cuda::topsort::gpu_topsort(&self.device, graph);
        }
        graph.topological_sort().map_err(|cycle| {
            anyhow::anyhow!("Cycle detected in nodes: {:?}", cycle)
        })
    }

    /// Transitive closure via BFS — GPU if available, else CPU BFS.
    pub fn transitive_closure(&self, graph: &Graph, start: u32) -> Result<HashSet<u32>> {
        #[cfg(feature = "gpu")]
        if self.available {
            return crate::cuda::bfs::gpu_bfs(&self.device, graph, start);
        }
        Ok(graph.transitive_closure(start))
    }

    /// SHA-256 hashes of all nodes (for integrity/cache checking).
    pub fn hash_nodes(&self, data: &[Vec<u8>]) -> Result<Vec<[u8; 32]>> {
        #[cfg(feature = "gpu")]
        if self.available {
            return crate::cuda::hash::gpu_sha256_batch(&self.device, data);
        }
        // CPU fallback
        use sha2::{Sha256, Digest};
        Ok(data.iter().map(|d| {
            let mut h = Sha256::new();
            h.update(d);
            h.finalize().into()
        }).collect())
    }
}
