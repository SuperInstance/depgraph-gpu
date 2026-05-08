//! graph.rs — Core dependency graph data structure.
//!
//! Uses a CSR (Compressed Sparse Row) representation because:
//! 1. Cache-friendly for CPU graph traversals
//! 2. Directly uploadable to CUDA global memory without transformation
//! 3. Trivially serializable for PLATO persistence

use std::collections::{HashMap, HashSet, VecDeque};

/// A node in the dependency graph.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Node {
    pub id: u32,
    pub name: String,       // "serde", "@babel/core", "github.com/foo/bar"
    pub version: String,    // "1.0.0"
    pub lang: Lang,
    pub repo: Option<String>, // Which of our 1400 repos declared this dep
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub enum Lang {
    Rust,
    JavaScript,
    Go,
    Maven,
    Unknown,
}

/// Compact graph representation suitable for GPU upload.
///
/// CSR layout:
///   edges[csr_offsets[i] .. csr_offsets[i+1]] = successors of node i
#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub name_to_id: HashMap<String, u32>,
    // CSR adjacency (directed: A→B means A depends on B)
    pub csr_offsets: Vec<u32>,   // len = nodes.len() + 1
    pub csr_edges: Vec<u32>,     // len = total_edges
    pub in_degrees: Vec<u32>,    // per-node in-degree for Kahn's
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Get or create a node by name+version.
    pub fn get_or_insert(&mut self, name: &str, version: &str, lang: Lang) -> u32 {
        let key = format!("{}@{}", name, version);
        if let Some(&id) = self.name_to_id.get(&key) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            id,
            name: name.to_string(),
            version: version.to_string(),
            lang,
            repo: None,
        });
        self.name_to_id.insert(key, id);
        id
    }

    /// Add a directed edge: `from` depends on `to`.
    ///
    /// Edges are collected in a temporary adjacency list;
    /// call `finalize()` to build CSR before running algorithms.
    pub fn add_edge(&mut self, from: u32, to: u32) {
        // Store as a raw edge for later CSR construction.
        // We abuse csr_edges as a flat edge list until finalize() is called.
        self.csr_edges.push(from);
        self.csr_edges.push(to);
    }

    /// Build CSR from the flat edge list.
    /// Must be called before `topological_sort`, `transitive_closure`, or GPU upload.
    pub fn finalize(&mut self) {
        let n = self.nodes.len();
        if n == 0 { return; }

        // csr_edges is currently [from0, to0, from1, to1, ...]
        // Build proper CSR from this.
        let raw_edges: Vec<(u32, u32)> = self.csr_edges
            .chunks_exact(2)
            .map(|c| (c[0], c[1]))
            .collect();
        self.csr_edges.clear();

        let mut adj: Vec<Vec<u32>> = vec![vec![]; n];
        self.in_degrees = vec![0u32; n];

        for (from, to) in &raw_edges {
            adj[*from as usize].push(*to);
            self.in_degrees[*to as usize] += 1;
        }

        self.csr_offsets = Vec::with_capacity(n + 1);
        self.csr_offsets.push(0);
        for neighbors in &adj {
            let prev = *self.csr_offsets.last().unwrap();
            self.csr_offsets.push(prev + neighbors.len() as u32);
            self.csr_edges.extend_from_slice(neighbors);
        }
    }

    /// CPU topological sort (Kahn's algorithm).
    ///
    /// Returns `Ok(order)` with node IDs in topological order,
    /// or `Err(cycle_members)` if a cycle is detected.
    pub fn topological_sort(&self) -> Result<Vec<u32>, Vec<u32>> {
        let n = self.nodes.len();
        let mut in_deg = self.in_degrees.clone();
        let mut queue: VecDeque<u32> = (0..n as u32)
            .filter(|&i| in_deg[i as usize] == 0)
            .collect();
        let mut order = Vec::with_capacity(n);

        while let Some(node) = queue.pop_front() {
            order.push(node);
            let start = self.csr_offsets[node as usize] as usize;
            let end = self.csr_offsets[node as usize + 1] as usize;
            for &neighbor in &self.csr_edges[start..end] {
                in_deg[neighbor as usize] -= 1;
                if in_deg[neighbor as usize] == 0 {
                    queue.push_back(neighbor);
                }
            }
        }

        if order.len() == n {
            Ok(order)
        } else {
            // Remaining nodes with in_deg > 0 are cycle members
            let cycle: Vec<u32> = (0..n as u32)
                .filter(|&i| in_deg[i as usize] > 0)
                .collect();
            Err(cycle)
        }
    }

    /// CPU BFS transitive closure: returns all transitive dependencies of `start`.
    pub fn transitive_closure(&self, start: u32) -> HashSet<u32> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(start);

        while let Some(node) = queue.pop_front() {
            let s = self.csr_offsets[node as usize] as usize;
            let e = self.csr_offsets[node as usize + 1] as usize;
            for &neighbor in &self.csr_edges[s..e] {
                if visited.insert(neighbor) {
                    queue.push_back(neighbor);
                }
            }
        }
        visited
    }

    /// Impact analysis: which nodes (transitively) depend on `changed`?
    ///
    /// This is transitive closure on the REVERSE graph — i.e., which nodes
    /// would break if `changed` changed its API.
    pub fn impact_of(&self, changed: u32) -> HashSet<u32> {
        // Build reverse adjacency on the fly (cheaper than storing two graphs)
        let n = self.nodes.len();
        let mut rev_adj: Vec<Vec<u32>> = vec![vec![]; n];
        for from in 0..n as u32 {
            let s = self.csr_offsets[from as usize] as usize;
            let e = self.csr_offsets[from as usize + 1] as usize;
            for &to in &self.csr_edges[s..e] {
                rev_adj[to as usize].push(from);
            }
        }

        let mut impacted = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(changed);

        while let Some(node) = queue.pop_front() {
            for &dep in &rev_adj[node as usize] {
                if impacted.insert(dep) {
                    queue.push_back(dep);
                }
            }
        }
        impacted
    }

    pub fn node_count(&self) -> usize { self.nodes.len() }
    pub fn edge_count(&self) -> usize { self.csr_edges.len() }
}
