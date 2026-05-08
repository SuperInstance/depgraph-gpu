//! plato.rs — Write dependency graph data to PLATO knowledge base.
//!
//! PLATO rooms used:
//!   depgraph/snapshots/{YYYY-MM-DD}   — Full graph JSON
//!   depgraph/checks/latest            — Latest check results
//!   depgraph/impact/{dep_name}        — Per-dep impact reports

use anyhow::Result;
use crate::graph::Graph;

const PLATO_ROOM_PREFIX: &str = "depgraph";

pub async fn write_graph_snapshot(graph: &Graph, base_url: &str) -> Result<()> {
    let today = chrono::Utc::now().format("%Y-%m-%d");
    let room = format!("{}/snapshots/{}", PLATO_ROOM_PREFIX, today);

    let payload = serde_json::json!({
        "node_count": graph.node_count(),
        "edge_count": graph.edge_count(),
        "nodes": graph.nodes,
        "timestamp": chrono::Utc::now().to_rfc3339(),
    });

    let client = reqwest::Client::new();
    let url = format!("{}/rooms/{}", base_url, room);
    client.post(&url)
        .json(&payload)
        .send()
        .await?
        .error_for_status()?;

    tracing::info!("Wrote graph snapshot to PLATO room: {}", room);
    Ok(())
}

pub async fn write_check_results(
    results: &[String],
    base_url: &str,
) -> Result<()> {
    let room = format!("{}/checks/latest", PLATO_ROOM_PREFIX);
    let payload = serde_json::json!({
        "issues": results,
        "timestamp": chrono::Utc::now().to_rfc3339(),
        "issue_count": results.len(),
    });

    let client = reqwest::Client::new();
    client.post(&format!("{}/rooms/{}", base_url, room))
        .json(&payload)
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}
