//! main.rs — depgraph CLI
//!
//! Subcommands:
//!   scan     — Walk repos, build graph, save to PLATO
//!   check    — Detect circular deps, outdated versions, dupes
//!   impact   — "If X changes, what breaks?" transitive impact analysis
//!   visualize — Generate DOT/mermaid graph output

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

mod graph;
mod parser;
mod analysis;
mod reporter;
mod plato;
mod openclaw;
pub mod cuda;

#[derive(Parser)]
#[command(name = "depgraph", version, about = "GPU-accelerated dependency graph analyzer")]
struct Cli {
    /// Enable verbose logging
    #[arg(short, long, global = true)]
    verbose: bool,

    /// PLATO base URL (default: http://147.224.38.131:8847)
    #[arg(long, global = true, env = "PLATO_URL",
          default_value = "http://147.224.38.131:8847")]
    plato_url: String,

    /// Disable GPU acceleration (force CPU path)
    #[arg(long, global = true)]
    no_gpu: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Scan repos and build dependency graph
    Scan {
        /// Root directory containing repos (or a single repo)
        #[arg(value_name = "PATH")]
        path: PathBuf,

        /// Output format: json, dot, mermaid, summary
        #[arg(short, long, default_value = "summary")]
        output: String,

        /// Write results to PLATO room
        #[arg(long)]
        plato: bool,

        /// Maximum depth for recursive repo discovery
        #[arg(long, default_value = "3")]
        depth: usize,
    },

    /// Check for problems: circular deps, version conflicts, duplicates
    Check {
        #[arg(value_name = "PATH")]
        path: PathBuf,

        /// Exit code 1 if any issues found (for CI use)
        #[arg(long)]
        strict: bool,
    },

    /// Compute transitive impact of changing a dependency
    Impact {
        #[arg(value_name = "PATH")]
        path: PathBuf,

        /// Dependency name (e.g., "serde", "react", "github.com/foo/bar")
        #[arg(value_name = "DEP")]
        dep: String,

        /// Version of the dep (default: match any)
        #[arg(short, long)]
        version: Option<String>,
    },

    /// Generate visualization (DOT or mermaid)
    Visualize {
        #[arg(value_name = "PATH")]
        path: PathBuf,

        /// Output format: dot or mermaid
        #[arg(short, long, default_value = "dot")]
        format: String,

        /// Output file (default: stdout)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Only include nodes reachable from this dep
        #[arg(long)]
        focus: Option<String>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let log_level = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::new(log_level))
        .init();

    let gpu = if cli.no_gpu {
        cuda::GpuContext { available: false }
    } else {
        cuda::GpuContext::new()
    };

    if gpu.available {
        tracing::info!("GPU acceleration: ENABLED (sm_86)");
    } else {
        tracing::info!("GPU acceleration: DISABLED (CPU fallback)");
    }

    match cli.command {
        Commands::Scan { path, output, plato, depth } => {
            cmd_scan(&gpu, &path, &output, plato, depth, &cli.plato_url).await?;
        }
        Commands::Check { path, strict } => {
            let exit_code = cmd_check(&gpu, &path, strict).await?;
            std::process::exit(exit_code);
        }
        Commands::Impact { path, dep, version } => {
            cmd_impact(&gpu, &path, &dep, version.as_deref()).await?;
        }
        Commands::Visualize { path, format, output, focus } => {
            cmd_visualize(&gpu, &path, &format, output.as_deref(), focus.as_deref()).await?;
        }
    }

    Ok(())
}

async fn cmd_scan(
    gpu: &cuda::GpuContext,
    path: &PathBuf,
    output: &str,
    write_plato: bool,
    depth: usize,
    plato_url: &str,
) -> Result<()> {
    use indicatif::{ProgressBar, ProgressStyle};

    tracing::info!("Scanning: {}", path.display());
    let pb = ProgressBar::new_spinner();
    pb.set_style(ProgressStyle::default_spinner()
        .template("{spinner} {msg}")?);
    pb.set_message("Walking manifests...");

    let mut g = graph::Graph::new();
    let manifests = analysis::discover_manifests(path, depth)?;
    pb.set_length(manifests.len() as u64);

    for manifest_path in &manifests {
        pb.inc(1);
        pb.set_message(format!("{}", manifest_path.display()));
        if let Some(deps) = parser::parse_manifest(manifest_path)? {
            let repo_name = manifest_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();

            let parent_id = g.get_or_insert(
                &repo_name,
                "local",
                graph::Lang::Unknown,
            );
            g.nodes[parent_id as usize].repo = Some(repo_name);

            for dep in deps {
                if dep.dev { continue; }
                let dep_id = g.get_or_insert(&dep.name, &dep.version, dep.lang);
                g.add_edge(parent_id, dep_id);
            }
        }
    }

    g.finalize();
    pb.finish_with_message(format!(
        "Built graph: {} nodes, {} edges",
        g.node_count(), g.edge_count()
    ));

    reporter::render(&g, output, &mut std::io::stdout())?;

    if write_plato {
        plato::write_graph_snapshot(&g, plato_url).await?;
    }

    Ok(())
}

async fn cmd_check(
    gpu: &cuda::GpuContext,
    path: &PathBuf,
    strict: bool,
) -> Result<i32> {
    let mut g = graph::Graph::new();
    let manifests = analysis::discover_manifests(path, 3)?;
    for manifest_path in &manifests {
        if let Some(deps) = parser::parse_manifest(manifest_path)? {
            let parent = manifest_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            let pid = g.get_or_insert(&parent, "local", graph::Lang::Unknown);
            for dep in deps.into_iter().filter(|d| !d.dev) {
                let did = g.get_or_insert(&dep.name, &dep.version, dep.lang);
                g.add_edge(pid, did);
            }
        }
    }
    g.finalize();

    let issues = analysis::check_all(&g, gpu)?;
    let has_issues = !issues.is_empty();

    for issue in &issues {
        println!("{}", issue);
    }

    if !has_issues {
        println!("No issues found.");
    }

    Ok(if strict && has_issues { 1 } else { 0 })
}

async fn cmd_impact(
    gpu: &cuda::GpuContext,
    path: &PathBuf,
    dep: &str,
    version: Option<&str>,
) -> Result<()> {
    let mut g = graph::Graph::new();
    let manifests = analysis::discover_manifests(path, 3)?;
    for mp in &manifests {
        if let Some(deps) = parser::parse_manifest(mp)? {
            let parent = mp.parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()).unwrap_or("unknown").to_string();
            let pid = g.get_or_insert(&parent, "local", graph::Lang::Unknown);
            for d in deps.into_iter().filter(|d| !d.dev) {
                let did = g.get_or_insert(&d.name, &d.version, d.lang);
                g.add_edge(pid, did);
            }
        }
    }
    g.finalize();

    let ver = version.unwrap_or("*");
    let key = format!("{}@{}", dep, ver);
    let target_id = g.name_to_id.iter()
        .find(|(k, _)| k.starts_with(&format!("{}@", dep)))
        .map(|(_, &id)| id);

    match target_id {
        None => println!("Dependency '{}' not found in graph.", dep),
        Some(id) => {
            let impacted = g.impact_of(id);
            println!("Changing '{}' affects {} packages:", dep, impacted.len());
            let mut names: Vec<&str> = impacted.iter()
                .map(|&i| g.nodes[i as usize].name.as_str())
                .collect();
            names.sort();
            for name in names {
                println!("  - {}", name);
            }
        }
    }
    Ok(())
}

async fn cmd_visualize(
    _gpu: &cuda::GpuContext,
    path: &PathBuf,
    format: &str,
    output: Option<&std::path::Path>,
    focus: Option<&str>,
) -> Result<()> {
    let mut g = graph::Graph::new();
    let manifests = analysis::discover_manifests(path, 3)?;
    for mp in &manifests {
        if let Some(deps) = parser::parse_manifest(mp)? {
            let parent = mp.parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()).unwrap_or("unknown").to_string();
            let pid = g.get_or_insert(&parent, "local", graph::Lang::Unknown);
            for d in deps.into_iter().filter(|d| !d.dev) {
                let did = g.get_or_insert(&d.name, &d.version, d.lang);
                g.add_edge(pid, did);
            }
        }
    }
    g.finalize();

    let mut out: Box<dyn std::io::Write> = match output {
        Some(p) => Box::new(std::fs::File::create(p)?),
        None => Box::new(std::io::stdout()),
    };

    reporter::render_viz(&g, format, focus, &mut out)?;
    Ok(())
}
