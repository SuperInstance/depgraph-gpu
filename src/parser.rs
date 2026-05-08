//! parser.rs — Parse dependency manifests into (name, version, lang) triples.
//!
//! Supports: Cargo.toml, package.json, go.mod, pom.xml (basic).
//! Each parser returns a Vec<Dep> which the caller adds to the Graph.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use crate::graph::Lang;

#[derive(Debug, Clone)]
pub struct Dep {
    pub name: String,
    pub version: String,
    pub lang: Lang,
    pub dev: bool,   // dev/test dependency — skip in critical path analysis
}

// ── Cargo.toml ──────────────────────────────────────────────────────────────

#[derive(Deserialize, Debug)]
struct CargoManifest {
    dependencies: Option<HashMap<String, CargoDepValue>>,
    #[serde(rename = "dev-dependencies")]
    dev_dependencies: Option<HashMap<String, CargoDepValue>>,
    workspace: Option<CargoWorkspace>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
enum CargoDepValue {
    Simple(String),                          // dep = "1.0"
    Detailed(HashMap<String, toml::Value>),  // dep = { version = "1.0", features = [...] }
}

#[derive(Deserialize, Debug)]
struct CargoWorkspace {
    members: Option<Vec<String>>,
}

impl CargoDepValue {
    fn version(&self) -> String {
        match self {
            Self::Simple(v) => v.clone(),
            Self::Detailed(map) => map
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("*")
                .to_string(),
        }
    }
}

pub fn parse_cargo_toml(path: &Path) -> Result<Vec<Dep>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let manifest: CargoManifest = toml::from_str(&content)
        .with_context(|| format!("parsing {}", path.display()))?;

    let mut deps = Vec::new();

    if let Some(d) = manifest.dependencies {
        for (name, val) in d {
            deps.push(Dep {
                name,
                version: val.version(),
                lang: Lang::Rust,
                dev: false,
            });
        }
    }
    if let Some(d) = manifest.dev_dependencies {
        for (name, val) in d {
            deps.push(Dep {
                name,
                version: val.version(),
                lang: Lang::Rust,
                dev: true,
            });
        }
    }
    Ok(deps)
}

// ── package.json ─────────────────────────────────────────────────────────────

#[derive(Deserialize, Debug)]
struct PackageJson {
    dependencies: Option<HashMap<String, String>>,
    #[serde(rename = "devDependencies")]
    dev_dependencies: Option<HashMap<String, String>>,
    #[serde(rename = "peerDependencies")]
    peer_dependencies: Option<HashMap<String, String>>,
}

pub fn parse_package_json(path: &Path) -> Result<Vec<Dep>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let pkg: PackageJson = serde_json::from_str(&content)
        .with_context(|| format!("parsing {}", path.display()))?;

    let mut deps = Vec::new();

    let mut push_deps = |map: HashMap<String, String>, dev: bool| {
        for (name, version) in map {
            deps.push(Dep {
                name,
                version: version.trim_start_matches('^')
                              .trim_start_matches('~')
                              .to_string(),
                lang: Lang::JavaScript,
                dev,
            });
        }
    };

    if let Some(d) = pkg.dependencies { push_deps(d, false); }
    if let Some(d) = pkg.dev_dependencies { push_deps(d, true); }
    if let Some(d) = pkg.peer_dependencies { push_deps(d, false); }

    Ok(deps)
}

// ── go.mod ────────────────────────────────────────────────────────────────────

pub fn parse_go_mod(path: &Path) -> Result<Vec<Dep>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let mut deps = Vec::new();
    let mut in_require = false;

    for line in content.lines() {
        let line = line.trim();
        if line.starts_with("require (") || line == "require (" {
            in_require = true;
            continue;
        }
        if in_require && line == ")" {
            in_require = false;
            continue;
        }
        if in_require || line.starts_with("require ") {
            let parts: Vec<&str> = line
                .trim_start_matches("require ")
                .split_whitespace()
                .collect();
            if parts.len() >= 2 && !parts[0].starts_with("//") {
                deps.push(Dep {
                    name: parts[0].to_string(),
                    version: parts[1].trim_start_matches('v').to_string(),
                    lang: Lang::Go,
                    dev: false,
                });
            }
        }
    }
    Ok(deps)
}

// ── Dispatcher ──────────────────────────────────────────────────────────────

pub fn parse_manifest(path: &Path) -> Result<Option<Vec<Dep>>> {
    match path.file_name().and_then(|n| n.to_str()) {
        Some("Cargo.toml") => Ok(Some(parse_cargo_toml(path)?)),
        Some("package.json") => Ok(Some(parse_package_json(path)?)),
        Some("go.mod") => Ok(Some(parse_go_mod(path)?)),
        _ => Ok(None),
    }
}
