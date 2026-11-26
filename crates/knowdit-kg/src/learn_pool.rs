//! Extraction seat-pool configuration and work-stealing claim counter.
//!
//! Config-driven concurrency for semantic shard extraction: seats come from
//! the seat registry JSON's `extraction_pool` block; an absent block means
//! legacy sequential behavior (max_concurrent = 1).

use serde::Deserialize;

use crate::error::Result;

/// Config-driven LLM seat pool for parallel semantic extraction.
/// An absent `extraction_pool` block means legacy sequential behavior
/// (one seat, max_concurrent = 1).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ExtractionPoolConfig {
    #[serde(default)]
    pub seats: Vec<String>,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
}

fn default_max_concurrent() -> usize {
    1
}

impl Default for ExtractionPoolConfig {
    fn default() -> Self {
        Self {
            seats: Vec::new(),
            max_concurrent: 1,
        }
    }
}

#[derive(Deserialize)]
struct RegistryFile {
    #[serde(default)]
    extraction_pool: Option<ExtractionPoolConfig>,
}

/// Parse a seat-registry JSON document into the extraction pool config.
/// An absent `extraction_pool` block yields the legacy sequential default.
pub fn parse_registry(text: &str) -> Result<ExtractionPoolConfig> {
    let file: RegistryFile = serde_json::from_str(text)?;
    Ok(file.extraction_pool.unwrap_or_default())
}

/// Load the extraction pool config from a seat-registry file path.
/// The path is passed in by the caller; no path is hardcoded here.
pub fn load_extraction_pool_config(path: &std::path::Path) -> Result<ExtractionPoolConfig> {
    parse_registry(&std::fs::read_to_string(path)?)
}

/// Env var pointing at the seat-registry JSON that carries `extraction_pool`.
pub const EXTRACTION_POOL_CONFIG_ENV: &str = "KNOWDIT_EXTRACTION_POOL_CONFIG";

/// Resolve worker concurrency from config (G47/G50): env-pointed registry ->
/// `extraction_pool.max_concurrent`; absent/unreadable => 1 (legacy sequential).
/// Never a hardcoded constant at the call site.
pub fn max_concurrent_from_env() -> usize {
    max_concurrent_from_path(std::env::var(EXTRACTION_POOL_CONFIG_ENV).ok().as_deref())
}

/// Pure seam (no env mutation, so tests are race-free): a readable registry
/// path yields its configured concurrency; None/unreadable => 1.
pub fn max_concurrent_from_path(path: Option<&str>) -> usize {
    path.and_then(|p| load_extraction_pool_config(std::path::Path::new(p)).ok())
        .map(|c| c.max_concurrent)
        .unwrap_or(1)
}

/// Work-stealing claim: atomically reserve the next shard index.
/// Returns Some(i) iff the reserved index is below `total`, else None.
pub fn claim_next(counter: &std::sync::atomic::AtomicU32, total: u32) -> Option<u32> {
    let i = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if i < total { Some(i) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn extraction_pool_config_parses_present_block() {
        let raw = r#"{"extraction_pool":{"seats":["a","b"],"max_concurrent":8}}"#;
        let cfg = parse_registry(raw).expect("registry JSON should parse");
        assert_eq!(cfg.seats, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(cfg.max_concurrent, 8);
    }

    #[test]
    fn extraction_pool_config_absent_block_is_legacy_sequential() {
        let raw = r#"{"other":1}"#;
        let cfg = parse_registry(raw).expect("registry JSON should parse");
        assert!(cfg.seats.is_empty());
        assert_eq!(cfg.max_concurrent, 1);
        assert_eq!(cfg, ExtractionPoolConfig::default());
    }

    #[test]
    fn max_concurrent_resolves_from_env_pointed_registry() {
        // G47/G50: the call site must NOT hardcode concurrency. Owner default 8
        // comes from config; an absent/unreadable path keeps legacy sequential.
        let dir = std::env::temp_dir().join(format!("knowdit_pool_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("registry.json");
        std::fs::write(
            &p,
            r#"{"extraction_pool":{"seats":["a"],"max_concurrent":8}}"#,
        )
        .unwrap();
        assert_eq!(
            max_concurrent_from_path(p.to_str()),
            8,
            "config max_concurrent must win"
        );
        assert_eq!(
            max_concurrent_from_path(dir.join("missing.json").to_str()),
            1,
            "unreadable config => legacy sequential"
        );
        assert_eq!(
            max_concurrent_from_path(None),
            1,
            "absent config => legacy sequential"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn claim_next_yields_each_index_exactly_once_across_tasks() {
        let counter = Arc::new(AtomicU32::new(0));
        let total = 20u32;
        let collected: Arc<std::sync::Mutex<Vec<u32>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let counter = counter.clone();
                let collected = collected.clone();
                s.spawn(move || {
                    for _ in 0..40 {
                        if let Some(i) = claim_next(&counter, total) {
                            collected.lock().unwrap().push(i);
                        }
                    }
                });
            }
        });
        let mut got = collected.lock().unwrap().clone();
        got.sort_unstable();
        let want: Vec<u32> = (0..total).collect();
        assert_eq!(got, want, "each index 0..20 must be claimed exactly once");
        assert!(
            claim_next(&counter, total).is_none(),
            "exhausted counter must return None"
        );
    }
}
