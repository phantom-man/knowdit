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

/// Work-stealing claim: atomically reserve the next shard index.
/// Returns Some(i) iff the reserved index is below `total`, else None.
pub fn claim_next(
    counter: &std::sync::atomic::AtomicU32,
    total: u32,
) -> Option<u32> {
    let i = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if i < total {
        Some(i)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::sync::Arc;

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
        assert!(claim_next(&counter, total).is_none(), "exhausted counter must return None");
    }
}
