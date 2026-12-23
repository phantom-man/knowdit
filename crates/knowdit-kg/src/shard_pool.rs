//! Bounded work-stealing pool for shard extraction.
//!
//! Workers claim shard indices via the landed [`crate::learn_pool::claim_next`]
//! primitive, run an injected per-shard closure, collect results into a Vec
//! indexed by shard position (deterministic output order regardless of
//! completion order), and capture per-shard failures as `(idx, error_string)`
//! so one broken shard never aborts the rest.
//!
//! Hermetic-testing note: a fake LLM is not feasible with the current concrete
//! `LLM` type (there is no trait seam to intercept the network call), so the
//! pool mechanics - claim, ordering, shared-state visibility, and per-shard
//! error isolation - are tested below with injected closures instead. The
//! checkpoint-resume short-circuit lives inside the per-shard closure in
//! `learn.rs`; test (c) verifies the same pattern at the closure seam.

use crate::error::Result;
use crate::learn_pool::claim_next;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Run `total` shards over at most `max_concurrent` workers.
///
/// Each worker loops [`claim_next`]; on `Some(idx)` it awaits `process(idx)`
/// and stores the result in slot `idx`; on `None` it exits. A shard error is
/// recorded as `(idx, error_string)` and the worker CONTINUES to the next
/// claim. After all workers exit, an error naming the failed (and any
/// unclaimed) shard indices is returned if the run is incomplete; otherwise
/// the results are returned in shard-index order.
pub async fn run_shard_pool<T, E, F, Fut>(
    total: u32,
    max_concurrent: usize,
    process: F,
) -> Result<Vec<T>>
where
    T: Send + 'static,
    E: std::fmt::Display + Send + 'static,
    F: Fn(u32) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = std::result::Result<T, E>> + Send + 'static,
{
    if total == 0 {
        return Ok(Vec::new());
    }
    let workers = max_concurrent.max(1).min(total as usize);
    let counter = Arc::new(AtomicU32::new(0));
    let slots: Arc<Mutex<Vec<Option<T>>>> =
        Arc::new(Mutex::new((0..total).map(|_| None).collect()));
    let errors: Arc<Mutex<Vec<(u32, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let process = Arc::new(process);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let (counter, slots, errors, process) = (
            counter.clone(),
            slots.clone(),
            errors.clone(),
            process.clone(),
        );
        handles.push(tokio::spawn(async move {
            loop {
                let Some(idx) = claim_next(&counter, total) else {
                    break;
                };
                match process(idx).await {
                    Ok(v) => slots.lock().unwrap()[idx as usize] = Some(v),
                    Err(e) => errors.lock().unwrap().push((idx, e.to_string())),
                }
            }
        }));
    }
    for h in handles {
        if h.await.is_err() {
            return Err(crate::error::KgError::other(
                "shard extraction worker panicked before all workers exited",
            ));
        }
    }
    let errors = errors.lock().unwrap().clone();
    if !errors.is_empty() {
        let mut idxs: Vec<u32> = errors.iter().map(|(i, _)| *i).collect();
        idxs.sort_unstable();
        idxs.dedup();
        let detail = errors
            .iter()
            .map(|(i, e)| format!("shard {i}: {e}"))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(crate::error::KgError::other(format!(
            "shard extraction failed for shard(s) {idxs:?}: {detail}"
        )));
    }
    let mut out = Vec::with_capacity(total as usize);
    {
        let mut slots = slots.lock().unwrap();
        for (idx, slot) in slots.iter_mut().enumerate() {
            match slot.take() {
                Some(v) => out.push(v),
                None => {
                    let idx = idx as u32;
                    return Err(crate::error::KgError::other(format!(
                        "shard extraction left shard(s) [{idx}] unclaimed after all workers exited"
                    )));
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::Duration;

    type Shared = Arc<Mutex<Vec<u32>>>;

    // (a) 3 shards / 2 workers, one artificially delayed: the slow worker must
    // NOT block the other from claiming the remaining shard, both workers must
    // run concurrently, and the result order must equal shard index order.
    #[tokio::test]
    async fn slow_worker_does_not_block_claims_and_order_is_index_order() {
        let active = Arc::new(AtomicU32::new(0));
        let max_active = Arc::new(AtomicU32::new(0));
        let processed: Shared = Arc::new(Mutex::new(Vec::new()));
        let (a, m, p) = (active.clone(), max_active.clone(), processed.clone());
        let res: Vec<u32> = run_shard_pool(3, 2, move |idx: u32| {
            let (a, m, p) = (a.clone(), m.clone(), p.clone());
            async move {
                let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                m.fetch_max(cur, Ordering::SeqCst);
                if idx == 0 {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                p.lock().unwrap().push(idx);
                a.fetch_sub(1, Ordering::SeqCst);
                Ok::<u32, String>(idx)
            }
        })
        .await
        .unwrap();
        // Deterministic output order by shard index, not completion order.
        assert_eq!(res, vec![0, 1, 2]);
        // All three shards were processed...
        let mut got = processed.lock().unwrap().clone();
        got.sort_unstable();
        assert_eq!(got, vec![0, 1, 2]);
        // ...and both workers ran CONCURRENTLY: with shard 0 held for 50ms by
        // one worker, the other claimed and finished 1 and 2 alongside it. A
        // sequential (blocking) pool would cap max_active at 1.
        assert_eq!(
            max_active.load(Ordering::SeqCst),
            2,
            "slow worker blocked the other worker from claiming shards"
        );
    }

    // (b) shared dedup context: worker A's emission is visible to worker B
    // through the shared state while both run.
    #[tokio::test]
    async fn worker_a_emission_visible_to_worker_b() {
        let shared: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let s = shared.clone();
        let res: Vec<u32> = run_shard_pool(2, 2, move |idx: u32| {
            let s = s.clone();
            async move {
                if idx == 0 {
                    s.lock().unwrap().push("emit-0".to_string());
                    tokio::time::sleep(Duration::from_millis(30)).await;
                } else {
                    // Worker B: spin until worker A's emission shows up.
                    tokio::time::timeout(Duration::from_millis(500), async {
                        loop {
                            if s.lock().unwrap().iter().any(|e| e == "emit-0") {
                                break;
                            }
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("worker B never saw worker A's emission");
                }
                Ok::<u32, String>(idx)
            }
        })
        .await
        .unwrap();
        assert_eq!(res, vec![0, 1]);
        assert!(shared.lock().unwrap().contains(&"emit-0".to_string()));
    }

    // (c) checkpoint resume: a pre-seeded matching (idx, hash) entry is loaded
    // without invoking the per-shard work (LLM-call) path.
    #[tokio::test]
    async fn pre_seeded_shard_loaded_without_llm_call() {
        let mut seeded: HashMap<u32, u32> = HashMap::new();
        seeded.insert(1, 111);
        let seeded = Arc::new(seeded);
        let llm_calls = Arc::new(AtomicU32::new(0));
        let (sd, lc) = (seeded.clone(), llm_calls.clone());
        let res: Vec<u32> = run_shard_pool(3, 2, move |idx: u32| {
            let (sd, lc) = (sd.clone(), lc.clone());
            async move {
                // Same short-circuit pattern learn.rs implements: a stored
                // checkpoint match is returned WITHOUT the LLM call.
                if let Some(v) = sd.get(&idx) {
                    return Ok::<u32, String>(*v);
                }
                lc.fetch_add(1, Ordering::SeqCst);
                Ok(idx * 10)
            }
        })
        .await
        .unwrap();
        // Shard 1 came from the pre-seeded checkpoint entry...
        assert_eq!(res, vec![0, 111, 20]);
        // ...and only the two un-seeded shards hit the work (LLM-call) path.
        assert_eq!(llm_calls.load(Ordering::SeqCst), 2);
    }

    // (d) per-shard error isolation: one shard errors, the others still
    // complete, and the returned error names the failed index.
    #[tokio::test]
    async fn one_shard_errors_others_still_complete_and_error_names_index() {
        let processed: Shared = Arc::new(Mutex::new(Vec::new()));
        let p = processed.clone();
        let outcome = run_shard_pool(3, 2, move |idx: u32| {
            let p = p.clone();
            async move {
                p.lock().unwrap().push(idx);
                if idx == 1 {
                    Err("shard 1 boom".to_string())
                } else {
                    Ok::<u32, String>(idx)
                }
            }
        })
        .await;
        // The healthy shards still completed.
        let mut got = processed.lock().unwrap().clone();
        got.sort_unstable();
        assert_eq!(got, vec![0, 1, 2]);
        // The run reports failure and the message names the failed index.
        let err = outcome.expect_err("failed shard must surface an error");
        let msg = format!("{err}");
        assert!(
            msg.contains("1"),
            "error must name failed index, got: {msg}"
        );
    }
}
