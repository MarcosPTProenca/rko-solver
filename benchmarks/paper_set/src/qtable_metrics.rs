//! Greedy-action diversity and learned-policy summary metrics for exported Q-tables.
//!
//! Objective:
//! - Compute deterministic action-diversity metrics and greedy target vectors from
//!   `QTableSnapshot` entries returned in `PortfolioResult::reports`.
//!
//! Technical approach:
//! - For each adaptive search with an exported snapshot, select each state's greedy
//!   destination (first action holding the maximum Q-value, matching `QLearning`), then
//!   compute normalized Shannon entropy, distinct-target fraction, and self-loop fraction.
//! - Zero external dependencies; no mutation of `rko-core`.
//!
//! Flow (pseudocode):
//! 1. Extract greedy target indices for every state in each exported `QTableSnapshot`.
//! 2. Compute per-snapshot normalized entropy, unique-target fraction, and self-action fraction.
//! 3. Average the scalar metrics across all exported snapshots and serialize as a JSON member.
//!
//! Important criteria:
//! - Emits nothing when no search exported a Q-table snapshot, so default output is unchanged.
//! - Uses deterministic tie-breaking (strictly greater `q` replaces current maximum).
//!
//! Inputs/Outputs:
//! - Input: `&[SearchReport]` from a finished portfolio run.
//! - Output: Empty string, or the `qtable_summary` JSON member preceded by a comma.

use rko_core::qlearning::QTableSnapshot;
use rko_core::report::SearchReport;

struct TableSummary {
    entropy_norm: f64,
    unique_frac: f64,
    self_frac: f64,
    targets: Vec<usize>,
}

fn greedy_target(actions: &[(usize, f64)]) -> usize {
    let mut best_target = 0usize;
    let mut best_q = f64::NEG_INFINITY;
    for &(dest, q) in actions {
        if q > best_q {
            best_q = q;
            best_target = dest;
        }
    }
    best_target
}

fn summarize_snapshot(snapshot: &QTableSnapshot) -> TableSummary {
    let n = snapshot.states.len();
    if n == 0 {
        return TableSummary {
            entropy_norm: 0.0,
            unique_frac: 0.0,
            self_frac: 0.0,
            targets: Vec::new(),
        };
    }
    let mut targets = Vec::with_capacity(n);
    let mut counts = vec![0usize; n];
    let mut self_count = 0usize;
    for (idx, state) in snapshot.states.iter().enumerate() {
        let dest = greedy_target(&state.actions);
        targets.push(dest);
        if dest < n {
            counts[dest] += 1;
        }
        if dest == idx {
            self_count += 1;
        }
    }
    let mut unique = 0usize;
    let mut entropy = 0.0f64;
    let total = n as f64;
    for &count in &counts {
        if count > 0 {
            unique += 1;
            let p = count as f64 / total;
            entropy -= p * p.ln();
        }
    }
    let entropy_norm = if n > 1 {
        entropy / (n as f64).ln()
    } else {
        0.0
    };
    TableSummary {
        entropy_norm,
        unique_frac: unique as f64 / total,
        self_frac: self_count as f64 / total,
        targets,
    }
}

/// Formats aggregated Q-table diversity and greedy target vectors as a JSON member.
///
/// Returns an empty string when no search report carries an exported [`QTableSnapshot`].
///
/// # Arguments
///
/// * `reports` - Per-search reports from a completed portfolio execution.
///
/// # Returns
///
/// Empty string, or `,"qtable_summary":{...}` holding `tables`, `greedy_entropy_norm`,
/// `greedy_unique_frac`, `greedy_self_frac`, and `greedy_targets`.
#[must_use]
pub fn summary_field(reports: &[SearchReport]) -> String {
    let summaries: Vec<TableSummary> = reports
        .iter()
        .filter_map(|r| r.qtable.as_ref().map(summarize_snapshot))
        .collect();
    if summaries.is_empty() {
        return String::new();
    }
    let k = summaries.len() as f64;
    let entropy_norm = summaries.iter().map(|s| s.entropy_norm).sum::<f64>() / k;
    let unique_frac = summaries.iter().map(|s| s.unique_frac).sum::<f64>() / k;
    let self_frac = summaries.iter().map(|s| s.self_frac).sum::<f64>() / k;
    let target_arrays: Vec<String> = summaries
        .iter()
        .map(|s| {
            let nums: Vec<String> = s.targets.iter().map(usize::to_string).collect();
            format!("[{}]", nums.join(","))
        })
        .collect();
    format!(
        ",\"qtable_summary\":{{\"tables\":{},\"greedy_entropy_norm\":{entropy_norm:.6},\"greedy_unique_frac\":{unique_frac:.6},\"greedy_self_frac\":{self_frac:.6},\"greedy_targets\":[{}]}}",
        summaries.len(),
        target_arrays.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rko_core::mh::Algorithm;
    use rko_core::qlearning::{Provenance, SnapshotState};

    #[test]
    fn omits_the_member_without_exported_tables() {
        assert!(summary_field(&[]).is_empty());
    }

    #[test]
    fn summarizes_uniform_and_collapsed_greedy_policies() {
        let uniform = QTableSnapshot {
            algorithm: Algorithm::Ils,
            provenance: Provenance {
                dimension: 4,
                seed: 1,
                evaluations: 10,
                index: 0,
            },
            states: vec![
                SnapshotState {
                    parameters: vec![0.1],
                    actions: vec![(0, 0.5), (1, 0.1)],
                },
                SnapshotState {
                    parameters: vec![0.2],
                    actions: vec![(0, 0.1), (1, 0.5)],
                },
            ],
        };
        let s = summarize_snapshot(&uniform);
        assert!((s.entropy_norm - 1.0).abs() < 1e-12);
        assert!((s.unique_frac - 1.0).abs() < 1e-12);
        assert!((s.self_frac - 1.0).abs() < 1e-12);
        assert_eq!(s.targets, vec![0, 1]);

        let collapsed = QTableSnapshot {
            states: vec![
                SnapshotState {
                    parameters: vec![0.1],
                    actions: vec![(0, 0.5), (1, 0.1)],
                },
                SnapshotState {
                    parameters: vec![0.2],
                    actions: vec![(0, 0.9), (1, 0.5)],
                },
            ],
            ..uniform
        };
        let c = summarize_snapshot(&collapsed);
        assert!(c.entropy_norm.abs() < 1e-12);
        assert!((c.unique_frac - 0.5).abs() < 1e-12);
        assert!((c.self_frac - 0.5).abs() < 1e-12);
        assert_eq!(c.targets, vec![0, 0]);
    }
}
