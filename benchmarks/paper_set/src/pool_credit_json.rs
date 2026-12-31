//! JSON formatting and trajectory-integrity checks for `rko_core::pool_credit::CreditReport`.
//!
//! Objective:
//! - Emit compact, machine-readable JSON for `PortfolioResult::pool_credit` when `--pool-credit on`
//!   is enabled in `rko-paper-set`, including exact trajectory-reconstruction checks.
//!
//! Technical approach:
//! - Formats an optional JSON object fragment (`,"pool_credit":{...}`) when a `CreditReport` is
//!   present, and an empty string when disabled so legacy stdout schemas remain unchanged.
//! - Audits every retained `BestEvent` in `report.trajectory` for strict descent, consecutive
//!   chaining, gain conservation, and agreement with `final_best`.
//!
//! Flow (pseudocode):
//! 1. Return an empty string when `report` is `None`.
//! 2. Audit `report.trajectory` and `report.workers` for monotonicity, chaining, and gain/share sums.
//! 3. Format the summary metrics and per-worker rows as a JSON fragment.
//!
//! Important criteria:
//! - Zero external crates beyond `rko-core` and `std`.
//! - Never panics on empty, non-improving, or truncated (`trajectory_dropped > 0`) ledgers.
//!
//! Inputs/Outputs:
//! - Input: `Option<&CreditReport>` and the portfolio's `best_cost`.
//! - Output: JSON field fragment string appended inside `rko-paper-set` stdout JSON.

use rko_core::pool_credit::{BestEvent, CreditReport, WorkerCredit};
use std::cmp::Ordering;

/// Integrity summary computed from one `CreditReport`.
struct AuditSummary {
    strict_descent: bool,
    chained: bool,
    endpoints_match: bool,
    gain_conserved: bool,
    final_matches_best: bool,
    gain_sum: f64,
    share_sum: f64,
}

/// Formats an optional finite float as a JSON number or `null`.
fn opt_f64_json(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_owned(), |v| format!("{v}"))
}

/// Checks whether consecutive trajectory events strictly decrease and chain cleanly.
fn audit_trajectory(events: &[BestEvent], initial_best: Option<f64>) -> (bool, bool) {
    let mut strict = true;
    let mut chained = true;
    let mut expected_prior = initial_best;
    for event in events {
        if event.new_best.partial_cmp(&event.prior_best) != Some(Ordering::Less) {
            strict = false;
        }
        if let Some(prev) = expected_prior
            && (event.prior_best - prev).abs() > 1e-12
        {
            chained = false;
        }
        expected_prior = Some(event.new_best);
    }
    (strict, chained)
}

/// Audits trajectory reconstruction, gain conservation, and best-cost agreement.
fn audit_report(report: &CreditReport, best_cost: f64) -> AuditSummary {
    let (strict_descent, chained) = audit_trajectory(&report.trajectory, report.initial_best);
    let gain_sum: f64 = report.workers.iter().map(|w| w.gain).sum();
    let share_sum: f64 = report.workers.iter().map(|w| w.share).sum();
    let total_drop = match (report.initial_best, report.final_best) {
        (Some(init), Some(fin)) => init - fin,
        _ => 0.0,
    };
    let tol = 1e-9_f64.max(1e-9 * total_drop.abs());
    let gain_conserved = (gain_sum - total_drop).abs() <= tol;
    let endpoints_match = if report.trajectory_dropped > 0 {
        true
    } else if let Some(last) = report.trajectory.last() {
        report
            .final_best
            .is_some_and(|fin| (last.new_best - fin).abs() <= 1e-12)
    } else {
        match (report.initial_best, report.final_best) {
            (Some(init), Some(fin)) => (init - fin).abs() <= 1e-12,
            (None, None) => true,
            _ => false,
        }
    };
    let final_matches_best = report
        .final_best
        .is_some_and(|fin| (fin - best_cost).abs() <= 1e-9_f64.max(1e-9 * best_cost.abs()));
    AuditSummary {
        strict_descent,
        chained,
        endpoints_match,
        gain_conserved,
        final_matches_best,
        gain_sum,
        share_sum,
    }
}

/// Serializes one `WorkerCredit` row as a JSON object.
fn worker_json(worker: &WorkerCredit) -> String {
    format!(
        "{{\"worker\":{},\"algorithm\":\"{}\",\"admitted\":{},\"best_updates\":{},\"gain\":{},\"share\":{}}}",
        worker.worker,
        worker.algorithm,
        worker.admitted,
        worker.best_updates,
        worker.gain,
        worker.share
    )
}

/// Serializes an optional `CreditReport` into a JSON field fragment for `rko-paper-set`.
///
/// # Arguments
///
/// * `report` - Optional per-worker credit report from `PortfolioResult`.
/// * `best_cost` - Final portfolio `best_cost` used to verify incumbent reconstruction.
///
/// # Returns
///
/// `,"pool_credit":{...}` when `report` is `Some`, or an empty string when `None`.
pub fn pool_credit_field(report: Option<&CreditReport>, best_cost: f64) -> String {
    let Some(report) = report else {
        return String::new();
    };
    let audit = audit_report(report, best_cost);
    let workers: Vec<String> = report.workers.iter().map(worker_json).collect();
    format!(
        ",\"pool_credit\":{{\"initial_best\":{},\"final_best\":{},\"trajectory_len\":{},\"trajectory_dropped\":{},\"strict_descent\":{},\"chained\":{},\"endpoints_match\":{},\"gain_conserved\":{},\"final_matches_best\":{},\"gain_sum\":{},\"share_sum\":{},\"workers\":[{}]}}",
        opt_f64_json(report.initial_best),
        opt_f64_json(report.final_best),
        report.trajectory.len(),
        report.trajectory_dropped,
        audit.strict_descent,
        audit.chained,
        audit.endpoints_match,
        audit.gain_conserved,
        audit.final_matches_best,
        audit.gain_sum,
        audit.share_sum,
        workers.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::pool_credit_field;
    use rko_core::pool_credit::{PoolCreditLedger, PublicationStamp};

    #[test]
    fn emits_empty_fragment_when_disabled() {
        assert_eq!(pool_credit_field(None, 42.0), "");
    }

    #[test]
    fn audits_and_serializes_valid_credit_report() {
        let mut ledger = PoolCreditLedger::new(&["BRKGA", "SA"], Some(100.0));
        ledger.record(
            0,
            90.0,
            PublicationStamp {
                evaluations: 10,
                elapsed: 0.01,
            },
        );
        ledger.record(
            1,
            75.0,
            PublicationStamp {
                evaluations: 20,
                elapsed: 0.02,
            },
        );
        let report = ledger.report();
        let json = pool_credit_field(Some(&report), 75.0);
        assert!(json.starts_with(",\"pool_credit\":{"));
        assert!(json.contains("\"strict_descent\":true"));
        assert!(json.contains("\"chained\":true"));
        assert!(json.contains("\"endpoints_match\":true"));
        assert!(json.contains("\"gain_conserved\":true"));
        assert!(json.contains("\"final_matches_best\":true"));
        assert!(json.contains("\"algorithm\":\"BRKGA\""));
        assert!(json.contains("\"algorithm\":\"SA\""));
    }
}
