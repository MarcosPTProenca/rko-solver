//! Native QAPLIB parser, random-key decoder, objective and independent verifier.
//!
//! Objective:
//! - Parse QAPLIB `.dat` and enriched `.qap` files, decode random keys into facility permutations
//!   via stable ascending key order, evaluate pairwise flow-times-distance cost, and verify
//!   assignments independently.
//!
//! Technical approach:
//! - Header holds `n` or `n opt best_known`; negative `opt` indicates an unknown optimum (bound).
//! - Followed by exactly `2 * n * n` numbers: row-major flow matrix `A` and distance matrix `B`.
//! - Cost for permutation `order` (facility `order[k]` at location `k`) is
//!   `sum_{k, l} A[order[k], order[l]] * B[k, l]`.
//!
//! Flow (pseudocode):
//! 1. Parse header line and validate `2 * n * n` matrix entries.
//! 2. Decode keys with `f64::total_cmp` and ascending facility tie-break in reusable scratch.
//! 3. Independently verify permutation validity and recompute exact pairwise sum.
//!
//! Important criteria:
//! - Rejects malformed headers, non-positive sizes, and wrong matrix counts before search.
//! - Zero per-evaluation heap allocation in `Problem::evaluate`.
//!
//! Inputs/Outputs:
//! - Input: QAPLIB text and random-key vectors.
//! - Output: `QapInstance`, facility permutations, assignment costs and verification results.

use rko_core::problem::Problem;
use std::cell::RefCell;

/// Parsed QAPLIB instance with optional reference values.
#[derive(Clone, Debug)]
pub struct QapInstance {
    /// Number of facilities and locations (`n`).
    pub size: usize,
    /// Optional proven optimum (`None` when absent or negative bound).
    pub optimum: Option<i64>,
    /// Optional best-known value from the enriched header.
    pub best_known: Option<i64>,
    /// Row-major `n * n` flow matrix.
    pub flow: Vec<f64>,
    /// Row-major `n * n` distance matrix.
    pub distance: Vec<f64>,
}

/// Independent verification outcome for a QAP assignment permutation.
#[derive(Clone, Debug, PartialEq)]
pub struct QapVerification {
    /// Whether the assignment is a valid permutation of `0..size`.
    pub feasible: bool,
    /// Independently recomputed pairwise assignment cost.
    pub cost: f64,
}

/// Parses QAPLIB `.dat` or enriched `.qap` text.
pub fn parse_qap(text: &str) -> Result<QapInstance, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty QAP file".to_owned());
    }
    let (first_line, body) = match trimmed.split_once('\n') {
        Some(pair) => pair,
        None => (trimmed, ""),
    };
    let header: Vec<&str> = first_line.split_whitespace().collect();
    if header.len() != 1 && header.len() != 3 {
        return Err(format!(
            "QAP header must have 1 or 3 tokens, got {}",
            header.len()
        ));
    }
    let size = header[0]
        .parse::<usize>()
        .map_err(|_| format!("invalid QAP size '{}'", header[0]))?;
    if size == 0 {
        return Err("QAP size must be positive".to_owned());
    }
    let (optimum, best_known) = if header.len() == 3 {
        let raw_opt = header[1]
            .parse::<i64>()
            .map_err(|_| format!("invalid QAP optimum '{}'", header[1]))?;
        let bk = header[2]
            .parse::<i64>()
            .map_err(|_| format!("invalid QAP best_known '{}'", header[2]))?;
        ((raw_opt >= 0).then_some(raw_opt), Some(bk))
    } else {
        (None, None)
    };
    let values: Vec<f64> = body
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|_| format!("invalid QAP matrix token '{tok}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let block = size * size;
    if values.len() != 2 * block {
        return Err(format!(
            "QAP needs {} matrix values, found {}",
            2 * block,
            values.len()
        ));
    }
    Ok(QapInstance {
        size,
        optimum,
        best_known,
        flow: values[..block].to_vec(),
        distance: values[block..].to_vec(),
    })
}

/// Decodes random keys into a facility permutation (facility `order[k]` at location `k`).
#[must_use]
pub fn decode_assignment(keys: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
    order
}

/// Independently verifies a facility permutation and recomputes its pairwise QAP cost.
#[must_use]
pub fn verify_assignment(instance: &QapInstance, order: &[usize]) -> QapVerification {
    let n = instance.size;
    if order.len() != n {
        return QapVerification {
            feasible: false,
            cost: f64::INFINITY,
        };
    }
    let mut seen = vec![false; n];
    for &facility in order {
        if facility >= n || seen[facility] {
            return QapVerification {
                feasible: false,
                cost: f64::INFINITY,
            };
        }
        seen[facility] = true;
    }
    let mut total = 0.0_f64;
    for (k, &fk) in order.iter().enumerate() {
        let f_row = fk * n;
        let d_row = k * n;
        for (l, &fl) in order.iter().enumerate() {
            total += instance.flow[f_row + fl] * instance.distance[d_row + l];
        }
    }
    QapVerification {
        feasible: true,
        cost: total,
    }
}

/// `rko-core` problem adapter for QAPLIB instances with reusable thread-local scratch.
pub struct QapProblem {
    instance: QapInstance,
}

thread_local! {
    static QAP_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

impl QapProblem {
    /// Wraps a parsed `QapInstance` as an `rko_core::problem::Problem`.
    #[must_use]
    pub fn new(instance: QapInstance) -> Self {
        Self { instance }
    }

    /// Returns the underlying parsed instance.
    #[must_use]
    pub fn instance(&self) -> &QapInstance {
        &self.instance
    }
}

impl Problem for QapProblem {
    fn dimension(&self) -> usize {
        self.instance.size
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let n = self.instance.size;
        QAP_SCRATCH.with(|cell| {
            let mut order = cell.borrow_mut();
            order.clear();
            order.extend(0..n);
            order.sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
            let mut total = 0.0_f64;
            for (k, &fk) in order.iter().enumerate() {
                let f_row = fk * n;
                let d_row = k * n;
                for (l, &fl) in order.iter().enumerate() {
                    total += self.instance.flow[f_row + fl] * self.instance.distance[d_row + l];
                }
            }
            total
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_QAP: &str = "\
3 -10 12
0 2 1
2 0 3
1 3 0
0 1 2
1 0 1
2 1 0
";

    #[test]
    fn exhaustive_three_facility_qap_matches_independent_verifier() {
        let inst = parse_qap(TINY_QAP).unwrap();
        assert_eq!(inst.size, 3);
        assert_eq!(inst.optimum, None);
        assert_eq!(inst.best_known, Some(12));
        let problem = QapProblem::new(inst.clone());
        let perms = [
            [0.1, 0.2, 0.3],
            [0.1, 0.3, 0.2],
            [0.2, 0.1, 0.3],
            [0.2, 0.3, 0.1],
            [0.3, 0.1, 0.2],
            [0.3, 0.2, 0.1],
        ];
        for keys in perms {
            let order = decode_assignment(&keys);
            let check = verify_assignment(&inst, &order);
            assert!(check.feasible);
            assert_eq!(problem.evaluate(&keys), check.cost);
        }
        assert_eq!(decode_assignment(&[0.5, 0.5, 0.5]), vec![0, 1, 2]);
    }

    #[test]
    fn rejects_malformed_qap_and_non_permutations() {
        assert!(parse_qap("2 10\n0 1 1 0 0 1 1 0").is_err());
        assert!(parse_qap("2\n0 1 1 0").is_err());
        let inst = parse_qap(TINY_QAP).unwrap();
        assert!(!verify_assignment(&inst, &[0, 0, 1]).feasible);
    }
}
