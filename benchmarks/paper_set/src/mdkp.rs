//! Native OR-Library MDKP parser, threshold decoder, penalty objective and independent verifier.
//!
//! Objective:
//! - Parse OR-Library `mknap1`/`mknapcb` multidimensional knapsack files, decode random keys
//!   with threshold `>= 0.5`, evaluate feasibility-first penalized cost, and verify solutions
//!   independently.
//!
//! Technical approach:
//! - OR-Library format: count `K`, followed by `K` instances each with `n m opt`, `n` profits,
//!   `m * n` resource weights, and `m` capacities.
//! - Decoder selects item `i` when `keys[i] >= 0.5`.
//! - Objective minimizes `-profit + penalty * total_excess`, where `penalty = sum(profits) + 1.0`,
//!   guaranteeing every feasible selection strictly beats every infeasible one.
//!
//! Flow (pseudocode):
//! 1. Tokenize whitespace-separated numbers and extract the requested 0-based instance index.
//! 2. Evaluate keys in place with zero heap allocation per call.
//! 3. Independently verify every resource constraint and recompute exact profit.
//!
//! Important criteria:
//! - Zero-header optimum in OR-Library means optimum unknown (`None`), not zero.
//! - Malformed token counts or non-positive dimensions return an error before search.
//!
//! Inputs/Outputs:
//! - Input: OR-Library text, 0-based instance index, and random-key vectors.
//! - Output: `MdkpInstance`, binary selections, profit/feasibility and verification results.

use rko_core::problem::Problem;

/// Parsed OR-Library multidimensional knapsack instance.
#[derive(Clone, Debug)]
pub struct MdkpInstance {
    /// Number of items (`n`).
    pub items: usize,
    /// Number of resource constraints (`m`).
    pub constraints: usize,
    /// Optional known optimum from the file header (`None` when 0 in OR-Library).
    pub optimum: Option<f64>,
    /// Profit of each item (length `items`).
    pub profits: Vec<f64>,
    /// Row-major resource usage matrix of shape `constraints * items`.
    pub weights: Vec<f64>,
    /// Capacity of each constraint (length `constraints`).
    pub capacities: Vec<f64>,
    /// Strict feasibility-first penalty per unit of constraint excess.
    penalty_scale: f64,
}

/// Independent verification outcome for an MDKP binary selection.
#[derive(Clone, Debug, PartialEq)]
pub struct MdkpVerification {
    /// Whether all `m` resource constraints are satisfied.
    pub feasible: bool,
    /// Total profit of selected items.
    pub profit: f64,
    /// Total constraint violation across all resources (`0.0` when feasible).
    pub total_violation: f64,
}

impl MdkpInstance {
    /// Checks a solver's claimed minimization cost against an independent verification.
    ///
    /// A feasible selection must cost `-profit`; an infeasible one must cost
    /// `(sum(positive profits) + 1) * (1 + total_violation) - profit`.
    #[must_use]
    pub fn witnesses_cost(&self, check: &MdkpVerification, claimed: f64) -> bool {
        let expected = if check.feasible {
            -check.profit
        } else {
            let scale = self.profits.iter().map(|v| v.max(0.0)).sum::<f64>() + 1.0;
            scale * (1.0 + check.total_violation) - check.profit
        };
        (claimed - expected).abs() <= 1e-9 * expected.abs().max(1.0)
    }
}

/// Parses all instances from an OR-Library MDKP text file.
pub fn parse_orlib_mdkp(text: &str) -> Result<Vec<MdkpInstance>, String> {
    let tokens: Vec<f64> = text
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|_| format!("invalid token '{tok}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.is_empty() {
        return Err("empty MDKP file".to_owned());
    }
    let count = tokens[0] as usize;
    if count == 0 {
        return Err("MDKP file declares zero instances".to_owned());
    }
    let mut pos = 1_usize;
    let mut instances = Vec::with_capacity(count);
    for idx in 0..count {
        if pos + 3 > tokens.len() {
            return Err(format!("truncated header for MDKP instance {idx}"));
        }
        let n = tokens[pos] as usize;
        let m = tokens[pos + 1] as usize;
        let raw_opt = tokens[pos + 2];
        pos += 3;
        if n == 0 || m == 0 {
            return Err(format!(
                "invalid dimensions ({n}, {m}) in MDKP instance {idx}"
            ));
        }
        let needed = n + m * n + m;
        if pos + needed > tokens.len() {
            return Err(format!("truncated body for MDKP instance {idx}"));
        }
        let profits = tokens[pos..pos + n].to_vec();
        pos += n;
        let weights = tokens[pos..pos + m * n].to_vec();
        pos += m * n;
        let capacities = tokens[pos..pos + m].to_vec();
        pos += m;
        let penalty_scale = profits.iter().map(|v| v.max(0.0)).sum::<f64>() + 1.0;
        let optimum = (raw_opt > 0.0).then_some(raw_opt);
        instances.push(MdkpInstance {
            items: n,
            constraints: m,
            optimum,
            profits,
            weights,
            capacities,
            penalty_scale,
        });
    }
    Ok(instances)
}

/// Decodes random keys into a binary item selection (`keys[i] >= 0.5`).
#[must_use]
pub fn decode_selection(keys: &[f64]) -> Vec<bool> {
    keys.iter().map(|&k| k >= 0.5).collect()
}

/// Independently verifies an MDKP selection against every constraint and recomputes profit.
#[must_use]
pub fn verify_selection(instance: &MdkpInstance, selected: &[bool]) -> MdkpVerification {
    if selected.len() != instance.items {
        return MdkpVerification {
            feasible: false,
            profit: 0.0,
            total_violation: f64::INFINITY,
        };
    }
    let mut profit = 0.0_f64;
    for (i, &chosen) in selected.iter().enumerate() {
        if chosen {
            profit += instance.profits[i];
        }
    }
    let mut total_violation = 0.0_f64;
    for r in 0..instance.constraints {
        let mut used = 0.0_f64;
        let row = &instance.weights[r * instance.items..(r + 1) * instance.items];
        for (i, &chosen) in selected.iter().enumerate() {
            if chosen {
                used += row[i];
            }
        }
        if used > instance.capacities[r] {
            total_violation += used - instance.capacities[r];
        }
    }
    MdkpVerification {
        feasible: total_violation == 0.0,
        profit,
        total_violation,
    }
}

/// `rko-core` problem adapter for OR-Library MDKP instances.
pub struct MdkpProblem {
    instance: MdkpInstance,
}

impl MdkpProblem {
    /// Wraps a parsed `MdkpInstance` as an `rko_core::problem::Problem`.
    #[must_use]
    pub fn new(instance: MdkpInstance) -> Self {
        Self { instance }
    }

    /// Returns the underlying parsed instance.
    #[must_use]
    pub fn instance(&self) -> &MdkpInstance {
        &self.instance
    }
}

impl Problem for MdkpProblem {
    fn dimension(&self) -> usize {
        self.instance.items
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let n = self.instance.items;
        let mut profit = 0.0_f64;
        for (i, &k) in keys.iter().enumerate() {
            if k >= 0.5 {
                profit += self.instance.profits[i];
            }
        }
        let mut excess = 0.0_f64;
        for r in 0..self.instance.constraints {
            let row = &self.instance.weights[r * n..(r + 1) * n];
            let mut used = 0.0_f64;
            for (i, &k) in keys.iter().enumerate() {
                if k >= 0.5 {
                    used += row[i];
                }
            }
            if used > self.instance.capacities[r] {
                excess += used - self.instance.capacities[r];
            }
        }
        if excess == 0.0 {
            -profit
        } else {
            self.instance.penalty_scale * (1.0 + excess) - profit
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_MDKP: &str = "\
1
4 2 0
10 20 30 40
2 4 6 8
3 1 5 4
10 8
";

    #[test]
    fn exhaustive_four_item_mdkp_matches_verifier_and_feasibility_first() {
        let list = parse_orlib_mdkp(TINY_MDKP).unwrap();
        assert_eq!(list.len(), 1);
        let inst = &list[0];
        assert_eq!(inst.optimum, None);
        let problem = MdkpProblem::new(inst.clone());
        let mut best_feasible_profit = 0.0_f64;
        let mut worst_feasible_cost = f64::NEG_INFINITY;
        let mut best_infeasible_cost = f64::INFINITY;
        for mask in 0_u8..16 {
            let keys: Vec<f64> = (0..4)
                .map(|i| if (mask >> i) & 1 == 1 { 0.8 } else { 0.2 })
                .collect();
            let sel = decode_selection(&keys);
            let check = verify_selection(inst, &sel);
            let cost = problem.evaluate(&keys);
            if check.feasible {
                assert_eq!(cost, -check.profit);
                best_feasible_profit = best_feasible_profit.max(check.profit);
                worst_feasible_cost = worst_feasible_cost.max(cost);
            } else {
                best_infeasible_cost = best_infeasible_cost.min(cost);
            }
        }
        assert_eq!(best_feasible_profit, 50.0);
        assert!(worst_feasible_cost < best_infeasible_cost);
    }

    #[test]
    fn witness_compares_costs_for_feasible_and_infeasible_selections() {
        let inst = parse_orlib_mdkp(TINY_MDKP).unwrap().remove(0);
        let problem = MdkpProblem::new(inst.clone());
        for keys in [[0.2, 0.2, 0.2, 0.2], [0.8, 0.8, 0.8, 0.8]] {
            let check = verify_selection(&inst, &decode_selection(&keys));
            let cost = problem.evaluate(&keys);
            assert!(inst.witnesses_cost(&check, cost));
            assert!(!inst.witnesses_cost(&check, cost + 1.0));
            assert!(!inst.witnesses_cost(&check, -check.profit - 1.0));
        }
        let all = verify_selection(&inst, &[true; 4]);
        assert!(!all.feasible);
    }

    #[test]
    fn rejects_malformed_mdkp_text() {
        assert!(parse_orlib_mdkp("").is_err());
        assert!(parse_orlib_mdkp("1 4 2 0 10 20").is_err());
    }
}
