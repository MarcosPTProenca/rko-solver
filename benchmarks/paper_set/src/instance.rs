//! One loaded paper-set instance of any family, with its witness check and data fingerprint.
//!
//! Objective:
//! - Give `solve` and `verify` the same view of an instance, so a second binary can re-score the
//!   keys of a solve and confirm it read the same data.
//!
//! Technical approach:
//! - Wraps the three family adapters; the witness decodes the keys and recomputes the objective
//!   with the family's independent verifier.
//! - Fingerprints the parsed numbers that define the instance (FNV-1a, 64 bits), not the file
//!   bytes, so two parsers that read different data disagree. Header references are excluded.
//!
//! Flow (pseudocode):
//! 1. Parse the file text for the requested family and index.
//! 2. Expose the problem to the engine.
//! 3. Judge a key vector against its claimed cost.
//!
//! Important criteria:
//! - `verified` means the claimed minimization cost matches the independent recomputation.
//!
//! Inputs/Outputs:
//! - Input: family, instance text, index, random keys and claimed cost.
//! - Output: `Instance` and `Judgement`.

use crate::{mdkp, qap, tsp};
use rko_core::problem::Problem;

/// A parsed instance of one family.
pub enum Instance {
    /// TSPLIB `EUC_2D` tour.
    Tsp(tsp::TspProblem),
    /// OR-Library multidimensional knapsack.
    Mdkp(mdkp::MdkpProblem, usize),
    /// QAPLIB assignment.
    Qap(qap::QapProblem),
}

/// Independent outcome for one key vector.
pub struct Judgement {
    /// Tour length, profit or assignment cost of the decoded keys.
    pub objective: f64,
    /// Whether the decoded solution satisfies every constraint.
    pub feasible: bool,
    /// Whether the claimed cost matches the recomputation.
    pub verified: bool,
}

impl Instance {
    /// Parses `text` as an instance of `family`; `index` selects one of a multi-instance file.
    pub fn load(family: &str, text: &str, index: usize) -> Result<Self, String> {
        match family {
            "tsp" => Ok(Self::Tsp(tsp::TspProblem::new(tsp::parse_tsp(text)?))),
            "mdkp" => {
                let all = mdkp::parse_orlib_mdkp(text)?;
                let inst = all
                    .get(index)
                    .cloned()
                    .ok_or_else(|| format!("MDKP index {index} out of range ({})", all.len()))?;
                Ok(Self::Mdkp(mdkp::MdkpProblem::new(inst), index))
            }
            "qap" => Ok(Self::Qap(qap::QapProblem::new(qap::parse_qap(text)?))),
            other => Err(format!(
                "unknown --family '{other}'; expected 'tsp', 'mdkp' or 'qap'"
            )),
        }
    }

    /// The problem handed to the engine.
    pub fn problem(&self) -> &dyn Problem {
        match self {
            Self::Tsp(problem) => problem,
            Self::Mdkp(problem, _) => problem,
            Self::Qap(problem) => problem,
        }
    }

    /// Family identifier.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Tsp(_) => "tsp",
            Self::Mdkp(..) => "mdkp",
            Self::Qap(_) => "qap",
        }
    }

    /// Readable instance name.
    pub fn name(&self) -> String {
        match self {
            Self::Tsp(problem) => problem.instance().name.clone(),
            Self::Mdkp(_, index) => format!("index:{index}"),
            Self::Qap(problem) => format!("size:{}", problem.instance().size),
        }
    }

    /// Reference value carried by the instance file, when it has one.
    pub fn reference(&self) -> Option<f64> {
        match self {
            Self::Tsp(_) => None,
            Self::Mdkp(problem, _) => problem.instance().optimum,
            Self::Qap(problem) => {
                let inst = problem.instance();
                inst.optimum.or(inst.best_known).map(|v| v as f64)
            }
        }
    }

    /// 64-bit FNV-1a hash of every number that defines the instance.
    pub fn fingerprint(&self) -> u64 {
        let (tag, numbers): (u64, Vec<f64>) = match self {
            Self::Tsp(problem) => {
                let coords = &problem.instance().coords;
                (1, coords.iter().flat_map(|&(x, y)| [x, y]).collect())
            }
            Self::Mdkp(problem, _) => {
                let inst = problem.instance();
                let parts = [&inst.profits, &inst.weights, &inst.capacities];
                (2, parts.into_iter().flatten().copied().collect())
            }
            Self::Qap(problem) => {
                let inst = problem.instance();
                (3, inst.flow.iter().chain(&inst.distance).copied().collect())
            }
        };
        std::iter::once(tag)
            .chain(numbers.into_iter().map(f64::to_bits))
            .flat_map(u64::to_le_bytes)
            .fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
            })
    }

    /// Decodes `keys` and checks `claimed` against an independent recomputation.
    pub fn judge(&self, keys: &[f64], claimed: f64) -> Judgement {
        match self {
            Self::Tsp(problem) => {
                let check = tsp::verify_tour(problem.instance(), &tsp::decode_tour(keys));
                let objective = check.length as f64;
                Judgement {
                    objective,
                    feasible: check.feasible,
                    verified: check.feasible && objective == claimed,
                }
            }
            Self::Mdkp(problem, _) => {
                let selected = mdkp::decode_selection(keys);
                let check = mdkp::verify_selection(problem.instance(), &selected);
                Judgement {
                    objective: check.profit,
                    feasible: check.feasible,
                    verified: problem.instance().witnesses_cost(&check, claimed),
                }
            }
            Self::Qap(problem) => {
                let order = qap::decode_assignment(keys);
                let check = qap::verify_assignment(problem.instance(), &order);
                Judgement {
                    objective: check.cost,
                    feasible: check.feasible,
                    verified: check.feasible && (check.cost - claimed).abs() <= 1e-9,
                }
            }
        }
    }
}
