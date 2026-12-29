//! Native TSPLIB EUC_2D parser, random-key decoder, objective and independent verifier.
//!
//! Objective:
//! - Load TSPLIB EUC_2D instances, decode random keys into tours via stable ascending key order,
//!   and verify tours independently from raw coordinates.
//!
//! Technical approach:
//! - Precomputes a row-major `u32` rounded Euclidean distance matrix once at parse time.
//! - Decodes keys by sorting `(key, city)` using `f64::total_cmp` with ascending city tie-break.
//! - Verifies tours directly from raw `(x, y)` coordinates without touching the decoder or matrix.
//!
//! Flow (pseudocode):
//! 1. Parse TSPLIB headers (`NAME`, `TYPE`, `DIMENSION`, `EDGE_WEIGHT_TYPE`) and `NODE_COORD_SECTION`.
//! 2. Precompute `d(i, j) = floor(hypot(dx, dy) + 0.5)`.
//! 3. Implement `rko_core::problem::Problem` and an independent `verify_tour` witness checker.
//!
//! Important criteria:
//! - Accepts only `TYPE: TSP` and `EDGE_WEIGHT_TYPE: EUC_2D` with `DIMENSION >= 3`.
//! - Never allocates per evaluation after initial scratch setup.
//!
//! Inputs/Outputs:
//! - Input: TSPLIB file text and random-key vectors in `[0, 1]`.
//! - Output: `TspInstance`, decoded tours, closed-tour lengths and verification results.

use rko_core::problem::Problem;
use std::cell::RefCell;

/// Parsed TSPLIB `EUC_2D` instance with raw coordinates and precomputed distance matrix.
#[derive(Clone, Debug)]
pub struct TspInstance {
    /// Instance name from the `NAME` header.
    pub name: String,
    /// Raw `(x, y)` coordinates in 0-based city order.
    pub coords: Vec<(f64, f64)>,
    /// Row-major rounded Euclidean distance matrix of size `n * n`.
    distances: Vec<u32>,
}

/// Independent verification outcome for a TSP tour claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TspVerification {
    /// Whether the tour is a valid permutation of all cities.
    pub feasible: bool,
    /// Independently recomputed closed-tour length.
    pub length: u64,
}

/// Computes the TSPLIB `EUC_2D` rounded distance between two points.
#[inline]
fn euc_2d(a: (f64, f64), b: (f64, f64)) -> u32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    ((dx * dx + dy * dy).sqrt() + 0.5).floor() as u32
}

/// Parses a TSPLIB `EUC_2D` instance from text.
pub fn parse_tsp(text: &str) -> Result<TspInstance, String> {
    let mut name = String::from("unnamed");
    let mut dimension: Option<usize> = None;
    let mut in_coords = false;
    let mut coords: Vec<(f64, f64)> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line == "EOF" {
            if line == "EOF" {
                break;
            }
            continue;
        }
        if !in_coords {
            if line == "NODE_COORD_SECTION" {
                in_coords = true;
                continue;
            }
            if let Some((key, val)) = line.split_once(':') {
                let key = key.trim();
                let val = val.trim();
                match key {
                    "NAME" => name = val.to_owned(),
                    "TYPE" if val != "TSP" => {
                        return Err(format!("unsupported TSPLIB TYPE '{val}'"));
                    }
                    "EDGE_WEIGHT_TYPE" if val != "EUC_2D" => {
                        return Err(format!("unsupported EDGE_WEIGHT_TYPE '{val}'"));
                    }
                    "DIMENSION" => {
                        let dim = val
                            .parse::<usize>()
                            .map_err(|_| format!("invalid DIMENSION '{val}'"))?;
                        dimension = Some(dim);
                    }
                    _ => {}
                }
            }
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(format!("malformed coordinate row '{line}'"));
        }
        let x = parts[1]
            .parse::<f64>()
            .map_err(|_| format!("invalid x coordinate '{}'", parts[1]))?;
        let y = parts[2]
            .parse::<f64>()
            .map_err(|_| format!("invalid y coordinate '{}'", parts[2]))?;
        if !x.is_finite() || !y.is_finite() {
            return Err("non-finite coordinate in TSPLIB input".to_owned());
        }
        coords.push((x, y));
    }

    let n = dimension.ok_or_else(|| "missing DIMENSION header".to_owned())?;
    if n < 3 {
        return Err(format!("TSP dimension must be at least 3, got {n}"));
    }
    if coords.len() != n {
        return Err(format!("expected {n} coordinates, found {}", coords.len()));
    }
    let mut distances = vec![0_u32; n * n];
    for i in 0..n {
        for j in 0..n {
            distances[i * n + j] = euc_2d(coords[i], coords[j]);
        }
    }
    Ok(TspInstance {
        name,
        coords,
        distances,
    })
}

/// Decodes random keys into a 0-based tour permutation using stable ascending order.
pub fn decode_tour(keys: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
    order
}

/// Independently verifies a 0-based tour permutation directly from raw coordinates.
pub fn verify_tour(instance: &TspInstance, tour: &[usize]) -> TspVerification {
    let n = instance.coords.len();
    if tour.len() != n {
        return TspVerification {
            feasible: false,
            length: u64::MAX,
        };
    }
    let mut seen = vec![false; n];
    for &city in tour {
        if city >= n || seen[city] {
            return TspVerification {
                feasible: false,
                length: u64::MAX,
            };
        }
        seen[city] = true;
    }
    let mut total = 0_u64;
    for idx in 0..n {
        let a = tour[idx];
        let b = tour[(idx + 1) % n];
        total += u64::from(euc_2d(instance.coords[a], instance.coords[b]));
    }
    TspVerification {
        feasible: true,
        length: total,
    }
}

/// `rko-core` problem adapter for TSPLIB `EUC_2D` instances with reusable thread-local scratch.
pub struct TspProblem {
    instance: TspInstance,
}

thread_local! {
    static TSP_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

impl TspProblem {
    /// Wraps a parsed `TspInstance` as an `rko_core::problem::Problem`.
    #[must_use]
    pub fn new(instance: TspInstance) -> Self {
        Self { instance }
    }

    /// Returns the underlying parsed instance.
    #[must_use]
    pub fn instance(&self) -> &TspInstance {
        &self.instance
    }
}

impl Problem for TspProblem {
    fn dimension(&self) -> usize {
        self.instance.coords.len()
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        let n = self.instance.coords.len();
        TSP_SCRATCH.with(|cell| {
            let mut order = cell.borrow_mut();
            order.clear();
            order.extend(0..n);
            order.sort_unstable_by(|&a, &b| keys[a].total_cmp(&keys[b]).then_with(|| a.cmp(&b)));
            let mut total = 0_u64;
            for idx in 0..n {
                let a = order[idx];
                let b = order[(idx + 1) % n];
                total += u64::from(self.instance.distances[a * n + b]);
            }
            total as f64
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_TSP: &str = "\
NAME: tiny4
TYPE: TSP
DIMENSION: 4
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0 0
2 0 10
3 10 10
4 10 0
EOF
";

    #[test]
    fn parses_decodes_and_verifies_square_tour_with_stable_ties() {
        let inst = parse_tsp(TINY_TSP).unwrap();
        assert_eq!(inst.name, "tiny4");
        let problem = TspProblem::new(inst.clone());
        let keys = [0.5, 0.5, 0.5, 0.5];
        let tour = decode_tour(&keys);
        assert_eq!(tour, vec![0, 1, 2, 3]);
        let check = verify_tour(&inst, &tour);
        assert!(check.feasible);
        assert_eq!(check.length, 40);
        assert_eq!(problem.evaluate(&keys), 40.0);
    }

    #[test]
    fn evaluation_matches_independent_verifier_over_many_key_vectors() {
        let text = "DIMENSION: 7\nNODE_COORD_SECTION\n\
                    1 0 0\n2 13 2\n3 7 19\n4 1 8\n5 22 11\n6 4 4\n7 16 17\nEOF\n";
        let inst = parse_tsp(text).unwrap();
        let problem = TspProblem::new(inst.clone());
        let mut state = 1_u64;
        for _ in 0..500 {
            let keys: Vec<f64> = (0..7)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    (state >> 61) as f64 / 8.0
                })
                .collect();
            let check = verify_tour(&inst, &decode_tour(&keys));
            assert!(check.feasible);
            assert_eq!(problem.evaluate(&keys), check.length as f64);
        }
    }

    #[test]
    fn rejects_invalid_tsp_and_duplicate_tours() {
        assert!(parse_tsp("NAME: bad\nTYPE: ATSP\nDIMENSION: 3\n").is_err());
        let inst = parse_tsp(TINY_TSP).unwrap();
        assert!(!verify_tour(&inst, &[0, 0, 1, 2]).feasible);
        assert!(!verify_tour(&inst, &[0, 1, 2]).feasible);
    }
}
