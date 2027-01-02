//! Parameter-domain predicates of the algorithms whose domain is a few joint comparisons.
//!
//! Objective:
//! - State the documented domain of each parameter vector next to the others, so the
//!   `Algorithm` registry only maps an algorithm to its predicate.
//!
//! Technical approach:
//! - One predicate per algorithm over the axis order of its vector; shared helpers test closed
//!   unit intervals and the split of a BRKGA population.
//! - Algorithms with a larger domain keep their own `values_ok`.
//!
//! Flow (pseudocode):
//! 1. The caller has checked length and finiteness of `values`.
//! 2. Return whether every constraint of the algorithm holds.
//!
//! Important criteria:
//! - Boundary values are accepted: intensities may equal `0` or `1`, and `beta_min == beta_max`
//!   is a valid degenerate interval.
//!
//! Inputs/Outputs:
//! - Input: an offline or online parameter slice of an accepted length.
//! - Output: `true` when the vector satisfies the domain.

/// Tests whether every value lies in the closed unit interval.
fn all_unit(values: &[f64]) -> bool {
    values.iter().all(|value| (0.0..=1.0).contains(value))
}

/// Accepts any vector, for algorithms without parameters.
pub(super) fn unconstrained(_values: &[f64]) -> bool {
    true
}

/// Checks the simulated-annealing vector `[sa_max, t0, alpha, beta_min, beta_max]`.
pub(super) fn annealing(values: &[f64]) -> bool {
    values[0] >= 1.0
        && values[1] > 0.0
        && values[2] > 0.0
        && values[2] < 1.0
        && intensity_range(&values[3..])
}

/// Checks the ordered unit-interval intensities `[beta_min, beta_max]` of ILS.
pub(super) fn intensity_range(values: &[f64]) -> bool {
    all_unit(&values[..2]) && values[0] <= values[1]
}

/// Checks the VNS vector `[k_max, beta_min]`.
pub(super) fn variable_neighborhood(values: &[f64]) -> bool {
    values[0] >= 1.0 && values[1] >= 0.0
}

/// Checks `[p, pe, pm, rhoe]` of BRKGA, which needs at least one mutant so that every
/// generation draws a fresh uniform chromosome.
pub(super) fn brkga(values: &[f64]) -> bool {
    let mutants = (values[0] * values[2]).floor();
    mutants >= 1.0 && population_split(values, mutants)
}

/// Checks `[p, pe, pm, rhoe]` and the optional `sigma` of BRKGA-CS.
pub(super) fn brkga_cs(values: &[f64]) -> bool {
    population_split(values, 0.0)
}

/// Checks that rates are unit values and that elites and mutants leave room for offspring.
fn population_split(values: &[f64], mutants: f64) -> bool {
    let population = values[0];
    let elite = (population * values[1]).floor().max(1.0);
    population >= 2.0 && all_unit(&values[1..]) && elite + mutants < population
}

/// Checks the PSO vector `[p, c1, c2, w]`.
pub(super) fn swarm(values: &[f64]) -> bool {
    values[0] >= 1.0 && values[1..].iter().all(|value| *value >= 0.0)
}

/// Checks the GA vector `[size_pop, prob_cros, prob_mut]`; a tournament needs three rivals.
pub(super) fn genetic(values: &[f64]) -> bool {
    values[0] >= 3.0 && all_unit(&values[1..])
}

/// Checks the GRASP grid steps `[start, end]`, preceded online by the RCL threshold `alpha`.
pub(super) fn grasp(values: &[f64]) -> bool {
    let (alpha, steps) = values.split_at(values.len() - 2);
    steps[1] > 0.0 && steps[1] <= steps[0] && all_unit(alpha)
}
