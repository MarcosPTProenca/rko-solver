//! Variation and elitism of the genetic algorithm generation policies.
//!
//! Objective:
//! - Turn selected parents into offspring and keep elite individuals under the chosen policy.
//!
//! Technical approach:
//! - Uniform crossover per pair; `Legacy` mutates inline only inside crossed pairs, `V3` mutates
//!   every offspring afterwards.
//! - `Individuals` keeps flat keys, costs and the modified slots of one generation aligned.
//!
//! Flow (pseudocode):
//! 1. For each pair, cross with the crossover probability.
//! 2. Under `V3`, mutate each offspring of the pair, including an unpaired one.
//! 3. Record the slots that crossed or mutated.
//!
//! Important criteria:
//! - `Legacy` draws random numbers in the same order as before the policy existed.
//!
//! Inputs/Outputs:
//! - Input: selected `Individuals`, crossover and mutation probabilities and an `Rng`.
//! - Output: offspring keys and the slots that need scoring.

use crate::rng::Rng;

/// Generation policy of the genetic algorithm.
///
/// Responsibilities:
/// - Vary the selected parents and record which offspring slots need scoring.
/// - Under `V3`, keep the cheapest individuals on shrink and restore the previous elite.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GaGeneration {
    /// Mutate only crossed pairs; no elitism.
    #[default]
    Legacy,
    /// Experimental RKO 3.0 mutation of every offspring with elitism.
    V3,
}

impl std::str::FromStr for GaGeneration {
    type Err = String;

    /// Parses `legacy` or `v3`, returning an error naming any other value.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "legacy" => Ok(Self::Legacy),
            "v3" => Ok(Self::V3),
            other => Err(format!("unknown ga_generation: {other}")),
        }
    }
}

impl GaGeneration {
    /// Turns a copy of the selected parents into offspring and records the modified slots.
    ///
    /// # Arguments
    ///
    /// * `selected` - Selected parents.
    /// * `offspring` - Copy of `selected`, varied in place.
    /// * `rates` - Crossover probability per pair and mutation probability per gene.
    /// * `rng` - Private random stream of the search.
    pub(super) fn vary(
        self,
        selected: &Individuals,
        offspring: &mut Individuals,
        rates: (f64, f64),
        rng: &mut Rng,
    ) {
        let (crossover, mutation) = rates;
        let size = selected.costs.len();
        let n = selected.keys.len() / size;
        let inline = (self == Self::Legacy).then_some(mutation);
        let separate = (self == Self::V3).then_some(mutation);
        offspring.modified.clear();
        for pair in (0..size).step_by(2) {
            let paired = pair + 1 < size;
            let crossed = paired && rng.f64() < crossover;
            if crossed {
                let span = pair * n..(pair + 2) * n;
                Self::cross(
                    &selected.keys[span.clone()],
                    &mut offspring.keys[span],
                    inline,
                    rng,
                );
            }
            for slot in pair..size.min(pair + 2) {
                let child = &mut offspring.keys[slot * n..(slot + 1) * n];
                let mutated = separate.is_some_and(|rate| Self::mutate(child, rate, rng));
                if crossed || mutated {
                    offspring.modified.push(slot);
                }
            }
        }
    }

    /// Exchanges genes of one pair uniformly, optionally mutating each child gene inline.
    ///
    /// # Arguments
    ///
    /// * `parents` - Keys of the two parents, back to back.
    /// * `children` - Keys of the two children, initially equal to `parents`.
    /// * `inline` - Legacy per-gene mutation probability, or `None` to leave mutation to `mutate`.
    /// * `rng` - Private random stream of the search.
    fn cross(parents: &[f64], children: &mut [f64], inline: Option<f64>, rng: &mut Rng) {
        let n = parents.len() / 2;
        let (parent_a, parent_b) = parents.split_at(n);
        let (first, second) = children.split_at_mut(n);
        for gene in 0..n {
            if rng.f64() < 0.5 {
                first[gene] = parent_b[gene];
            }
            if rng.f64() < 0.5 {
                second[gene] = parent_a[gene];
            }
            let Some(mutation) = inline else {
                continue;
            };
            if rng.f64() <= mutation {
                first[gene] = rng.f64();
            }
            if rng.f64() <= mutation {
                second[gene] = rng.f64();
            }
        }
    }

    /// Redraws each gene with probability strictly below `mutation`.
    ///
    /// # Arguments
    ///
    /// * `child` - Keys of one offspring.
    /// * `mutation` - Per-gene redraw probability.
    /// * `rng` - Private random stream of the search.
    ///
    /// # Returns
    ///
    /// `true` when at least one gene was redrawn.
    fn mutate(child: &mut [f64], mutation: f64, rng: &mut Rng) -> bool {
        let mut changed = false;
        for gene in child {
            if rng.f64() < mutation {
                *gene = rng.f64();
                changed = true;
            }
        }
        changed
    }
}

/// Returns the slot with the lowest cost, the first one on ties, or `None` without slots.
///
/// # Arguments
///
/// * `slots` - Candidate slots in ascending order.
/// * `costs` - Cost of every slot of the generation.
///
/// # Returns
///
/// The cheapest candidate slot, or `None` when `slots` is empty.
pub(super) fn cheapest_slot(
    slots: impl IntoIterator<Item = usize>,
    costs: &[f64],
) -> Option<usize> {
    slots
        .into_iter()
        .min_by(|&left, &right| costs[left].total_cmp(&costs[right]))
}

/// One generation's individuals: flat keys with `n` genes per slot and one cost per slot.
///
/// Responsibilities:
/// - Keep keys and costs aligned through shrinking and elitism.
///
/// Attributes:
///     keys (Vec<f64>): Flat keys of every slot.
///     costs (Vec<f64>): Cost of every slot.
///     modified (Vec<usize>): Ascending slots changed by the last variation.
#[derive(Default)]
pub(super) struct Individuals {
    pub(super) keys: Vec<f64>,
    pub(super) costs: Vec<f64>,
    pub(super) modified: Vec<usize>,
}

impl Individuals {
    /// Drops the most expensive individuals, keeping the cheapest `size` in cost order.
    ///
    /// # Arguments
    ///
    /// * `size` - Number of individuals to keep, smaller than the current size.
    pub(super) fn keep_cheapest(&mut self, size: usize) {
        let n = self.keys.len() / self.costs.len();
        let mut order: Vec<usize> = (0..self.costs.len()).collect();
        order.sort_by(|&left, &right| self.costs[left].total_cmp(&self.costs[right]));
        order.truncate(size);
        self.keys = order
            .iter()
            .flat_map(|&slot| self.keys[slot * n..(slot + 1) * n].iter().copied())
            .collect();
        self.costs = order.iter().map(|&slot| self.costs[slot]).collect();
    }

    /// Copies the cheapest individual of `previous` over the worst one here when strictly cheaper.
    ///
    /// # Arguments
    ///
    /// * `previous` - Population the offspring were bred from.
    pub(super) fn keep_elite(&mut self, previous: &Self) {
        let n = self.keys.len() / self.costs.len();
        let Some(elite) = cheapest_slot(0..previous.costs.len(), &previous.costs) else {
            return;
        };
        let mut worst = 0;
        for slot in 1..self.costs.len() {
            if self.costs[slot].total_cmp(&self.costs[worst]).is_gt() {
                worst = slot;
            }
        }
        if previous.costs[elite] < self.costs[worst] {
            self.keys[worst * n..(worst + 1) * n]
                .copy_from_slice(&previous.keys[elite * n..(elite + 1) * n]);
            self.costs[worst] = previous.costs[elite];
        }
    }
}
