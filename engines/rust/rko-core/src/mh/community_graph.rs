//! Correlation graph and label propagation shared by the BRKGA-CS community schedules.
//!
//! Objective:
//! - Group elite chromosomes into correlation communities for both the legacy BRKGA-CS
//!   schedule and the opt-in RKO 3.0 `v3` schedule.
//!
//! Technical approach:
//! - Pearson correlation of every pair of correlatable chromosomes (non-constant, finite
//!   correlation) is tested against the edge predicate of the selected `CommunityRule`
//!   (`|r| >= sigma` under `Legacy`, signed `r > sigma` under `V3`).
//! - Weighted label propagation visits nodes in a random order per pass, moving each node to the
//!   label with the largest incident weight, and stops when a pass moves nothing or after the
//!   pass limit. Communities are returned in order of their first member.
//!
//! Flow (pseudocode):
//! 1. For each pair of correlatable chromosomes, add the weighted edge when the rule admits it.
//! 2. Repeat up to `passes` times: shuffle nodes, relabel each to its heaviest neighbor label.
//! 3. Group nodes by final label, members ascending, groups ordered by first member.
//!
//! Important criteria:
//! - Constant chromosomes and undefined correlations contribute no edge.
//! - Only the rule's edge predicate differs between schedules; the machinery is shared.
//!
//! Inputs/Outputs:
//! - Input: a `Population`, the node slots, a `CommunityRule`, `sigma`, a pass limit and `Rng`.
//! - Output: community member lists as node indices.

use super::brkga_cs_community::CommunityRule;
use super::population::Population;
use crate::rng::Rng;

/// Pearson correlation of two key vectors of equal length.
///
/// # Arguments
///
/// * `left` - First key vector.
/// * `right` - Second key vector of the same length.
///
/// # Returns
///
/// `Some(r)` when both vectors have positive variance and `r` is finite, otherwise `None`.
fn pearson(left: &[f64], right: &[f64]) -> Option<f64> {
    let count = left.len() as f64;
    let mean_left = left.iter().sum::<f64>() / count;
    let mean_right = right.iter().sum::<f64>() / count;
    let (mut covariance, mut variance_left, mut variance_right) = (0.0, 0.0, 0.0);
    for (&a, &b) in left.iter().zip(right) {
        let (da, db) = (a - mean_left, b - mean_right);
        covariance += da * db;
        variance_left += da * da;
        variance_right += db * db;
    }
    let denominator = (variance_left * variance_right).sqrt();
    let value = covariance / denominator;
    value.is_finite().then_some(value)
}

/// Builds the weighted correlation graph over the chromosomes in `slots`.
///
/// # Arguments
///
/// * `population` - Population holding the chromosomes.
/// * `slots` - Slots of the nodes; node `i` is the chromosome in `slots[i]`.
/// * `rule` - Community schedule whose edge predicate and weight are applied.
/// * `sigma` - Correlation threshold of the edge predicate.
///
/// # Returns
///
/// Adjacency lists of `(neighbor, weight)`; constant chromosomes have no edges.
fn correlation_graph(
    population: &Population,
    slots: &[usize],
    rule: CommunityRule,
    sigma: f64,
) -> Vec<Vec<(usize, f64)>> {
    let correlatable: Vec<bool> = slots
        .iter()
        .map(|&slot| {
            let keys = population.slot(slot);
            keys.len() > 1 && keys.iter().any(|&value| value != keys[0])
        })
        .collect();
    let mut adjacency: Vec<Vec<(usize, f64)>> = vec![Vec::new(); slots.len()];
    for i in 0..slots.len() {
        for j in i + 1..slots.len() {
            if !correlatable[i] || !correlatable[j] {
                continue;
            }
            if let Some(weight) = pair_weight(population, slots[i], slots[j], rule, sigma) {
                adjacency[i].push((j, weight));
                adjacency[j].push((i, weight));
            }
        }
    }
    adjacency
}

/// Edge weight of one chromosome pair under the selected community rule.
///
/// # Arguments
///
/// * `population` - Population owning both chromosomes.
/// * `left` - Slot of the first chromosome.
/// * `right` - Slot of the second chromosome.
/// * `rule` - Community rule whose edge predicate decides the pair.
/// * `sigma` - Correlation threshold of the edge predicate.
///
/// # Returns
///
/// `Some(weight)` when the pearson correlation is defined and the rule admits the edge,
/// otherwise `None`.
fn pair_weight(
    population: &Population,
    left: usize,
    right: usize,
    rule: CommunityRule,
    sigma: f64,
) -> Option<f64> {
    let correlation = pearson(population.slot(left), population.slot(right))?;
    rule.edge_weight(correlation, sigma)
}

/// Returns the label with the largest total edge weight among `neighbors`, the first one met on
/// ties.
///
/// # Arguments
///
/// * `neighbors` - Non-empty weighted adjacency list of one node.
/// * `labels` - Current label of every node.
fn heaviest_label(neighbors: &[(usize, f64)], labels: &[usize]) -> usize {
    let mut weights: Vec<(usize, f64)> = Vec::new();
    for &(neighbor, weight) in neighbors {
        let label = labels[neighbor];
        match weights.iter_mut().find(|entry| entry.0 == label) {
            Some(entry) => entry.1 += weight,
            None => weights.push((label, weight)),
        }
    }
    let mut best = weights[0];
    for &entry in &weights[1..] {
        if entry.1 > best.1 {
            best = entry;
        }
    }
    best.0
}

/// Label propagation over a weighted graph, visiting nodes in a random order each pass.
///
/// # Arguments
///
/// * `adjacency` - Weighted adjacency lists of the graph.
/// * `rng` - Random stream shuffling the visiting order.
/// * `passes` - Maximum number of passes; the loop also stops when a pass moves no node.
///
/// # Returns
///
/// The community label of every node.
fn label_propagation(adjacency: &[Vec<(usize, f64)>], rng: &mut Rng, passes: usize) -> Vec<usize> {
    let nodes = adjacency.len();
    let mut labels: Vec<usize> = (0..nodes).collect();
    let mut order: Vec<usize> = (0..nodes).collect();
    for _ in 0..passes {
        order.clear();
        order.extend(0..nodes);
        rng.shuffle(&mut order);
        let mut moved = false;
        for &node in &order {
            if adjacency[node].is_empty() {
                continue;
            }
            let label = heaviest_label(&adjacency[node], &labels);
            if label != labels[node] {
                labels[node] = label;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    labels
}

/// Communities of the chromosomes in `slots`, as node indices into `slots`.
///
/// # Arguments
///
/// * `population` - Population holding the chromosomes.
/// * `slots` - Slots of the nodes, in the order their indices are reported.
/// * `rule` - Community schedule selecting the edge predicate.
/// * `sigma` - Correlation threshold of the edge predicate.
/// * `passes` - Label propagation pass limit.
/// * `rng` - Random stream used by label propagation.
///
/// # Returns
///
/// One vector per community, members ascending, communities ordered by their first member.
pub(super) fn communities(
    population: &Population,
    slots: &[usize],
    rule: CommunityRule,
    sigma: f64,
    passes: usize,
    rng: &mut Rng,
) -> Vec<Vec<usize>> {
    let adjacency = correlation_graph(population, slots, rule, sigma);
    let labels = label_propagation(&adjacency, rng, passes);
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (index, &label) in labels.iter().enumerate() {
        match groups.iter_mut().find(|entry| entry.0 == label) {
            Some(entry) => entry.1.push(index),
            None => groups.push((label, vec![index])),
        }
    }
    groups.into_iter().map(|(_, members)| members).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pearson_detects_perfect_and_undefined_correlation() {
        let left = [0.1, 0.2, 0.3, 0.4];
        assert!((pearson(&left, &[0.2, 0.4, 0.6, 0.8]).unwrap() - 1.0).abs() < 1e-12);
        assert!((pearson(&left, &[0.8, 0.6, 0.4, 0.2]).unwrap() + 1.0).abs() < 1e-12);
        assert!(pearson(&left, &[0.5; 4]).is_none());
    }

    #[test]
    fn label_propagation_merges_connected_components() {
        let mut rng = Rng::new(1);
        let adjacency = vec![
            vec![(1, 1.0)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(1, 1.0)],
            vec![(4, 1.0)],
            vec![(3, 1.0)],
            Vec::new(),
        ];
        let labels = label_propagation(&adjacency, &mut rng, 60);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[1], labels[2]);
        assert_eq!(labels[3], labels[4]);
        assert_ne!(labels[0], labels[3]);
        assert_eq!(labels[5], 5);
    }
}
