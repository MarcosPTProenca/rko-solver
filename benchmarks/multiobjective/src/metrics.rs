//! Quality indicators against a complete reference front.
//!
//! Objective:
//! - Score an approximate front with hypervolume ratio, IGD+ and exact coverage.
//!
//! Technical approach:
//! - Each objective is normalized by the ideal and nadir of the reference front; the
//!   hypervolume reference point lies `MARGIN` below the nadir.
//!
//! Flow (pseudocode):
//! 1. Normalize both fronts.
//! 2. Sweep the sorted points for the hypervolume and divide by that of the reference.
//! 3. Average the dominance-aware distance from each reference point to the approximation.
//!
//! Important criteria:
//! - Normalization uses only the reference front, identically for every arm.
//! - Points at or below the hypervolume reference point contribute nothing.
//!
//! Inputs/Outputs:
//! - Input: reference and approximate fronts sorted by ascending first objective.
//! - Output: `Indicators`.

use crate::instance::Objectives;

/// Distance of the hypervolume reference point below the normalized nadir.
pub const MARGIN: f64 = 0.1;

/// Indicators of one approximate front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indicators {
    /// Hypervolume divided by the hypervolume of the reference front.
    pub hv_ratio: f64,
    /// Inverted generational distance plus, lower is better.
    pub igd_plus: f64,
    /// Reference points found exactly.
    pub found: usize,
    /// Approximate points that dominate a reference point; nonzero means a wrong reference.
    pub beyond: usize,
}

/// Hypervolume of normalized points sorted by ascending first coordinate.
fn hypervolume(points: &[[f64; 2]]) -> f64 {
    let mut left = -MARGIN;
    let mut area = 0.0;
    let mut height = vec![0.0; points.len()];
    let mut best = -MARGIN;
    for (slot, point) in height.iter_mut().zip(points).rev() {
        best = f64::max(best, point[1]);
        *slot = best;
    }
    for (point, top) in points.iter().zip(height) {
        if point[0] > left {
            area += (point[0] - left) * (top + MARGIN);
            left = point[0];
        }
    }
    area
}

/// Scores `front` against the non-empty `reference`.
///
/// Returns `None` when the reference is empty.
#[must_use]
pub fn indicators(reference: &[Objectives], front: &[Objectives]) -> Option<Indicators> {
    let bound = |axis: usize| {
        let values = reference.iter().map(|point| point[axis]);
        Some((values.clone().min()?, values.max()?))
    };
    let bounds = [bound(0)?, bound(1)?];
    let scale = |point: &Objectives| {
        let axis = |i: usize| {
            let (low, high) = bounds[i];
            (point[i] as f64 - low as f64) / (high - low).max(1) as f64
        };
        [axis(0), axis(1)]
    };
    let mut sorted = reference.to_vec();
    sorted.sort_unstable();
    let truth: Vec<[f64; 2]> = sorted.iter().map(scale).collect();
    let approximate: Vec<[f64; 2]> = front.iter().map(scale).collect();
    let distance = |target: &[f64; 2]| {
        approximate
            .iter()
            .map(|point| {
                (target[0] - point[0])
                    .max(0.0)
                    .hypot((target[1] - point[1]).max(0.0))
            })
            .fold(f64::INFINITY, f64::min)
    };
    let beyond = front
        .iter()
        .filter(|&&point| {
            sorted
                .iter()
                .any(|&target| crate::nsga2::dominates(point, target))
        })
        .count();
    Some(Indicators {
        hv_ratio: hypervolume(&approximate) / hypervolume(&truth),
        igd_plus: truth.iter().map(distance).sum::<f64>() / truth.len() as f64,
        found: front
            .iter()
            .filter(|point| sorted.binary_search(point).is_ok())
            .count(),
        beyond,
    })
}
