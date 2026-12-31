//! Exact oracle for tiny instances.
//!
//! Objective:
//! - Provide the complete front and its supported part for correctness checks.
//!
//! Technical approach:
//! - Enumerate every subset, then take the upper convex hull of the front.
//!
//! Flow (pseudocode):
//! 1. Offer every feasible subset to an archive.
//! 2. Walk the sorted front and keep the hull vertices and edge points.
//!
//! Important criteria:
//! - Exponential: at most `MAX_ITEMS` items.
//! - A supported point lies on the upper convex hull; the rest are unsupported.
//!
//! Inputs/Outputs:
//! - Input: a tiny instance.
//! - Output: the exact front and the supported subset.

use crate::archive::Archive;
use crate::instance::Instance;
use crate::instance::Objectives;

/// Largest instance the oracle enumerates.
pub const MAX_ITEMS: usize = 20;

/// Complete nondominated set, sorted by ascending first objective.
///
/// Returns `None` when the instance is too large to enumerate.
#[must_use]
pub fn exact_front(instance: &Instance) -> Option<Vec<Objectives>> {
    let count = instance.items.len();
    if count > MAX_ITEMS {
        return None;
    }
    let mut archive = Archive::new(1 << count);
    for mask in 0_u32..1 << count {
        let chosen = instance
            .items
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1 << index) != 0);
        let mut weight = 0;
        let mut profit = [0, 0];
        for (_, item) in chosen {
            weight += item.weight;
            profit[0] += item.profit[0];
            profit[1] += item.profit[1];
        }
        if weight <= instance.capacity {
            archive.offer(profit, Vec::new);
        }
    }
    Some(archive.front())
}

/// Twice the signed area of the turn `a -> b -> c`; positive means `b` is below the hull.
fn turn(a: Objectives, b: Objectives, c: Objectives) -> i128 {
    let delta = |p: Objectives, axis: usize| i128::from(p[axis]) - i128::from(a[axis]);
    delta(b, 0) * delta(c, 1) - delta(b, 1) * delta(c, 0)
}

/// The points of a sorted front that lie on its upper convex hull.
#[must_use]
pub fn supported(front: &[Objectives]) -> Vec<Objectives> {
    let mut hull: Vec<Objectives> = Vec::new();
    for &point in front {
        while hull.len() > 1 && turn(hull[hull.len() - 2], hull[hull.len() - 1], point) > 0 {
            hull.pop();
        }
        hull.push(point);
    }
    hull
}
