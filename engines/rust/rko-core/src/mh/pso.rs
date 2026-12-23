//! Particle Swarm Optimization over random keys.
//!
//! Objective:
//! - Move a swarm toward personal and global bests while keeping keys in `[0, 1)`.
//!
//! Technical approach:
//! - Velocity update `w * (v + c1 r1 (pbest - x) + c2 r2 (gbest - x))` with per-gene
//!   uniform `r1, r2`; the proposed position goes through the context's `Boundary`: `Reject`
//!   (default) zeroes the velocity and keeps the position, `Reflect` folds the position into
//!   `[0, 1)` and keeps the velocity.
//! - Each generation also refines one random personal best with Nelder-Mead.
//! - Optional Q-learning adapts `(p_size, c1, c2, w)`; the swarm grows with random
//!   particles or is truncated.
//! - Opt-in ring topology replaces the global best in the social term by the best personal best
//!   of the particle's ring neighbourhood (itself, left and right). The neighbourhood is read from
//!   the current personal costs at each move, so no stale choice is kept; the global best is still
//!   tracked for the incumbent and the pool.
//!
//! Flow (pseudocode):
//! 1. Initialize positions and velocities uniformly and score the swarm.
//! 2. Per generation move/evaluate every particle, then refine one personal best.
//! 3. Publish a better global best and apply the Q-learning reward.
//!
//! Important criteria:
//! - Complexity per generation is `O(p * n)` plus the local search.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p_size, c1, c2, w]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.

use super::{Adapter, Context, Spec};
use crate::boundary::Boundary;
use crate::local_search::LocalSearch;
use crate::operators::{PoolPolicy, random_keys};
use crate::rng::Rng;
use crate::search::Stop;

/// Returns the particle with the lowest personal-best cost in the ring neighbourhood of one
/// particle: the particle itself, then its left and right neighbours modulo the swarm size.
///
/// # Arguments
///
/// * `costs` - Current personal-best costs of the whole swarm.
/// * `index` - Particle whose neighbourhood is evaluated, below `costs.len()`.
///
/// # Returns
///
/// The index of the best neighbour; a strictly lower cost is required to replace the current
/// choice, so ties keep the particle itself, then the left neighbour, then the right one.
///
/// # Panics
///
/// Panics when `costs` is empty or `index` is out of range.
#[must_use]
pub fn ring_best_index(costs: &[f64], index: usize) -> usize {
    let size = costs.len();
    let left = (index + size - 1) % size;
    let right = (index + 1) % size;
    let mut best = index;
    if costs[left] < costs[best] {
        best = left;
    }
    if costs[right] < costs[best] {
        best = right;
    }
    best
}

/// Selects the social attractor of one particle: the global best, or the best personal best of
/// its ring neighbourhood when the ring topology is enabled.
///
/// # Arguments
///
/// * `personal` - Flat personal-best positions of the swarm, `n` genes per particle.
/// * `personal_costs` - Personal-best costs, one per particle.
/// * `global` - Global-best position.
/// * `particle` - Index of the particle being moved.
/// * `ring` - Whether the ring topology is enabled.
///
/// # Returns
///
/// A slice of `n` genes used as the social attractor.
fn social_attractor<'a>(
    personal: &'a [f64],
    personal_costs: &[f64],
    global: &'a [f64],
    particle: usize,
    ring: bool,
) -> &'a [f64] {
    let n = global.len();
    if ring {
        let neighbour = ring_best_index(personal_costs, particle);
        &personal[neighbour * n..(neighbour + 1) * n]
    } else {
        global
    }
}

/// Applies one velocity and position update to a particle, gene by gene.
///
/// # Arguments
///
/// * `position` - Particle position, updated in place when the proposal stays in `[0, 1)`.
/// * `velocity` - Particle velocity, replaced by the proposal or zeroed when it is rejected.
/// * `own_best` - Particle personal-best position (cognitive attractor).
/// * `social` - Social attractor, either the global best or the ring neighbourhood best.
/// * `motion` - Coefficients `[inertia, c1, c2]` and the boundary policy.
/// * `rng` - Random source drawing `r1` and `r2` for every gene.
fn move_particle(
    position: &mut [f64],
    velocity: &mut [f64],
    own_best: &[f64],
    social: &[f64],
    motion: Motion,
    rng: &mut Rng,
) {
    let Motion {
        coefficients: [inertia, c1, c2],
        boundary,
    } = motion;
    for gene in 0..position.len() {
        let r1 = rng.f64();
        let r2 = rng.f64();
        let updated = inertia
            * (velocity[gene]
                + c1 * r1 * (own_best[gene] - position[gene])
                + c2 * r2 * (social[gene] - position[gene]));
        let proposed = position[gene] + updated;
        match boundary.apply(proposed) {
            Some(key) => {
                position[gene] = key;
                velocity[gene] = updated;
            }
            None => velocity[gene] = 0.0,
        }
    }
}

/// Per-generation update parameters shared by every particle move.
///
/// Fields:
/// * `coefficients` - Update coefficients `[inertia, c1, c2]`.
/// * `boundary` - Policy folding or rejecting each proposed coordinate.
#[derive(Clone, Copy)]
struct Motion {
    coefficients: [f64; 3],
    boundary: Boundary,
}

/// Runs PSO until the search budget ends.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut adapter = Adapter::new(spec, context)?;
    let mut local = LocalSearch::with_policy(PoolPolicy::Elite);
    let size = adapter.params()[0] as usize;
    let mut positions = vec![0.0; n * size];
    let mut velocities = vec![0.0; n * size];
    let mut personal = vec![0.0; n * size];
    let mut costs = vec![0.0; size];
    let mut personal_costs = vec![0.0; size];
    random_keys(&mut positions, context.rng);
    random_keys(&mut velocities, context.rng);
    for particle in 0..size {
        costs[particle] = context
            .search
            .eval(&positions[particle * n..(particle + 1) * n])?;
    }
    personal.copy_from_slice(&positions);
    personal_costs.copy_from_slice(&costs);
    let mut leader = 0;
    for particle in 1..size {
        if costs[particle] < costs[leader] {
            leader = particle;
        }
    }
    let mut global = positions[leader * n..(leader + 1) * n].to_vec();
    let mut global_cost = costs[leader];
    context.pool.insert(global_cost, &global, context.source);
    let mut refined = vec![0.0; n];

    loop {
        adapter.begin(context);
        let (swarm, c1, c2, inertia) = {
            let params = adapter.params();
            (params[0] as usize, params[1], params[2], params[3])
        };
        if adapter.adaptive() {
            let current = costs.len();
            if current < swarm {
                positions.resize(n * swarm, 0.0);
                velocities.resize(n * swarm, 0.0);
                personal.resize(n * swarm, 0.0);
                costs.resize(swarm, 0.0);
                personal_costs.resize(swarm, 0.0);
                for particle in current..swarm {
                    let range = particle * n..(particle + 1) * n;
                    random_keys(&mut positions[range.clone()], context.rng);
                    random_keys(&mut velocities[range.clone()], context.rng);
                    let cost = context.search.eval(&positions[range.clone()])?;
                    costs[particle] = cost;
                    personal_costs[particle] = cost;
                    personal[range.clone()].copy_from_slice(&positions[range]);
                }
            } else if current > swarm {
                positions.truncate(n * swarm);
                velocities.truncate(n * swarm);
                personal.truncate(n * swarm);
                costs.truncate(swarm);
                personal_costs.truncate(swarm);
            }
        }

        let mut best_of_generation = f64::INFINITY;
        let previous_global = global_cost;
        for particle in 0..costs.len() {
            let range = particle * n..(particle + 1) * n;
            let position = &mut positions[range.clone()];
            let velocity = &mut velocities[range.clone()];
            let own_best = &personal[range.clone()];
            let social = social_attractor(
                &personal,
                &personal_costs,
                &global,
                particle,
                context.pso_ring_topology,
            );
            move_particle(
                position,
                velocity,
                own_best,
                social,
                Motion {
                    coefficients: [inertia, c1, c2],
                    boundary: context.boundary,
                },
                context.rng,
            );
            let cost = context.search.eval(&positions[range.clone()])?;
            costs[particle] = cost;
            best_of_generation = best_of_generation.min(cost);
            if cost < personal_costs[particle] {
                personal[range.clone()].copy_from_slice(&positions[range.clone()]);
                personal_costs[particle] = cost;
            }
            if cost < global_cost {
                global.copy_from_slice(&positions[range]);
                global_cost = cost;
            }
        }

        let chosen = context.rng.below(costs.len());
        let range = chosen * n..(chosen + 1) * n;
        refined.copy_from_slice(&personal[range.clone()]);
        let refined_cost = local.nelder_mead(
            &mut refined,
            personal_costs[chosen],
            context.search,
            context.pool,
            context.rng,
        )?;
        if refined_cost < personal_costs[chosen] {
            personal[range].copy_from_slice(&refined);
            personal_costs[chosen] = refined_cost;
            if refined_cost < global_cost {
                global.copy_from_slice(&refined);
                global_cost = refined_cost;
            }
        }
        if global_cost < previous_global {
            context.pool.insert(global_cost, &global, context.source);
        }
        adapter.finish_epoch(previous_global, global_cost, best_of_generation);
    }
}
