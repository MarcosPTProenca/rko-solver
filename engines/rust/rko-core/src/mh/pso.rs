//! Particle Swarm Optimization over random keys.
//!
//! Objective:
//! - Move a swarm toward personal and global bests while keeping keys in `[0, 1)`.
//!
//! Technical approach:
//! - Velocity update `w * (v + c1 r1 (pbest - x) + c2 r2 (gbest - x))` with per-gene
//!   uniform `r1, r2`; the proposed position goes through the context's `Boundary`: `Reject`
//!   (default) zeroes the velocity and keeps the position, `Reflect` folds the position into
//!   `[0, 1)` and either keeps the velocity (default) or reverses its sign when
//!   `PsoMotionOptions::reflect_velocity` is enabled (RKO 3.0 `PSOMoveKey`).
//! - Initial velocities are uniform in `[0, 1)` under `PsoVelocityInit::Unit` (default) or
//!   uniform in `[-0.1, 0.1)` under `PsoVelocityInit::Symmetric` (RKO 3.0 `PSO_V_INIT = 0.1`).
//! - Each generation also refines one random personal best with Nelder-Mead; opt-in
//!   `Intensification::Rvnd` instead runs one RVND call on the best particle of the generation and
//!   updates its personal best and the global best only on a strict improvement.
//! - Optional Q-learning adapts `(p_size, c1, c2, w)`; the swarm grows with random
//!   particles or is truncated.
//! - Opt-in ring topology replaces the global best in the social term by the best personal best
//!   of the particle's ring neighbourhood (itself, left and right). The neighbourhood is read from
//!   the current personal costs at each move, so no stale choice is kept; the global best is still
//!   tracked for the incumbent and the pool.
//!
//! Flow (pseudocode):
//! 1. Initialize positions and velocities uniformly and score the swarm.
//! 2. Per generation move/evaluate every particle, then refine one personal best (or the
//!    generation's best particle under RVND).
//! 3. Publish a better global best and apply the Q-learning reward.
//!
//! Important criteria:
//! - Complexity per generation is `O(p * n)` plus the local search.
//!
//! Inputs/Outputs:
//! - Input: `Spec` with axes `[p_size, c1, c2, w]` and a search `Context`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section particle-swarm-optimization-pso`.

use super::pso_restart::{StagnationRestart, SwarmState};
use super::{Adapter, Context, Spec};
use crate::boundary::Boundary;
use crate::local_search::{Intensification, LocalSearch};
use crate::operators::{PoolPolicy, random_keys};
use crate::rng::Rng;
use crate::search::Stop;
use std::str::FromStr;

/// Half-width of the symmetric RKO 3.0 initial velocity interval `[-PSO_V_INIT, PSO_V_INIT)`.
pub const PSO_V_INIT: f64 = 0.1;

/// Initial velocity distribution for PSO particles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PsoVelocityInit {
    /// Legacy uniform velocities in `[0, 1)`.
    #[default]
    Unit,
    /// Opt-in RKO 3.0 symmetric velocities in `[-PSO_V_INIT, PSO_V_INIT)`.
    Symmetric,
}

impl FromStr for PsoVelocityInit {
    type Err = String;

    /// Parses `unit` or `symmetric`.
    ///
    /// # Arguments
    ///
    /// * `text` - Exact policy name.
    ///
    /// # Returns
    ///
    /// The matching `PsoVelocityInit` variant.
    ///
    /// # Errors
    ///
    /// Returns a message naming the accepted values when `text` is neither name.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "unit" => Ok(Self::Unit),
            "symmetric" => Ok(Self::Symmetric),
            other => Err(format!(
                "pso_velocity_init must be 'unit' or 'symmetric', got '{other}'"
            )),
        }
    }
}

/// Opt-in RKO 3.0 PSO velocity initialization and reflected-motion settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsoMotionOptions {
    /// Distribution used to initialize particle velocities.
    pub velocity_init: PsoVelocityInit,
    /// Reverse velocity sign whenever `Boundary::Reflect` folds a crossing outside `[0, 1)`.
    pub reflect_velocity: bool,
}

/// Fills a velocity slice according to the selected initialization policy.
///
/// # Arguments
///
/// * `out` - Destination slice of velocity components.
/// * `mode` - `Unit` for legacy `[0, 1)` or `Symmetric` for `[-PSO_V_INIT, PSO_V_INIT)`.
/// * `rng` - Random source for the draws.
pub fn init_velocities(out: &mut [f64], mode: PsoVelocityInit, rng: &mut Rng) {
    match mode {
        PsoVelocityInit::Unit => random_keys(out, rng),
        PsoVelocityInit::Symmetric => {
            let span = 2.0 * PSO_V_INIT;
            for slot in out.iter_mut() {
                *slot = rng.f64() * span - PSO_V_INIT;
            }
        }
    }
}

/// Applies one scalar position and velocity step under the selected boundary and sign policy.
///
/// Matches RKO 3.0 `PSOMoveKey` when `boundary` is `Boundary::Reflect` and `reflect_velocity` is
/// `true`: any finite proposal outside `[0, 1)` is folded via `Boundary::apply` and flips the
/// velocity sign once. Non-finite proposals are rejected safely by keeping `position` and zeroing
/// velocity.
///
/// # Arguments
///
/// * `position` - Current coordinate in `[0, 1)`.
/// * `velocity` - Updated velocity before boundary handling.
/// * `boundary` - Boundary policy applied to `position + velocity`.
/// * `reflect_velocity` - Whether to negate `velocity` when a crossing is reflected.
///
/// # Returns
///
/// The resulting `(position, velocity)` pair with a finite position in `[0, 1)`.
#[must_use]
pub fn apply_motion_step(
    position: f64,
    velocity: f64,
    boundary: Boundary,
    reflect_velocity: bool,
) -> (f64, f64) {
    let proposed = position + velocity;
    match boundary.apply(proposed) {
        Some(key) => {
            let crossed = !(0.0..1.0).contains(&proposed);
            let next_velocity = if reflect_velocity && crossed {
                -velocity
            } else {
                velocity
            };
            (key, next_velocity)
        }
        None => (position, 0.0),
    }
}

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
        reflect_velocity,
    } = motion;
    for gene in 0..position.len() {
        let r1 = rng.f64();
        let r2 = rng.f64();
        let updated = inertia
            * (velocity[gene]
                + c1 * r1 * (own_best[gene] - position[gene])
                + c2 * r2 * (social[gene] - position[gene]));
        let (next_pos, next_vel) =
            apply_motion_step(position[gene], updated, boundary, reflect_velocity);
        position[gene] = next_pos;
        velocity[gene] = next_vel;
    }
}

/// Per-generation update parameters shared by every particle move.
///
/// Fields:
/// * `coefficients` - Update coefficients `[inertia, c1, c2]`.
/// * `boundary` - Policy folding or rejecting each proposed coordinate.
/// * `reflect_velocity` - Whether reflected crossings negate the velocity component.
#[derive(Clone, Copy)]
struct Motion {
    coefficients: [f64; 3],
    boundary: Boundary,
    reflect_velocity: bool,
}

/// Flat buffers holding the PSO swarm state.
struct SwarmBuffers<'a> {
    positions: &'a mut Vec<f64>,
    velocities: &'a mut Vec<f64>,
    personal: &'a mut Vec<f64>,
    costs: &'a mut Vec<f64>,
    personal_costs: &'a mut Vec<f64>,
}

/// Grows or truncates the PSO swarm buffers to match `swarm` particles.
///
/// # Arguments
///
/// * `buffers` - Mutable handles to the five flat swarm vectors.
/// * `swarm` - Target particle count.
/// * `context` - Search context supplying evaluation, RNG and velocity policy.
///
/// # Errors
///
/// Propagates `Stop` if evaluating a newly spawned particle hits the search budget.
fn resize_swarm(
    buffers: SwarmBuffers<'_>,
    swarm: usize,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = context.search.dimension();
    let current = buffers.costs.len();
    if current < swarm {
        buffers.positions.resize(n * swarm, 0.0);
        buffers.velocities.resize(n * swarm, 0.0);
        buffers.personal.resize(n * swarm, 0.0);
        buffers.costs.resize(swarm, 0.0);
        buffers.personal_costs.resize(swarm, 0.0);
        for particle in current..swarm {
            let range = particle * n..(particle + 1) * n;
            random_keys(&mut buffers.positions[range.clone()], context.rng);
            init_velocities(
                &mut buffers.velocities[range.clone()],
                context.pso_motion.velocity_init,
                context.rng,
            );
            let cost = context.search.eval(&buffers.positions[range.clone()])?;
            buffers.costs[particle] = cost;
            buffers.personal_costs[particle] = cost;
            buffers.personal[range.clone()].copy_from_slice(&buffers.positions[range]);
        }
    } else if current > swarm {
        buffers.positions.truncate(n * swarm);
        buffers.velocities.truncate(n * swarm);
        buffers.personal.truncate(n * swarm);
        buffers.costs.truncate(swarm);
        buffers.personal_costs.truncate(swarm);
    }
    Ok(())
}

/// Refines one random particle's personal best with Nelder-Mead and updates `pbest`/`gbest`.
///
/// # Arguments
///
/// * `local` - Nelder-Mead local search instance.
/// * `refined` - Reusable scratch buffer of length `n`.
/// * `state` - Mutable swarm buffers and global incumbent.
/// * `context` - Search context supplying evaluation, pool and RNG.
///
/// # Errors
///
/// Propagates `Stop` if Nelder-Mead hits cancellation or the search budget.
fn refine_personal(
    local: &mut LocalSearch,
    refined: &mut [f64],
    state: &mut SwarmState<'_>,
    improved_generation: bool,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = refined.len();
    let chosen = context.rng.below(state.costs.len());
    let range = chosen * n..(chosen + 1) * n;
    refined.copy_from_slice(&state.personal[range.clone()]);
    let refined_cost = if context.nm_exchange_enabled() {
        context
            .try_nm_exchange(
                local.nelder_mead_mut(),
                refined,
                state.personal_costs[chosen],
                improved_generation,
            )?
            .map_or(state.personal_costs[chosen], |(cost, _)| cost)
    } else {
        local.nelder_mead(
            refined,
            state.personal_costs[chosen],
            context.search,
            context.pool,
            context.rng,
        )?
    };
    if refined_cost < state.personal_costs[chosen] {
        state.personal[range].copy_from_slice(refined);
        state.personal_costs[chosen] = refined_cost;
        if refined_cost < *state.global_cost {
            state.global.copy_from_slice(refined);
            *state.global_cost = refined_cost;
        }
    }
    Ok(())
}

/// Runs RVND on the generation's best particle and promotes an improvement to its personal best
/// and, when strictly better, to the global best.
///
/// # Arguments
///
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n` receiving the candidate position.
/// * `particle` - Index of the particle with the lowest cost of the generation.
/// * `state` - Mutable swarm buffers and global incumbent.
/// * `context` - Search context supplying evaluation, pool, RVND strategy and RNG.
///
/// # Errors
///
/// Propagates `Stop` if RVND hits cancellation or the search budget.
fn refine_generation_best(
    local: &mut LocalSearch,
    refined: &mut [f64],
    particle: usize,
    state: &mut SwarmState<'_>,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    let n = refined.len();
    let range = particle * n..(particle + 1) * n;
    let cost = state.costs[particle];
    refined.copy_from_slice(&state.positions[range.clone()]);
    let value = local.rvnd(
        refined,
        cost,
        context.strategy,
        context.search,
        context.pool,
        context.rng,
    )?;
    if value < cost {
        state.positions[range.clone()].copy_from_slice(refined);
        state.costs[particle] = value;
        if value < state.personal_costs[particle] {
            state.personal[range].copy_from_slice(refined);
            state.personal_costs[particle] = value;
        }
        if value < *state.global_cost {
            state.global.copy_from_slice(refined);
            *state.global_cost = value;
        }
    }
    Ok(())
}

/// Applies the configured PSO intensification after one generation of moves.
///
/// # Arguments
///
/// * `local` - Local-search engine with its Elite-policy Nelder-Mead arena.
/// * `refined` - Reusable scratch buffer of length `n`.
/// * `generation_best` - Index of the generation's lowest-cost particle, if any was moved.
/// * `state` - Mutable swarm buffers and global incumbent.
/// * `context` - Search context supplying the intensification policy, budget, pool and RNG.
///
/// # Errors
///
/// Propagates `Stop` if the refinement hits cancellation or the search budget.
fn intensify_generation(
    local: &mut LocalSearch,
    refined: &mut [f64],
    generation_best: Option<usize>,
    state: &mut SwarmState<'_>,
    improved_before_nm: bool,
    context: &mut Context<'_, '_>,
) -> Result<(), Stop> {
    match context.candidate_intensification.pso {
        Intensification::NelderMead => {
            refine_personal(local, refined, state, improved_before_nm, context)
        }
        Intensification::Rvnd => match generation_best {
            Some(particle) => refine_generation_best(local, refined, particle, state, context),
            None => Ok(()),
        },
        Intensification::Both => {
            refine_personal(local, refined, state, improved_before_nm, context)?;
            match generation_best {
                Some(particle) => refine_generation_best(local, refined, particle, state, context),
                None => Ok(()),
            }
        }
    }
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
    init_velocities(
        &mut velocities,
        context.pso_motion.velocity_init,
        context.rng,
    );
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
    context.publish(global_cost, &global);
    let mut refined = vec![0.0; n];
    let mut stagnation = StagnationRestart::new(context.pso_stagnation_restart);

    loop {
        adapter.begin(context);
        let (swarm, c1, c2, inertia) = {
            let params = adapter.params();
            (params[0] as usize, params[1], params[2], params[3])
        };
        if adapter.adaptive() {
            resize_swarm(
                SwarmBuffers {
                    positions: &mut positions,
                    velocities: &mut velocities,
                    personal: &mut personal,
                    costs: &mut costs,
                    personal_costs: &mut personal_costs,
                },
                swarm,
                context,
            )?;
        }

        let mut best_of_generation = f64::INFINITY;
        let mut generation_best: Option<usize> = None;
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
                    reflect_velocity: context.pso_motion.reflect_velocity,
                },
                context.rng,
            );
            let cost = context.search.eval(&positions[range.clone()])?;
            costs[particle] = cost;
            if cost < best_of_generation {
                generation_best = Some(particle);
            }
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

        let mut state = SwarmState {
            positions: &mut positions,
            velocities: &mut velocities,
            personal: &mut personal,
            costs: &mut costs,
            personal_costs: &mut personal_costs,
            global: &mut global,
            global_cost: &mut global_cost,
        };
        let improved_before_nm = *state.global_cost < previous_global;
        intensify_generation(
            &mut local,
            &mut refined,
            generation_best,
            &mut state,
            improved_before_nm,
            context,
        )?;
        let improved = *state.global_cost < previous_global;
        if improved {
            context.publish(*state.global_cost, state.global);
        }
        stagnation.step(improved, &mut state, context)?;
        adapter.finish_epoch(previous_global, *state.global_cost, best_of_generation);
    }
}
