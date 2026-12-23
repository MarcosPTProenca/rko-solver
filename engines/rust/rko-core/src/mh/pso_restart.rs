//! Stagnation-triggered partial swarm restart for Particle Swarm Optimization.
//!
//! Objective:
//! - Diversify a stagnating PSO swarm without losing historical personal or global bests,
//!   matching the opt-in RKO 3.0 `PSO.h` stagnation restart rule.
//!
//! Technical approach:
//! - Count consecutive generations in which the swarm's global best did not strictly improve.
//! - Once `PSO_STAGNATION` (20) non-improving generations accumulate, select
//!   `max(1, ceil(PSO_RESTART_FRAC * swarm_size))` distinct particles uniformly at random via a
//!   reusable shuffled index buffer.
//! - Each selected particle starts from a random elite pool entry with probability
//!   `PSO_RESTART_POOL` (0.5) when the pool holds a compatible finite entry, or otherwise from a
//!   fresh evaluated random key vector. Its velocity is reset via the configured PSO velocity
//!   initializer, while personal best and global best are preserved unless strictly improved.
//! - After the partial restart, reset the stagnation counter to zero.
//!
//! Flow (pseudocode):
//! 1. Return immediately when the opt-in restart policy is disabled.
//! 2. Reset `no_improv` on strict global-best improvement; otherwise increment it.
//! 3. When `no_improv >= PSO_STAGNATION`, shuffle `0..swarm_size` in a reusable buffer.
//! 4. For each of the first `restart_count(swarm_size)` particles, check search budget, replace
//!    position (pool elite or fresh random evaluation) and velocity, and update `pbest`/`gbest`
//!    only on strict improvement.
//! 5. Reset `no_improv` to zero and return the restart summary.
//!
//! Important criteria:
//! - Disabled by default: zero extra RNG draws and zero behavioral change when `enabled` is false.
//! - No per-evaluation heap allocations: the shuffle buffer is owned by `StagnationRestart` and
//!   reused across restarts.
//! - Every restarted particle checks `Search::check` before acting and evaluates random positions
//!   through `Search::eval`, keeping evaluation budgets and cancellation exact.
//!
//! Inputs/Outputs:
//! - Input: generation improvement flag, mutable `SwarmState`, and search `Context`.
//! - Output: `Result<RestartOutcome, Stop>` reporting whether a restart ran and how many
//!   particles were drawn from the pool versus freshly randomized.

use super::Context;
use super::pso::init_velocities;
use crate::operators::random_keys;
use crate::search::Stop;

/// Consecutive generations without global-best improvement before partial swarm restart.
pub const PSO_STAGNATION: usize = 20;

/// Fraction of the swarm restarted on stagnation (`ceil`, at least one particle).
pub const PSO_RESTART_FRAC: f64 = 0.2;

/// Probability that a restarted particle draws its position from the shared elite pool.
pub const PSO_RESTART_POOL: f64 = 0.5;

/// Summary of one stagnation-restart check at the end of a PSO generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestartOutcome {
    /// Whether the stagnation threshold was reached and the restart ran.
    pub triggered: bool,
    /// Number of particles whose position and velocity were replaced.
    pub restarted: usize,
    /// Restarted particles initialized from an elite pool entry without a new evaluation.
    pub from_pool: usize,
    /// Restarted particles initialized from fresh random keys and evaluated through `Search`.
    pub from_random: usize,
}

/// Mutable view of the PSO swarm buffers updated by a partial stagnation restart.
pub struct SwarmState<'a> {
    /// Flat current particle positions, `n` genes per particle.
    pub positions: &'a mut [f64],
    /// Flat current particle velocities, `n` genes per particle.
    pub velocities: &'a mut [f64],
    /// Flat personal-best positions, `n` genes per particle.
    pub personal: &'a mut [f64],
    /// Current objective cost of each particle.
    pub costs: &'a mut [f64],
    /// Personal-best objective cost of each particle.
    pub personal_costs: &'a mut [f64],
    /// Global-best position across the swarm.
    pub global: &'a mut [f64],
    /// Global-best objective cost across the swarm.
    pub global_cost: &'a mut f64,
}

/// Computes how many particles a stagnation restart replaces for a swarm of `swarm_size`.
///
/// # Arguments
///
/// * `swarm_size` - Current number of particles in the swarm.
///
/// # Returns
///
/// `0` when `swarm_size` is zero, otherwise `max(1, ceil(PSO_RESTART_FRAC * swarm_size))`
/// bounded by `swarm_size`.
#[must_use]
pub fn restart_count(swarm_size: usize) -> usize {
    if swarm_size == 0 {
        return 0;
    }
    let raw = (PSO_RESTART_FRAC * swarm_size as f64).ceil() as usize;
    raw.clamp(1, swarm_size)
}

/// Tracks PSO global-best stagnation and performs partial swarm restarts with a reusable buffer.
#[derive(Debug)]
pub struct StagnationRestart {
    enabled: bool,
    no_improv: usize,
    order: Vec<usize>,
}

impl StagnationRestart {
    /// Creates a new stagnation tracker.
    ///
    /// # Arguments
    ///
    /// * `enabled` - When `false`, `step` is a no-op and never consumes RNG or evaluates keys.
    ///
    /// # Returns
    ///
    /// A tracker initialized with zero non-improving generations.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            no_improv: 0,
            order: Vec::new(),
        }
    }

    /// Consecutive generations recorded without a strict global-best improvement.
    #[must_use]
    pub fn no_improv(&self) -> usize {
        self.no_improv
    }

    /// Advances the stagnation counter for one generation and restarts a subset on threshold.
    ///
    /// # Arguments
    ///
    /// * `improved` - Whether the generation strictly improved the swarm's global best.
    /// * `swarm` - Mutable handles to the swarm buffers and global incumbent.
    /// * `context` - Search context supplying evaluation, pool, RNG and velocity policy.
    ///
    /// # Returns
    ///
    /// A `RestartOutcome` describing whether a restart occurred and its source breakdown.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if the search budget, deadline, cancellation or objective fails.
    pub fn step(
        &mut self,
        improved: bool,
        swarm: &mut SwarmState<'_>,
        context: &mut Context<'_, '_>,
    ) -> Result<RestartOutcome, Stop> {
        if !self.enabled {
            return Ok(RestartOutcome::default());
        }
        if improved {
            self.no_improv = 0;
            return Ok(RestartOutcome::default());
        }
        self.no_improv += 1;
        if self.no_improv < PSO_STAGNATION {
            return Ok(RestartOutcome::default());
        }
        let outcome = self.restart_subset(swarm, context)?;
        self.no_improv = 0;
        Ok(outcome)
    }

    /// Shuffles particle indices in the reusable buffer and restarts the selected prefix.
    ///
    /// # Arguments
    ///
    /// * `swarm` - Mutable handles to the swarm buffers and global incumbent.
    /// * `context` - Search context supplying evaluation, pool, RNG and velocity policy.
    ///
    /// # Returns
    ///
    /// A `RestartOutcome` with `triggered = true` and exact pool/random counts.
    ///
    /// # Errors
    ///
    /// Propagates `Stop` if any restarted particle hits cancellation or the evaluation/time limit.
    fn restart_subset(
        &mut self,
        swarm: &mut SwarmState<'_>,
        context: &mut Context<'_, '_>,
    ) -> Result<RestartOutcome, Stop> {
        let size = swarm.costs.len();
        let count = restart_count(size);
        let mut outcome = RestartOutcome {
            triggered: true,
            restarted: 0,
            from_pool: 0,
            from_random: 0,
        };
        if count == 0 {
            return Ok(outcome);
        }
        self.order.clear();
        self.order.extend(0..size);
        context.rng.shuffle(&mut self.order);
        for slot in 0..count {
            let particle = self.order[slot];
            context.search.check()?;
            if restart_particle(particle, swarm, context)? {
                outcome.from_pool += 1;
            } else {
                outcome.from_random += 1;
            }
            outcome.restarted += 1;
        }
        Ok(outcome)
    }
}

/// Replaces one particle's position and velocity while retaining its `pbest` and `gbest`.
///
/// # Arguments
///
/// * `particle` - Index of the particle to restart.
/// * `swarm` - Mutable handles to the swarm buffers and global incumbent.
/// * `context` - Search context supplying evaluation, pool, RNG and velocity policy.
///
/// # Returns
///
/// `true` when the new position was copied from the elite pool, or `false` when freshly drawn.
///
/// # Errors
///
/// Propagates `Stop` if evaluating a freshly drawn random position terminates the search.
fn restart_particle(
    particle: usize,
    swarm: &mut SwarmState<'_>,
    context: &mut Context<'_, '_>,
) -> Result<bool, Stop> {
    let n = context.search.dimension();
    let range = particle * n..(particle + 1) * n;
    let use_pool = context.rng.f64() < PSO_RESTART_POOL;
    let (cost, from_pool) = if use_pool
        && let Some(elite_cost) = context
            .pool
            .sample_one(context.rng, &mut swarm.positions[range.clone()])
    {
        (elite_cost, true)
    } else {
        random_keys(&mut swarm.positions[range.clone()], context.rng);
        (context.search.eval(&swarm.positions[range.clone()])?, false)
    };
    swarm.costs[particle] = cost;
    init_velocities(
        &mut swarm.velocities[range.clone()],
        context.pso_motion.velocity_init,
        context.rng,
    );
    if cost < swarm.personal_costs[particle] {
        swarm.personal[range.clone()].copy_from_slice(&swarm.positions[range.clone()]);
        swarm.personal_costs[particle] = cost;
    }
    if cost < *swarm.global_cost {
        swarm.global.copy_from_slice(&swarm.positions[range]);
        *swarm.global_cost = cost;
    }
    Ok(from_pool)
}
