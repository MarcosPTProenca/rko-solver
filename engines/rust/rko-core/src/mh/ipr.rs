//! Implicit Path Relinking between pool elites.
//!
//! Objective:
//! - Generate new solutions along block-wise paths between two elite pool entries.
//!
//! Technical approach:
//! - `IprStrategy::Legacy` (default) splits the keys into blocks of `max(1, floor(0.1 n))`.
//!   Each step copies one unfixed guide block into the current solution, keeps the best
//!   neighbor and fixes its block; every path result is published through pool acceptance.
//! - The opt-in strategies follow RKO 3.0 `IPR.h`: one-way, back-and-forth, mixed, GRAPR
//!   (random choice among the best 30% of moves), truncated (half of the moves) and external
//!   complement paths. Blocks hold `ceil(alpha n)` keys for alpha in {0.05, 0.10, 0.20}, and a
//!   path result is published only when it strictly beats both endpoints.
//! - `IprStrategy::Online` chooses one of the 18 (alpha, path kind) arms per relinking with an
//!   epsilon-greedy sample-average bandit whose reward is 1 for a publishable path and 0 otherwise.
//! - Every candidate is decoded through `Search::eval_rows`, so budgets, cancellation and deadlines
//!   are enforced by `Search`; endpoint costs come from the pool entries and are not re-evaluated.
//!
//! Flow (pseudocode):
//! 1. Seed the pool to capacity with random evaluated vectors when it holds fewer than two entries.
//! 2. Legacy: loop, sample two elites, relink greedily, publish the best path solution.
//! 3. Opt-in: loop, check the budget, sample two distinct elites with their costs.
//! 4. Choose the path kind and block size (fixed by the strategy, or by the online bandit).
//! 5. Relink along the path; publish the path best only if it strictly beats both endpoints.
//! 6. Feed the publication outcome back to the bandit when the path produced a solution.
//!
//! Important criteria:
//! - A legacy relink costs at most `blocks * (blocks - 1) / 2` evaluations; an opt-in one-way path
//!   with `d` differing blocks evaluates at most `d (d + 1) / 2 - 1` candidates.
//! - Elites with no differing block perform no evaluation; the budget check still runs each loop.
//! - Random draws (online arm choice, GRAPR selection) come from the context's private `Rng`, and
//!   the GRAPR restricted list is ordered by (cost, candidate position), so a seed reproduces a run.
//! - Ceilings use integer arithmetic on per-mille fractions to avoid floating-point rounding.
//!
//! Inputs/Outputs:
//! - Input: a `Spec` (no tunable parameters) and a `Context` carrying `IprOptions`.
//! - Output: `Result<(), Stop>`; the incumbent and pool carry the result.
//!
//! References:
//! - `docs/references.md, section implicit-path-relinking-ipr`.

use super::{Context, Spec};
use crate::mh::ipr_endpoints::select_pair;
pub use crate::mh::ipr_endpoints::{IprEndpointSelector, KeyMetric};
use crate::mh::ipr_paths::{
    ALPHA_PER_MILLE, Blocks, PATH_KINDS, PathKind, Workspace, improves_both, relink,
};
use crate::operators::random_keys;
use crate::rng::Rng;
use crate::search::Stop;
use std::str::FromStr;
use std::time::Duration;

const LEGACY_BLOCK_FRACTION: f64 = 0.10;
const FIXED_ALPHA_INDEX: usize = 1;
const ARM_COUNT: usize = ALPHA_PER_MILLE.len() * PATH_KINDS.len();
const EXPLORATION: f64 = 0.1;

const STRATEGY_NAMES: [(&str, IprStrategy); 8] = [
    ("legacy", IprStrategy::Legacy),
    ("one_way", IprStrategy::OneWay),
    ("back_and_forth", IprStrategy::BackAndForth),
    ("mixed", IprStrategy::Mixed),
    ("grapr", IprStrategy::Grapr),
    ("truncated", IprStrategy::Truncated),
    ("external", IprStrategy::External),
    ("online", IprStrategy::Online),
];

/// Path relinking policy of the IPR search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IprStrategy {
    /// Legacy policy: greedy one-way path over `floor(0.1 n)` blocks, every result published.
    #[default]
    Legacy,
    /// RKO 3.0 greedy one-way internal path over `ceil(0.10 n)` blocks, strict publication.
    OneWay,
    /// RKO 3.0 one-way paths in both directions; the better result is kept, ties to forward.
    BackAndForth,
    /// RKO 3.0 alternating moves from both endpoints that meet in the middle.
    Mixed,
    /// RKO 3.0 greedy randomized path choosing among the best 30% of the moves.
    Grapr,
    /// RKO 3.0 greedy one-way path stopped after half of its moves.
    Truncated,
    /// RKO 3.0 greedy path that moves away from the guide by complementing its blocks.
    External,
    /// RKO 3.0 online choice of block size and path kind by an epsilon-greedy bandit.
    Online,
}

impl FromStr for IprStrategy {
    type Err = String;

    /// Parses a strategy name from the configuration vocabulary.
    ///
    /// # Arguments
    ///
    /// * `name` - One of `legacy`, `one_way`, `back_and_forth`, `mixed`, `grapr`, `truncated`,
    ///   `external` or `online`.
    ///
    /// # Returns
    ///
    /// The matching strategy.
    ///
    /// # Errors
    ///
    /// Returns a message naming the unknown value and the accepted names.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        STRATEGY_NAMES
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, strategy)| *strategy)
            .ok_or_else(|| {
                let accepted: Vec<&str> = STRATEGY_NAMES.iter().map(|(known, _)| *known).collect();
                format!(
                    "unknown ipr_strategy '{name}'; expected one of {}",
                    accepted.join(", ")
                )
            })
    }
}

/// Opt-in RKO 3.0 path-relinking and endpoint-selection settings of the IPR search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IprOptions {
    /// Path relinking policy; `Legacy` keeps the original search.
    pub strategy: IprStrategy,
    /// Elite endpoint selection policy; `Random` keeps uniform distinct pool sampling.
    pub endpoint_selector: IprEndpointSelector,
}

/// Learns which (block size, path kind) arm to run next with sample-average rewards.
#[derive(Clone, Copy, Debug)]
struct Bandit {
    pulls: [u64; ARM_COUNT],
    mean: [f64; ARM_COUNT],
}

impl Bandit {
    /// Creates a bandit with no recorded pulls.
    ///
    /// # Returns
    ///
    /// A bandit whose arms are all untried.
    fn new() -> Self {
        Self {
            pulls: [0; ARM_COUNT],
            mean: [0.0; ARM_COUNT],
        }
    }

    /// Chooses an arm: each untried arm first, then exploration with probability `EXPLORATION`.
    ///
    /// # Arguments
    ///
    /// * `rng` - Private random stream of the search.
    ///
    /// # Returns
    ///
    /// The index of the selected arm below `ARM_COUNT`.
    fn choose(&self, rng: &mut Rng) -> usize {
        if let Some(untried) = self.pulls.iter().position(|&count| count == 0) {
            return untried;
        }
        if rng.f64() < EXPLORATION {
            return rng.below(ARM_COUNT);
        }
        let mut best = 0;
        for arm in 1..ARM_COUNT {
            if self.mean[arm] > self.mean[best] {
                best = arm;
            }
        }
        best
    }

    /// Records one reward for `arm` as an incremental sample mean.
    ///
    /// # Arguments
    ///
    /// * `arm` - Index of the arm that produced the reward.
    /// * `reward` - Reward in `[0, 1]`.
    fn update(&mut self, arm: usize, reward: f64) {
        self.pulls[arm] += 1;
        self.mean[arm] += (reward - self.mean[arm]) / self.pulls[arm] as f64;
    }
}

/// Runs implicit path relinking until the search budget ends.
///
/// # Arguments
///
/// * `spec` - Specification of the IPR search; its parameters are unused.
/// * `context` - Search context whose `ipr_options` selects the path policy.
///
/// # Returns
///
/// `Ok(())` when the loop ends cleanly; `Err(Stop)` when the budget, deadline or cancellation
/// interrupts an evaluation.
pub fn run(spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    match context.ipr_options.strategy {
        IprStrategy::Legacy => run_legacy(spec, context),
        strategy => run_relinking(context, fixed_kind(strategy)),
    }
}

/// Fills the pool to capacity with random evaluated vectors.
///
/// # Arguments
///
/// * `context` - Search context providing the pool, budget and random stream.
/// * `keys` - Scratch key buffer of the problem width.
///
/// # Returns
///
/// `Ok(())` when the pool is full.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts a seed evaluation.
fn fill_pool(context: &mut Context<'_, '_>, keys: &mut [f64]) -> Result<(), Stop> {
    let wanted = context.pool.capacity();
    while context.pool.len() < wanted {
        context.search.check()?;
        random_keys(keys, context.rng);
        let cost = context.search.eval(keys)?;
        context.publish(cost, keys);
    }
    Ok(())
}

/// Legacy greedy relinker that publishes every path result, with the original block schedule.
struct LegacyRelinker {
    n: usize,
    block_size: usize,
    blocks: usize,
    fixed: Vec<bool>,
    current: Vec<f64>,
    guide: Vec<f64>,
    path_best: Vec<f64>,
    iteration_best: Vec<f64>,
    rows: Vec<f64>,
    row_costs: Vec<f64>,
    scored: Vec<usize>,
}

impl LegacyRelinker {
    /// Allocates the legacy buffers for keys of length `n`.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of random keys of the problem.
    ///
    /// # Returns
    ///
    /// A relinker whose blocks hold `max(1, floor(0.1 n))` keys.
    fn new(n: usize) -> Self {
        let block_size = ((n as f64 * LEGACY_BLOCK_FRACTION) as usize).max(1);
        let blocks = n.div_ceil(block_size);
        Self {
            n,
            block_size,
            blocks,
            fixed: vec![false; blocks],
            current: vec![0.0; n],
            guide: vec![0.0; n],
            path_best: vec![0.0; n],
            iteration_best: vec![0.0; n],
            rows: Vec::new(),
            row_costs: Vec::new(),
            scored: Vec::new(),
        }
    }

    /// Key range of block `block`, clipped to the key count.
    ///
    /// # Arguments
    ///
    /// * `block` - Block index below `blocks`.
    ///
    /// # Returns
    ///
    /// Half-open range of key indices of the block.
    fn block_range(&self, block: usize) -> std::ops::Range<usize> {
        let start = block * self.block_size;
        start..((block + 1) * self.block_size).min(self.n)
    }

    /// Fills `rows` with one candidate per unfixed block that differs from the guide.
    ///
    /// Candidates are the current solution with one block replaced by the guide's keys; the
    /// block indices are recorded in `scored` and the cost buffer is sized to match.
    fn build_rows(&mut self) {
        self.rows.clear();
        self.scored.clear();
        for block in 0..self.blocks {
            if self.fixed[block] {
                continue;
            }
            let range = self.block_range(block);
            if self.current[range.clone()] != self.guide[range.clone()] {
                let offset = self.rows.len();
                self.rows.extend_from_slice(&self.current);
                self.rows[offset + range.start..offset + range.end]
                    .copy_from_slice(&self.guide[range]);
                self.scored.push(block);
            }
        }
        self.row_costs.resize(self.scored.len(), 0.0);
    }

    /// Selects the cheapest unfixed block, scoring unchanged blocks at the current cost.
    ///
    /// # Arguments
    ///
    /// * `current_cost` - Cost of the current solution, used for blocks equal to the guide.
    ///
    /// # Returns
    ///
    /// The chosen cost, the chosen block and, when the block was scored, its row index in `rows`.
    fn best_move(&self, current_cost: f64) -> (f64, Option<usize>, Option<usize>) {
        let mut cost = f64::INFINITY;
        let mut chosen_block = None;
        let mut chosen_row = None;
        let mut next_row = 0;
        for block in 0..self.blocks {
            if self.fixed[block] {
                continue;
            }
            let (candidate, row) = if self.scored.get(next_row) == Some(&block) {
                next_row += 1;
                (self.row_costs[next_row - 1], Some(next_row - 1))
            } else {
                (current_cost, None)
            };
            if candidate < cost {
                cost = candidate;
                chosen_block = Some(block);
                chosen_row = row;
            }
        }
        (cost, chosen_block, chosen_row)
    }

    /// Runs one greedy relinking from `current` toward `guide` and leaves its best in `path_best`.
    ///
    /// # Arguments
    ///
    /// * `context` - Search context used for every candidate evaluation.
    ///
    /// # Returns
    ///
    /// The cost of the path best.
    ///
    /// # Errors
    ///
    /// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
    fn relink(&mut self, context: &mut Context<'_, '_>) -> Result<f64, Stop> {
        self.fixed.fill(false);
        self.path_best.copy_from_slice(&self.current);
        let mut current_cost = context.search.eval(&self.current)?;
        let mut path_cost = current_cost;
        for _ in 0..(self.blocks.saturating_sub(1)).max(1) {
            self.build_rows();
            context.search.eval_rows(&self.rows, &mut self.row_costs)?;
            let (iteration_cost, block, row) = self.best_move(current_cost);
            match row {
                Some(row) => self
                    .iteration_best
                    .copy_from_slice(&self.rows[row * self.n..(row + 1) * self.n]),
                None => self.iteration_best.copy_from_slice(&self.current),
            }
            if iteration_cost < path_cost {
                path_cost = iteration_cost;
                self.path_best.copy_from_slice(&self.iteration_best);
            }
            if let Some(block) = block {
                self.current.copy_from_slice(&self.iteration_best);
                current_cost = iteration_cost;
                self.fixed[block] = true;
            }
        }
        Ok(path_cost)
    }
}

/// Runs the legacy greedy relinking that publishes every path result.
///
/// # Arguments
///
/// * `_spec` - Specification of the IPR search; its parameters are unused.
/// * `context` - Search context of the run.
///
/// # Returns
///
/// `Ok(())` when the budget ends the loop; `Err(Stop)` otherwise.
fn run_legacy(_spec: &Spec, context: &mut Context<'_, '_>) -> Result<(), Stop> {
    let n = context.search.dimension();
    let mut keys = vec![0.0; n];
    random_keys(&mut keys, context.rng);
    let cost = context.search.eval(&keys)?;
    if context.pool.len() < 2 {
        context.publish(cost, &keys);
        fill_pool(context, &mut keys)?;
    }
    let mut relinker = LegacyRelinker::new(n);
    loop {
        if select_pair(
            context.pool,
            context.rng,
            n,
            context.ipr_options.endpoint_selector,
            &mut relinker.current,
            &mut relinker.guide,
        )
        .is_none()
        {
            context.search.check()?;
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        let path_cost = relinker.relink(context)?;
        context.publish(path_cost, &relinker.path_best);
    }
}

/// Maps a fixed strategy to its path kind.
///
/// # Arguments
///
/// * `strategy` - Strategy of the run.
///
/// # Returns
///
/// The path kind of a fixed strategy, or `None` for `Legacy` and `Online`.
fn fixed_kind(strategy: IprStrategy) -> Option<PathKind> {
    match strategy {
        IprStrategy::OneWay => Some(PathKind::OneWay),
        IprStrategy::BackAndForth => Some(PathKind::BackAndForth),
        IprStrategy::Mixed => Some(PathKind::Mixed),
        IprStrategy::Grapr => Some(PathKind::Grapr),
        IprStrategy::Truncated => Some(PathKind::Truncated),
        IprStrategy::External => Some(PathKind::External),
        IprStrategy::Legacy | IprStrategy::Online => None,
    }
}

/// Runs the RKO 3.0 relinking loop with strict publication.
///
/// # Arguments
///
/// * `context` - Search context of the run.
/// * `fixed` - Path kind of a fixed strategy, or `None` to choose arms online.
///
/// # Returns
///
/// `Ok(())` only through a `Stop` error, because the loop runs until the budget ends.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
fn run_relinking(context: &mut Context<'_, '_>, fixed: Option<PathKind>) -> Result<(), Stop> {
    let n = context.search.dimension();
    if context.pool.len() < 2 {
        let mut keys = vec![0.0; n];
        fill_pool(context, &mut keys)?;
    }
    let mut workspace = Workspace::new(n);
    let mut first = vec![0.0; n];
    let mut second = vec![0.0; n];
    let mut bandit = Bandit::new();
    loop {
        context.search.check()?;
        let Some((cost_a, cost_b)) = select_pair(
            context.pool,
            context.rng,
            n,
            context.ipr_options.endpoint_selector,
            &mut first,
            &mut second,
        ) else {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        };
        let (kind, alpha_index, arm) = select_path(fixed, &bandit, context.rng);
        let blocks = Blocks::new(n, ALPHA_PER_MILLE[alpha_index]);
        let path_cost = relink(context, &mut workspace, kind, blocks, &first, &second)?;
        let learner = arm.map(|arm| (&mut bandit, arm));
        settle(context, &workspace, learner, path_cost, (cost_a, cost_b));
    }
}

/// Publishes a path best that strictly beats both endpoints and rewards the chosen bandit arm.
///
/// # Arguments
///
/// * `context` - Search context used to publish to the pool.
/// * `workspace` - Buffers holding the path best keys.
/// * `learner` - Online bandit and the arm of this relinking, or `None` for a fixed strategy.
/// * `path_cost` - Cost of the path best; infinity when the path produced no solution.
/// * `endpoints` - Costs of the two pool entries the path started from.
fn settle(
    context: &Context<'_, '_>,
    workspace: &Workspace,
    learner: Option<(&mut Bandit, usize)>,
    path_cost: f64,
    endpoints: (f64, f64),
) {
    let publishable = improves_both(path_cost, endpoints.0, endpoints.1);
    if publishable {
        context.publish(path_cost, &workspace.best);
    }
    if let (Some((bandit, arm)), true) = (learner, path_cost.is_finite()) {
        bandit.update(arm, f64::from(u8::from(publishable)));
    }
}

/// Chooses the path kind, block index and bandit arm of the next relinking.
///
/// # Arguments
///
/// * `fixed` - Path kind of a fixed strategy, or `None` for the online bandit.
/// * `bandit` - Current online bandit state.
/// * `rng` - Private random stream of the search.
///
/// # Returns
///
/// The path kind, the index into `ALPHA_PER_MILLE` and the arm when the choice was online.
fn select_path(
    fixed: Option<PathKind>,
    bandit: &Bandit,
    rng: &mut Rng,
) -> (PathKind, usize, Option<usize>) {
    match fixed {
        Some(kind) => (kind, FIXED_ALPHA_INDEX, None),
        None => {
            let arm = bandit.choose(rng);
            (
                PATH_KINDS[arm % PATH_KINDS.len()],
                arm / PATH_KINDS.len(),
                Some(arm),
            )
        }
    }
}

#[cfg(test)]
#[path = "ipr_tests.rs"]
mod tests;
