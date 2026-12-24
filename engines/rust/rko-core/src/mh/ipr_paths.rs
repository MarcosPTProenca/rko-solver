//! Path shapes of the RKO 3.0 implicit path relinking.
//!
//! Objective:
//! - Walk from one elite toward another along block-wise paths and report the best solution found
//!   on the way, for the one-way, back-and-forth, mixed, GRAPR, truncated and external shapes.
//! - Adapts the path shapes of the RKO C++ 3.0 `IPR.h` (MIT; authors and notice in `NOTICE`).
//!
//! Technical approach:
//! - Keys are split into blocks of `ceil(alpha n)` keys. Only the blocks in which the two endpoints
//!   differ are candidates; applying a block copies the guide's keys (or their complement for
//!   external paths) into the moving solution, so every candidate of a step is a full solution.
//! - Each step evaluates all remaining candidates in one `Search::eval_rows` call, then either keeps
//!   the cheapest (greedy) or draws uniformly from the best `ceil(0.3 m)` candidates (GRAPR), and
//!   fixes that block for the rest of the path.
//! - Buffers live in a caller-owned `Workspace`, so a relinking allocates nothing per evaluation.
//!
//! Flow (pseudocode):
//! 1. Copy both endpoints and list the differing blocks.
//! 2. Run the shape: one-way walk, two walks, alternating mixed walk, or truncated/external walk.
//! 3. Keep the best solution of the walk in the workspace and return its cost.
//!
//! Important criteria:
//! - A one-way walk over `d` differing blocks evaluates `d + (d - 1) + ... + 2` candidates; the
//!   external walk evaluates one more step, and back-and-forth runs two walks.
//! - Ties keep the earlier candidate; back-and-forth keeps the forward walk on ties.
//! - Identical endpoints produce no evaluation and an infinite path cost.
//!
//! Inputs/Outputs:
//! - Input: a `Context` for evaluation and randomness, a `Workspace`, the block partition and the
//!   two endpoint key vectors.
//! - Output: the path-best cost (infinity when no step ran); the keys are left in `Workspace::best`.

use crate::mh::Context;
use crate::search::Stop;

pub(super) const ALPHA_PER_MILLE: [usize; 3] = [50, 100, 200];
pub(super) const PATH_KINDS: [PathKind; 6] = [
    PathKind::OneWay,
    PathKind::BackAndForth,
    PathKind::Mixed,
    PathKind::Grapr,
    PathKind::Truncated,
    PathKind::External,
];
const GREEDY: Walk = Walk {
    external: false,
    randomized: false,
    max_steps: usize::MAX,
};

/// Concrete path shape used by one relinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PathKind {
    OneWay,
    BackAndForth,
    Mixed,
    Grapr,
    Truncated,
    External,
}

/// Movement rule of one greedy walk.
#[derive(Clone, Copy, Debug)]
struct Walk {
    external: bool,
    randomized: bool,
    max_steps: usize,
}

/// Block partition of the key vector used by one relinking.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocks {
    pub(super) size: usize,
    pub(super) count: usize,
    pub(super) width: usize,
}

impl Blocks {
    /// Partitions `width` keys into blocks of `ceil(alpha_per_mille * width / 1000)` keys.
    ///
    /// # Arguments
    ///
    /// * `width` - Number of random keys of the problem.
    /// * `alpha_per_mille` - Block fraction in thousandths of the key count.
    ///
    /// # Returns
    ///
    /// The partition with at least one key per block; the last block may be shorter.
    pub(super) fn new(width: usize, alpha_per_mille: usize) -> Self {
        let size = (width * alpha_per_mille).div_ceil(1000).max(1);
        Self {
            size,
            count: width.div_ceil(size),
            width,
        }
    }

    /// Key range covered by block `block`.
    ///
    /// # Arguments
    ///
    /// * `block` - Block index below `count`.
    ///
    /// # Returns
    ///
    /// Half-open range of key indices of the block.
    pub(super) fn range(self, block: usize) -> std::ops::Range<usize> {
        let start = block * self.size;
        start..((block + 1) * self.size).min(self.width)
    }
}

/// Caller-owned buffers reused by every relinking of one search.
pub(super) struct Workspace {
    pub(super) diff: Vec<usize>,
    pub(super) cand: Vec<usize>,
    pub(super) rows: Vec<f64>,
    pub(super) row_costs: Vec<f64>,
    pub(super) order: Vec<usize>,
    pub(super) next: Vec<f64>,
    pub(super) left: Vec<f64>,
    pub(super) right: Vec<f64>,
    pub(super) best: Vec<f64>,
    pub(super) alt: Vec<f64>,
}

impl Workspace {
    /// Allocates the buffers for keys of length `width`.
    ///
    /// # Arguments
    ///
    /// * `width` - Number of random keys of the problem.
    ///
    /// # Returns
    ///
    /// A workspace whose key buffers hold `width` zeros.
    pub(super) fn new(width: usize) -> Self {
        Self {
            diff: Vec::new(),
            cand: Vec::new(),
            rows: Vec::new(),
            row_costs: Vec::new(),
            order: Vec::new(),
            next: vec![0.0; width],
            left: vec![0.0; width],
            right: vec![0.0; width],
            best: vec![0.0; width],
            alt: vec![0.0; width],
        }
    }
}

/// Reports whether a path result strictly beats both of its endpoints.
///
/// # Arguments
///
/// * `path_cost` - Cost of the path best; infinity when the path produced no solution.
/// * `first` - Cost of the first endpoint.
/// * `second` - Cost of the second endpoint.
///
/// # Returns
///
/// `true` only when `path_cost` is strictly below the smaller endpoint cost.
pub(super) fn improves_both(path_cost: f64, first: f64, second: f64) -> bool {
    path_cost < first.min(second)
}

/// Runs one relinking from `start` towards `guide` and leaves its best solution in the workspace.
///
/// # Arguments
///
/// * `context` - Search context used for every candidate evaluation.
/// * `workspace` - Buffers; `best` receives the path best when the result is finite.
/// * `kind` - Path shape to run.
/// * `blocks` - Block partition of the keys.
/// * `start` - Initial solution of the path.
/// * `guide` - Guide solution of the path.
///
/// # Returns
///
/// The cost of the path best, or infinity when the elites differ in no block.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
pub(super) fn relink(
    context: &mut Context<'_, '_>,
    workspace: &mut Workspace,
    kind: PathKind,
    blocks: Blocks,
    start: &[f64],
    guide: &[f64],
) -> Result<f64, Stop> {
    let differing = prepare(workspace, start, guide, blocks);
    if differing == 0 {
        return Ok(f64::INFINITY);
    }
    match kind {
        PathKind::OneWay => one_way(context, workspace, blocks, GREEDY),
        PathKind::Grapr => one_way(
            context,
            workspace,
            blocks,
            Walk {
                randomized: true,
                ..GREEDY
            },
        ),
        PathKind::External => one_way(
            context,
            workspace,
            blocks,
            Walk {
                external: true,
                ..GREEDY
            },
        ),
        PathKind::Truncated => one_way(
            context,
            workspace,
            blocks,
            Walk {
                max_steps: differing.div_ceil(2).max(1),
                ..GREEDY
            },
        ),
        PathKind::Mixed => mixed(context, workspace, blocks),
        PathKind::BackAndForth => back_and_forth(context, workspace, blocks, start, guide),
    }
}

/// Runs the forward and backward one-way paths and keeps the better one, ties to forward.
///
/// # Arguments
///
/// * `context` - Search context used for every candidate evaluation.
/// * `workspace` - Buffers; `best` receives the chosen path best.
/// * `blocks` - Block partition of the keys.
/// * `start` - Forward initial solution.
/// * `guide` - Forward guide solution.
///
/// # Returns
///
/// The cost of the chosen path best, or infinity when neither direction moved.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
fn back_and_forth(
    context: &mut Context<'_, '_>,
    workspace: &mut Workspace,
    blocks: Blocks,
    start: &[f64],
    guide: &[f64],
) -> Result<f64, Stop> {
    let forward = one_way(context, workspace, blocks, GREEDY)?;
    workspace.alt.copy_from_slice(&workspace.best);
    prepare(workspace, guide, start, blocks);
    let backward = one_way(context, workspace, blocks, GREEDY)?;
    if forward <= backward {
        workspace.best.copy_from_slice(&workspace.alt);
        Ok(forward)
    } else {
        Ok(backward)
    }
}

/// Loads both endpoints, lists their differing blocks and copies them into the candidate list.
///
/// # Arguments
///
/// * `workspace` - Buffers receiving the endpoints, `diff` and `cand`.
/// * `start` - Solution copied into the moving side.
/// * `guide` - Solution copied into the guiding side.
/// * `blocks` - Block partition of the keys.
///
/// # Returns
///
/// The number of differing blocks.
fn prepare(workspace: &mut Workspace, start: &[f64], guide: &[f64], blocks: Blocks) -> usize {
    workspace.left.copy_from_slice(start);
    workspace.right.copy_from_slice(guide);
    differing_blocks(start, guide, blocks, &mut workspace.diff);
    workspace.cand.clear();
    workspace.cand.extend_from_slice(&workspace.diff);
    workspace.diff.len()
}

/// Lists the blocks whose keys differ between `first` and `second`, in increasing order.
///
/// # Arguments
///
/// * `first` - First solution.
/// * `second` - Second solution of the same width.
/// * `blocks` - Block partition of the keys.
/// * `out` - Destination list, cleared before filling.
fn differing_blocks(first: &[f64], second: &[f64], blocks: Blocks, out: &mut Vec<usize>) {
    out.clear();
    for block in 0..blocks.count {
        let range = blocks.range(block);
        if first[range.clone()] != second[range] {
            out.push(block);
        }
    }
}

/// Runs a greedy one-way walk from the left side towards the right side.
///
/// # Arguments
///
/// * `context` - Search context used for every candidate evaluation.
/// * `workspace` - Prepared buffers; `best` receives the walk best.
/// * `blocks` - Block partition of the keys.
/// * `walk` - Movement rule, including the step cap.
///
/// # Returns
///
/// The cost of the walk best, or infinity when no step ran.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
fn one_way(
    context: &mut Context<'_, '_>,
    workspace: &mut Workspace,
    blocks: Blocks,
    walk: Walk,
) -> Result<f64, Stop> {
    let internal_steps = if walk.external {
        workspace.cand.len()
    } else {
        workspace.cand.len().saturating_sub(1)
    };
    let mut best = f64::INFINITY;
    for _ in 0..internal_steps.min(walk.max_steps) {
        let (pick, cost) = select_move(context, workspace, blocks, true, walk)?;
        workspace.left.copy_from_slice(&workspace.next);
        workspace.cand.remove(pick);
        if cost < best {
            best = cost;
            workspace.best.copy_from_slice(&workspace.left);
        }
    }
    Ok(best)
}

/// Runs the RKO 3.0 mixed path: greedy moves alternate between the two sides until one block remains.
///
/// # Arguments
///
/// * `context` - Search context used for every candidate evaluation.
/// * `workspace` - Prepared buffers; `best` receives the best moved side.
/// * `blocks` - Block partition of the keys.
///
/// # Returns
///
/// The cost of the best moved solution, or infinity when fewer than two blocks differ.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts an evaluation.
fn mixed(
    context: &mut Context<'_, '_>,
    workspace: &mut Workspace,
    blocks: Blocks,
) -> Result<f64, Stop> {
    let mut best = f64::INFINITY;
    let mut from_left = true;
    while workspace.cand.len() > 1 {
        let (pick, cost) = select_move(context, workspace, blocks, from_left, GREEDY)?;
        if from_left {
            workspace.left.copy_from_slice(&workspace.next);
        } else {
            workspace.right.copy_from_slice(&workspace.next);
        }
        workspace.cand.remove(pick);
        if cost < best {
            best = cost;
            let moved = if from_left {
                &workspace.left
            } else {
                &workspace.right
            };
            workspace.best.copy_from_slice(moved);
        }
        from_left = !from_left;
    }
    Ok(best)
}

/// Evaluates every candidate move of the moving side and selects one into `workspace.next`.
///
/// # Arguments
///
/// * `context` - Search context used for the batch evaluation and the GRAPR draw.
/// * `workspace` - Prepared buffers holding the candidate blocks and both sides.
/// * `blocks` - Block partition of the keys.
/// * `from_left` - Whether the left side is the moving side; the right side is the guide.
/// * `walk` - Movement rule: internal or complement moves, greedy or GRAPR selection.
///
/// # Returns
///
/// The position of the chosen block inside `workspace.cand` and the chosen solution's cost.
///
/// # Errors
///
/// Returns `Stop` when the budget, deadline or cancellation interrupts the batch evaluation.
fn select_move(
    context: &mut Context<'_, '_>,
    workspace: &mut Workspace,
    blocks: Blocks,
    from_left: bool,
    walk: Walk,
) -> Result<(usize, f64), Stop> {
    let Workspace {
        cand,
        rows,
        row_costs,
        order,
        next,
        left,
        right,
        ..
    } = workspace;
    let (moving, guide) = if from_left {
        (&left[..], &right[..])
    } else {
        (&right[..], &left[..])
    };
    let width = blocks.width;
    rows.clear();
    for &block in cand.iter() {
        let offset = rows.len();
        rows.extend_from_slice(moving);
        apply_block(
            &mut rows[offset..offset + width],
            guide,
            blocks.range(block),
            walk.external,
        );
    }
    row_costs.clear();
    row_costs.resize(cand.len(), 0.0);
    context.search.eval_rows(&rows[..], &mut row_costs[..])?;
    let pick = if walk.randomized {
        grapr_pick(context, order, row_costs)
    } else {
        greedy_pick(row_costs)
    };
    next.copy_from_slice(&rows[pick * width..(pick + 1) * width]);
    Ok((pick, row_costs[pick]))
}

/// Writes one block of a candidate row from the guide, or its complement for external paths.
///
/// # Arguments
///
/// * `row` - Candidate row to modify in place.
/// * `guide` - Guide solution of the path.
/// * `range` - Key range of the block.
/// * `external` - `true` to write `1 - guide` clamped to `[0, 0.999999]`, `false` to copy.
pub(super) fn apply_block(
    row: &mut [f64],
    guide: &[f64],
    range: std::ops::Range<usize>,
    external: bool,
) {
    for key in range {
        row[key] = if external {
            (1.0 - guide[key]).clamp(0.0, 0.999999)
        } else {
            guide[key]
        };
    }
}

/// Returns the index of the first minimal cost.
///
/// # Arguments
///
/// * `costs` - Non-empty candidate costs.
///
/// # Returns
///
/// The smallest index holding the minimum cost.
fn greedy_pick(costs: &[f64]) -> usize {
    let mut pick = 0;
    for (index, &cost) in costs.iter().enumerate().skip(1) {
        if cost < costs[pick] {
            pick = index;
        }
    }
    pick
}

/// Draws a candidate uniformly from the best `ceil(0.3 m)` costs, ordered by (cost, index).
///
/// # Arguments
///
/// * `context` - Search context providing the private random stream.
/// * `order` - Scratch index buffer reused for the sort.
/// * `costs` - Non-empty candidate costs.
///
/// # Returns
///
/// The index of the drawn candidate.
fn grapr_pick(context: &mut Context<'_, '_>, order: &mut Vec<usize>, costs: &[f64]) -> usize {
    order.clear();
    order.extend(0..costs.len());
    order.sort_by(|&x, &y| costs[x].total_cmp(&costs[y]).then(x.cmp(&y)));
    let restricted = ((3 * costs.len()).div_ceil(10)).max(1);
    order[context.rng.below(restricted)]
}
