//! Adjacent action policy and structural statistics of the Q-learning state graph.
//!
//! Objective:
//! - Build the opt-in `Adjacent` graph, where a state links only to itself and to the feasible
//!   states one sorted distinct grid position away along one axis, and summarise any graph.
//!
//! Technical approach:
//! - Each axis is sorted and deduplicated; every state gets a mixed-radix code in the full grid
//!   (first axis most significant). Neighbours are the codes `code +/- stride[axis]`, found by
//!   binary search in a sorted `(code, state)` index, so construction is `O(n m log n)` for `n`
//!   states and `m` axes instead of all pairs.
//! - An infeasible grid position has no code in the index and yields no action, so a link never
//!   jumps over a hole.
//! - `stats` counts actions, isolated states and connected components by depth-first search.
//!
//! Flow (pseudocode):
//! 1. Normalise axes, compute strides with overflow checks, locate every state on the grid.
//! 2. Sort the codes and reject duplicates.
//! 3. For each state, collect stay plus at most one neighbour per axis direction, sorted.
//! 4. Draw initial Q-values in that order and wrap the states with the default schedule.
//!
//! Important criteria:
//! - Off-grid, duplicate, non-finite, empty and overflowing inputs are rejected explicitly.
//! - `-0.0` and `0.0` are the same grid value.
//!
//! Inputs/Outputs:
//! - Input: full grid axes, feasible parameter vectors, the time horizon and an `Rng`.
//! - Output: a `QLearning` graph with at most `2m + 1` actions per state, or a `GraphStats`.

use super::{QLearning, QState};
use crate::rng::Rng;

/// Structural summary of a Q-learning graph, used for benchmarks and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// Number of states.
    pub states: usize,
    /// Number of actions, including the stay action of every state.
    pub actions: usize,
    /// Largest number of actions held by one state.
    pub max_actions: usize,
    /// States whose only action is staying in place.
    pub isolated: usize,
    /// Connected components of the action graph.
    pub components: usize,
    /// Approximate payload bytes of states, parameters, actions and Q-values.
    pub bytes: usize,
}

/// Sorted distinct axes of a full grid and the code of every feasible state.
///
/// A state's grid code is its mixed-radix position in the full grid, so the one-step neighbours
/// of a state are the codes `code +/- stride[axis]`, found by binary search in `index`.
struct Grid {
    lengths: Vec<usize>,
    strides: Vec<usize>,
    codes: Vec<usize>,
    index: Vec<(usize, usize)>,
}

impl QLearning {
    /// Builds the graph over the feasible `states` of the full grid `axes` with the adjacent policy.
    ///
    /// Each state keeps its position in `states` as its identifier. Its actions are itself and
    /// the states one sorted distinct grid position away along one axis; a missing grid position
    /// (infeasible) yields no action, so links never skip over a hole. Actions are stored in
    /// ascending target order, and initial Q-values are drawn in that order.
    ///
    /// # Arguments
    ///
    /// * `axes` - Values of each axis of the full grid, in any order; duplicates are collapsed.
    /// * `states` - Feasible parameter vectors, one per state, each on the grid, all distinct.
    /// * `horizon` - Search time horizon in seconds.
    /// * `rng` - Stream that draws the initial Q-values.
    ///
    /// # Errors
    ///
    /// Returns a message for empty or non-finite axes, a state with the wrong width or a value
    /// off the grid, duplicate states, no states, or a grid too large to index.
    pub fn new_adjacent(
        axes: &[Vec<f64>],
        states: Vec<Vec<f64>>,
        horizon: f64,
        rng: &mut Rng,
    ) -> Result<Self, String> {
        let grid = Grid::new(axes, &states)?;
        let mut graph = Vec::with_capacity(states.len());
        let mut targets = Vec::with_capacity(2 * axes.len() + 1);
        for (state, parameters) in states.into_iter().enumerate() {
            grid.neighbours(state, &mut targets);
            let mut node = QState {
                parameters,
                actions: Vec::with_capacity(targets.len()),
                q: Vec::with_capacity(targets.len()),
                max_q: 0.0,
                max_action: 0,
            };
            for &to in &targets {
                let initial = rng.uniform(0.005, 0.01);
                node.actions.push(to);
                node.q.push(initial);
                if initial > node.max_q {
                    node.max_q = initial;
                    node.max_action = node.actions.len() - 1;
                }
            }
            graph.push(node);
        }
        Ok(Self::from_graph(graph, horizon))
    }

    /// Checks that `axes` and `states` form a valid adjacent-policy graph without building it.
    ///
    /// # Errors
    ///
    /// Returns the same messages as `new_adjacent` for invalid axes or states.
    pub fn validate_adjacent(axes: &[Vec<f64>], states: &[Vec<f64>]) -> Result<(), String> {
        Grid::new(axes, states).map(|_| ())
    }

    /// Computes the structure of the graph: sizes, isolated states, components and payload bytes.
    #[must_use]
    pub fn stats(&self) -> GraphStats {
        let mut stats = GraphStats {
            states: self.states.len(),
            bytes: self.states.len() * std::mem::size_of::<QState>(),
            ..GraphStats::default()
        };
        let mut seen = vec![false; self.states.len()];
        let mut stack = Vec::new();
        for (start, node) in self.states.iter().enumerate() {
            stats.actions += node.actions.len();
            stats.max_actions = stats.max_actions.max(node.actions.len());
            if node.actions.iter().all(|&to| to == start) {
                stats.isolated += 1;
            }
            stats.bytes += node.parameters.len() * std::mem::size_of::<f64>()
                + node.actions.len() * (std::mem::size_of::<usize>() + std::mem::size_of::<f64>());
            if !seen[start] {
                stats.components += 1;
                seen[start] = true;
                stack.push(start);
                while let Some(state) = stack.pop() {
                    for &to in &self.states[state].actions {
                        if !seen[to] {
                            seen[to] = true;
                            stack.push(to);
                        }
                    }
                }
            }
        }
        stats
    }
}

/// Maps `-0.0` to `0.0` so that equal grid values compare equal under `total_cmp`.
fn canonical(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

/// Sorts and deduplicates every axis after mapping `-0.0` to `0.0`.
///
/// # Errors
///
/// Returns a message when an axis is empty or holds a non-finite value.
fn sorted_axes(axes: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    axes.iter()
        .enumerate()
        .map(|(position, axis)| {
            if axis.is_empty() || axis.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "axis {position} must hold at least one finite value"
                ));
            }
            let mut values: Vec<f64> = axis.iter().copied().map(canonical).collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            Ok(values)
        })
        .collect()
}

/// Mixed-radix strides of a grid with the first axis as the most significant digit.
///
/// # Errors
///
/// Returns a message when the grid size overflows `usize`.
fn strides(lengths: &[usize]) -> Result<Vec<usize>, String> {
    let mut strides = vec![0_usize; lengths.len()];
    let mut total = 1_usize;
    for position in (0..lengths.len()).rev() {
        strides[position] = total;
        total = total
            .checked_mul(lengths[position])
            .ok_or_else(|| "grid is too large for the adjacency index".to_owned())?;
    }
    Ok(strides)
}

/// Grid code of state `state` with parameter vector `values`.
///
/// # Errors
///
/// Returns a message when the width differs from the axis count or a value is off the grid.
fn grid_code(
    sorted: &[Vec<f64>],
    strides: &[usize],
    state: usize,
    values: &[f64],
) -> Result<usize, String> {
    if values.len() != sorted.len() {
        return Err(format!(
            "state {state} has {} values for {} axes",
            values.len(),
            sorted.len()
        ));
    }
    let mut code = 0_usize;
    for (position, &value) in values.iter().enumerate() {
        let digit = sorted[position]
            .binary_search_by(|probe| probe.total_cmp(&canonical(value)))
            .map_err(|_| {
                format!("state {state} parameter {position} = {value} is not on the grid")
            })?;
        code += digit * strides[position];
    }
    Ok(code)
}

impl Grid {
    /// Normalises the axes, locates every state on the grid and indexes the states by code.
    ///
    /// Each axis is sorted and deduplicated; the mixed-radix code of a state uses the first
    /// axis as the most significant digit, so the code order matches row-major enumeration.
    ///
    /// # Arguments
    ///
    /// * `axes` - Raw values of each axis.
    /// * `states` - Feasible parameter vectors to locate on the grid.
    ///
    /// # Errors
    ///
    /// Returns a message for missing axes, empty or non-finite axis values, a state of the
    /// wrong width, a value that is not a grid position, duplicate states, or a grid whose size
    /// overflows `usize`.
    fn new(axes: &[Vec<f64>], states: &[Vec<f64>]) -> Result<Self, String> {
        if axes.is_empty() {
            return Err("adjacent action space needs at least one parameter axis".to_owned());
        }
        if states.is_empty() {
            return Err("Online parameters contain no feasible states.".to_owned());
        }
        let sorted = sorted_axes(axes)?;
        let lengths: Vec<usize> = sorted.iter().map(Vec::len).collect();
        let strides = strides(&lengths)?;
        let codes = states
            .iter()
            .enumerate()
            .map(|(state, values)| grid_code(&sorted, &strides, state, values))
            .collect::<Result<Vec<usize>, String>>()?;
        let mut index: Vec<(usize, usize)> = codes
            .iter()
            .copied()
            .enumerate()
            .map(|(state, code)| (code, state))
            .collect();
        index.sort_unstable();
        if let Some(pair) = index.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(format!(
                "states {} and {} are duplicates",
                pair[0].1, pair[1].1
            ));
        }
        Ok(Self {
            lengths,
            strides,
            codes,
            index,
        })
    }

    /// Returns the state stored at a grid code, or `None` when that grid position is infeasible.
    fn lookup(&self, code: usize) -> Option<usize> {
        self.index
            .binary_search_by_key(&code, |&(stored, _)| stored)
            .ok()
            .map(|position| self.index[position].1)
    }

    /// Writes the action targets of `state` into `targets` in ascending order.
    ///
    /// The targets are the state itself and, for every axis, the feasible state one grid
    /// position below and one above; an infeasible neighbour is skipped, never replaced.
    ///
    /// # Arguments
    ///
    /// * `state` - Identifier of the state whose actions are requested.
    /// * `targets` - Buffer reused across calls; cleared first.
    fn neighbours(&self, state: usize, targets: &mut Vec<usize>) {
        targets.clear();
        targets.push(state);
        let code = self.codes[state];
        for (position, &length) in self.lengths.iter().enumerate() {
            let stride = self.strides[position];
            let coordinate = (code / stride) % length;
            if coordinate > 0 {
                targets.extend(self.lookup(code - stride));
            }
            if coordinate + 1 < length {
                targets.extend(self.lookup(code + stride));
            }
        }
        targets.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes() -> Vec<Vec<f64>> {
        vec![vec![1.0, 2.0], vec![10.0, 20.0, 30.0]]
    }

    fn adjacent(axes: &[Vec<f64>], states: Vec<Vec<f64>>) -> Result<QLearning, String> {
        let mut rng = Rng::new(9);
        QLearning::new_adjacent(axes, states, 10.0, &mut rng)
    }

    fn linked(controller: &QLearning, state: usize) -> Vec<usize> {
        controller.state(state).actions.clone()
    }

    /// Match the sorted target sets from v3 CreateStates on a dense grid of strides 3 and 1.
    #[test]
    fn adjacent_full_grid_matches_v3_target_sets() {
        let states = QLearning::grid_states(&axes(), |_| true);
        let controller = adjacent(&axes(), states).unwrap();
        let expected: &[&[usize]] = &[
            &[0, 1, 3],
            &[0, 1, 2, 4],
            &[1, 2, 5],
            &[0, 3, 4],
            &[1, 3, 4, 5],
            &[2, 4, 5],
        ];
        for (state, targets) in expected.iter().enumerate() {
            assert_eq!(linked(&controller, state), *targets, "state {state}");
        }
        assert!(
            controller
                .state(0)
                .q
                .iter()
                .all(|value| (0.005..0.01).contains(value))
        );
    }

    #[test]
    fn adjacent_policy_never_jumps_over_an_infeasible_hole() {
        let axes = vec![vec![1.0, 2.0, 3.0]];
        let controller = adjacent(&axes, vec![vec![1.0], vec![3.0]]).unwrap();
        assert_eq!(linked(&controller, 0), vec![0]);
        assert_eq!(linked(&controller, 1), vec![1]);
        assert_eq!(controller.stats().components, 2);
        assert_eq!(controller.stats().isolated, 2);
        let legacy = QLearning::new(vec![vec![1.0], vec![3.0]], 10.0, &mut Rng::new(9)).unwrap();
        assert_eq!(linked(&legacy, 0), vec![0, 1]);
    }

    #[test]
    fn singleton_axes_contribute_no_action() {
        let axes = vec![vec![5.0], vec![1.0, 2.0]];
        let controller = adjacent(&axes, QLearning::grid_states(&axes, |_| true)).unwrap();
        assert_eq!(linked(&controller, 0), vec![0, 1]);
        assert_eq!(linked(&controller, 1), vec![0, 1]);
    }

    #[test]
    fn unsorted_and_duplicate_axis_values_form_the_distinct_grid() {
        let axes = vec![vec![2.0, 1.0, 2.0], vec![10.0, 10.0]];
        let states = vec![vec![1.0, 10.0], vec![2.0, 10.0]];
        let controller = adjacent(&axes, states).unwrap();
        assert_eq!(linked(&controller, 0), vec![0, 1]);
        assert_eq!(controller.state(1).parameters, vec![2.0, 10.0]);
    }

    #[test]
    fn duplicate_states_and_off_grid_values_are_rejected() {
        let axes = vec![vec![1.0, 2.0]];
        assert!(adjacent(&axes, vec![vec![1.0], vec![1.0]]).is_err());
        assert!(adjacent(&axes, vec![vec![1.5]]).is_err());
        assert!(adjacent(&axes, vec![vec![f64::NAN]]).is_err());
        assert!(adjacent(&axes, vec![vec![1.0, 1.0]]).is_err());
    }

    #[test]
    fn empty_or_non_finite_inputs_are_rejected() {
        assert!(adjacent(&axes(), Vec::new()).is_err());
        assert!(adjacent(&[], vec![vec![1.0]]).is_err());
        assert!(adjacent(&[vec![]], vec![vec![1.0]]).is_err());
        assert!(adjacent(&[vec![f64::INFINITY]], vec![vec![f64::INFINITY]]).is_err());
    }

    #[test]
    fn isolated_states_keep_only_the_stay_action() {
        let axes = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let controller = adjacent(&axes, vec![vec![1.0], vec![2.0], vec![4.0]]).unwrap();
        let stats = controller.stats();
        assert_eq!(stats.isolated, 1);
        assert_eq!(stats.components, 2);
        assert_eq!(linked(&controller, 2), vec![2]);
    }

    #[test]
    fn degree_is_bounded_and_every_link_is_one_grid_step_on_a_holed_grid() {
        let axes = vec![
            vec![1.0, 2.0, 3.0],
            vec![0.5, 1.5, 2.5, 3.5],
            vec![7.0, 8.0],
            vec![0.1, 0.2, 0.3, 0.4, 0.5],
        ];
        let full = QLearning::grid_states(&axes, |_| true);
        let mut rng = Rng::new(21);
        let kept: Vec<Vec<f64>> = full.into_iter().filter(|_| rng.f64() < 0.6).collect();
        let controller = adjacent(&axes, kept.clone()).unwrap();
        let dims = axes.len();
        let position =
            |axis: usize, value: f64| axes[axis].iter().position(|&v| v == value).unwrap();
        for (index, state) in kept.iter().enumerate() {
            let actions = linked(&controller, index);
            assert!(actions.len() <= 2 * dims + 1);
            assert!(actions.contains(&index));
            for (other_index, other) in kept.iter().enumerate() {
                let moved: Vec<usize> = (0..dims)
                    .filter(|&axis| state[axis] != other[axis])
                    .collect();
                let expected = match moved.as_slice() {
                    [] => true,
                    [axis] => {
                        position(*axis, state[*axis]).abs_diff(position(*axis, other[*axis])) == 1
                    }
                    _ => false,
                };
                assert_eq!(
                    actions.contains(&other_index),
                    expected,
                    "state {index} -> {other_index}"
                );
            }
        }
    }

    #[test]
    fn large_grid_builds_with_bounded_actions_and_no_all_pairs_scan() {
        let axes: Vec<Vec<f64>> = (0..3).map(|_| (0..30).map(f64::from).collect()).collect();
        let controller = adjacent(&axes, QLearning::grid_states(&axes, |_| true)).unwrap();
        let stats = controller.stats();
        assert_eq!(stats.states, 27_000);
        assert_eq!(stats.max_actions, 7);
        assert_eq!(stats.components, 1);
        assert!(stats.actions <= 7 * stats.states);
    }

    #[test]
    fn overflowing_grid_is_rejected_without_allocating_it() {
        let axes: Vec<Vec<f64>> = (0..8).map(|_| (0..300).map(f64::from).collect()).collect();
        assert!(adjacent(&axes, vec![vec![0.0; 8]]).is_err());
    }

    #[test]
    fn legacy_graph_keeps_its_stats_and_unrestricted_links() {
        let legacy = QLearning::new(
            QLearning::grid_states(&axes(), |_| true),
            10.0,
            &mut Rng::new(9),
        )
        .unwrap();
        let stats = legacy.stats();
        assert_eq!(stats.states, 6);
        assert_eq!(stats.components, 1);
        assert_eq!(linked(&legacy, 0), vec![0, 1, 2, 3]);
    }
}
