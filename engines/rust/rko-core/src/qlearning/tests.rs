use super::*;

fn axes() -> Vec<Vec<f64>> {
    vec![vec![1.0, 2.0], vec![10.0, 20.0, 30.0]]
}

#[test]
fn grid_enumeration_is_row_major_and_filtered() {
    let all = QLearning::grid_states(&axes(), |_| true);
    assert_eq!(all.len(), 6);
    assert_eq!(all[0], vec![1.0, 10.0]);
    assert_eq!(all[1], vec![1.0, 20.0]);
    assert_eq!(all[3], vec![2.0, 10.0]);
    let kept = QLearning::grid_states(&axes(), |state| state[0] * 10.0 <= state[1]);
    assert_eq!(kept.len(), 5);
}

#[test]
fn actions_connect_distance_at_most_one() {
    let mut rng = Rng::new(1);
    let states = QLearning::grid_states(&axes(), |_| true);
    let controller = QLearning::new(states, 10.0, &mut rng).unwrap();
    let first = controller.state(0);
    assert_eq!(first.actions, vec![0, 1, 2, 3]);
    assert!(first.q.iter().all(|value| (0.005..0.01).contains(value)));
    assert!(QLearning::new(Vec::new(), 1.0, &mut rng).is_err());
}

#[test]
fn update_moves_greedy_action_to_rewarded_one() {
    let mut rng = Rng::new(2);
    let states = QLearning::grid_states(&axes(), |_| true);
    let mut controller = QLearning::new(states, 10.0, &mut rng).unwrap();
    let schedule = controller.schedule_at(0.0, 0.0);
    controller.update(0, 2, 1.0, schedule);
    assert_eq!(controller.state(0).max_action, 2);
    assert!(controller.state(0).max_q > 0.5);
}

#[test]
fn schedule_decays_learning_and_restarts_epsilon() {
    let mut rng = Rng::new(3);
    let states = QLearning::grid_states(&axes(), |_| true);
    let mut controller = QLearning::new(states, 10.0, &mut rng).unwrap();
    let start = controller.schedule_at(0.0, 0.0);
    assert!((start.epsilon - 1.0).abs() < 1e-12);
    assert!((start.learning - 1.0).abs() < 1e-12);
    let late = controller.schedule_at(9.5, 0.95);
    assert!((late.learning - 0.145).abs() < 1e-9);
    assert!(late.epsilon <= 1.0 && late.epsilon >= 0.1);
}

fn trace(horizon: f64, progress_schedule: bool) -> Vec<f64> {
    let mut rng = Rng::new(3);
    let states = QLearning::grid_states(&axes(), |_| true);
    let mut controller = QLearning::new(states, horizon, &mut rng)
        .unwrap()
        .with_progress_schedule(progress_schedule);
    (0..=20)
        .map(|step| {
            let share = f64::from(step) / 20.0;
            controller.schedule_at(horizon * share, share).epsilon
        })
        .collect()
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (left, right) in actual.iter().zip(expected) {
        assert!((left - right).abs() < 1e-9, "{actual:?} != {expected:?}");
    }
}

const PROGRESS_TRACE: [f64; 21] = [
    1.0, 0.55, 0.9, 0.5, 0.8, 0.45, 0.7, 0.4, 0.6, 0.35, 0.5, 0.3, 0.4, 0.25, 0.3, 0.2, 0.2, 0.15,
    0.1, 0.1, 0.1,
];

#[test]
fn progress_schedule_is_the_same_for_every_horizon() {
    for horizon in [2.0, 10.0, 100.0] {
        assert_close(&trace(horizon, true), &PROGRESS_TRACE);
    }
}

#[test]
fn progress_schedule_follows_evaluation_counts_without_a_clock() {
    let mut rng = Rng::new(3);
    let states = QLearning::grid_states(&axes(), |_| true);
    let mut controller = QLearning::new(states, 1000.0, &mut rng)
        .unwrap()
        .with_progress_schedule(true);
    let counted: Vec<f64> = (0..=20)
        .map(|step| {
            controller
                .schedule_at(0.0, f64::from(step * 20) / 400.0)
                .epsilon
        })
        .collect();
    assert_close(&counted, &PROGRESS_TRACE);
    assert!((controller.schedule_at(0.0, 1.0).learning - 0.1).abs() < 1e-12);
    assert!((controller.schedule_at(0.0, 7.0).learning - 0.1).abs() < 1e-12);
}

#[test]
fn legacy_schedule_keeps_the_whole_second_window() {
    let two = trace(2.0, false);
    assert_close(&two[..10], &[1.0; 10]);
    assert_close(&two[10..20], &[0.9; 10]);
    assert_close(
        &trace(10.0, false),
        &[
            1.0, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.2,
            0.2, 0.1, 0.1, 0.1,
        ],
    );
    assert_close(&trace(100.0, false), &PROGRESS_TRACE);
}

#[test]
fn reward_rules() {
    assert_eq!(QLearning::progress_reward(10.0, 9.0), 1.0);
    assert_eq!(QLearning::progress_reward(10.0, 10.0), 0.0);
    assert_eq!(QLearning::progress_reward(0.0, 0.0), 0.0);
    assert!(QLearning::progress_reward(10.0, 1000.0) >= -1.0);
    assert!(QLearning::progress_reward(-100.0, -50.0) < 0.0);
    assert_eq!(QLearning::progress_reward(0.0, 5.0), -1.0);
    assert_eq!(QLearning::progress_reward(1e308, -1e308), 1.0);
    assert_eq!(QLearning::progress_reward(-1e308, 1e308), -1.0);
}

#[test]
fn penalty_does_not_depend_on_cost_scale() {
    let small = QLearning::progress_reward(1e-6, 1.5e-6);
    let large = QLearning::progress_reward(1e6, 1.5e6);
    assert!((small - large).abs() < 1e-12);
    assert!((small + 1.0 / 3.0).abs() < 1e-12);
    let legacy_small = QLearning::relative_reward(1e-6, 1.5e-6);
    assert!((legacy_small + 5e-7).abs() < 1e-12);
}

#[test]
fn legacy_reward_keeps_the_fixed_scale() {
    assert_eq!(QLearning::relative_reward(0.0, 0.5), -0.5);
    assert!((QLearning::relative_reward(1.0, 3.0) + 2.0 / 3.0).abs() < 1e-12);
    let mut rng = Rng::new(3);
    let states = QLearning::grid_states(&axes(), |_| true);
    let controller = QLearning::new(states, 1.0, &mut rng)
        .unwrap()
        .with_progress_schedule(false);
    assert_eq!(controller.reward(0.0, 0.5), -0.5);
}

#[test]
fn binary_reward_is_one_only_for_strict_improvement() {
    assert_eq!(QLearning::binary_epoch_reward(10.0, 9.0), 1.0);
    assert_eq!(QLearning::binary_epoch_reward(10.0, 10.0), 0.0);
    assert_eq!(QLearning::binary_epoch_reward(10.0, 11.0), 0.0);
    assert_eq!(QLearning::binary_epoch_reward(10.0, 1000.0), 0.0);
}

#[test]
fn binary_reward_ranks_negative_and_zero_objectives_by_difference_sign() {
    assert_eq!(QLearning::binary_epoch_reward(-3.0, -5.0), 1.0);
    assert_eq!(QLearning::binary_epoch_reward(-5.0, -3.0), 0.0);
    assert_eq!(QLearning::binary_epoch_reward(0.0, -1.0), 1.0);
    assert_eq!(QLearning::binary_epoch_reward(0.0, 0.0), 0.0);
    assert_eq!(QLearning::binary_epoch_reward(0.0, 1.0), 0.0);
    assert_eq!(QLearning::binary_epoch_reward(1e-300, 0.0), 1.0);
}

#[test]
fn binary_mode_replaces_the_penalty_and_keeps_the_magnitude_default() {
    let mut rng = Rng::new(3);
    let states = QLearning::grid_states(&axes(), |_| true);
    let magnitude = QLearning::new(states.clone(), 1.0, &mut rng)
        .unwrap()
        .with_progress_schedule(true);
    let binary = QLearning::new(states, 1.0, &mut rng)
        .unwrap()
        .with_progress_schedule(true)
        .with_binary_reward(true);
    assert!((magnitude.reward(1.0, 1.5) + 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(binary.reward(1.0, 1.5), 0.0);
    assert_eq!(binary.reward(1.0, 0.5), 1.0);
    assert_eq!(binary.reward(1.0, 1.0), 0.0);
}

fn improvement_controller(horizon: f64) -> QLearning {
    let mut rng = Rng::new(5);
    let states = QLearning::grid_states(&axes(), |_| true);
    QLearning::new(states, horizon, &mut rng)
        .unwrap()
        .with_improvement_schedule(true)
}

#[test]
fn improvement_schedule_starts_at_the_documented_ceiling() {
    let mut controller = improvement_controller(10.0);
    assert!((controller.schedule_at(0.0, 0.0).epsilon - 0.95).abs() < 1e-12);
}

#[test]
fn improvement_schedule_table_driven_epoch_trajectories() {
    let cases = [
        (10.0, 9.0, 0.855),
        (10.0, 9.5, 0.9025),
        (10.0, 1.0, 0.855),
        (10.0, 10.0, 0.95),
        (10.0, 12.0, 0.95),
        (-10.0, -11.0, 0.855),
        (-10.0, -10.5, 0.9025),
        (0.0, -1.0, 0.855),
        (0.0, 1.0, 0.95),
        (1e308, -1e308, 0.855),
    ];
    for (previous, candidate, expected) in cases {
        let mut controller = improvement_controller(10.0);
        controller.observe_epoch(previous, candidate);
        let epsilon = controller.schedule_at(0.0, 0.0).epsilon;
        assert!(
            (epsilon - expected).abs() < 1e-9,
            "{previous} -> {candidate}: {epsilon}"
        );
    }
}

#[test]
fn improvement_schedule_compounds_and_never_falls_below_the_floor() {
    let mut controller = improvement_controller(10.0);
    let mut previous = 10.0;
    let mut last = 0.95;
    for _ in 0..200 {
        let candidate = previous - 1.0;
        controller.observe_epoch(previous, candidate);
        previous = candidate;
        let epsilon = controller.schedule_at(0.0, 0.0).epsilon;
        assert!(epsilon <= last && epsilon >= 0.1);
        last = epsilon;
    }
    assert!((last - 0.1).abs() < 1e-12);
}

#[test]
fn improvement_schedule_ignores_nonfinite_pairs() {
    let mut controller = improvement_controller(10.0);
    controller.observe_epoch(f64::NAN, 1.0);
    controller.observe_epoch(10.0, f64::INFINITY);
    controller.observe_epoch(f64::NEG_INFINITY, 1.0);
    let epsilon = controller.schedule_at(0.0, 0.0).epsilon;
    assert!(epsilon.is_finite());
    assert!((epsilon - 0.95).abs() < 1e-12);
}

#[test]
fn improvement_schedule_keeps_linear_learning_decay_and_discount() {
    let mut controller = improvement_controller(10.0);
    controller.observe_epoch(10.0, 9.0);
    let late = controller.schedule_at(0.0, 0.95);
    assert!((late.learning - 0.145).abs() < 1e-9);
    assert_eq!(late.discount, 0.8);
    assert!((controller.schedule_at(0.0, 7.0).learning - 0.1).abs() < 1e-12);
}

#[test]
fn improvement_schedule_leaves_the_reward_policy_unchanged() {
    let mut controller = improvement_controller(10.0);
    controller.observe_epoch(10.0, 1.0);
    assert_eq!(
        controller.reward(0.0, 0.5),
        QLearning::relative_reward(0.0, 0.5)
    );
}

#[test]
fn default_schedule_ignores_epoch_observations() {
    let mut rng = Rng::new(5);
    let states = QLearning::grid_states(&axes(), |_| true);
    let mut controller = QLearning::new(states, 10.0, &mut rng).unwrap();
    let before = controller.schedule_at(0.0, 0.0).epsilon;
    controller.observe_epoch(10.0, 9.0);
    assert_eq!(controller.schedule_at(0.0, 0.0).epsilon, before);
}

#[test]
fn improvement_schedule_branch_selection_is_seed_deterministic() {
    let draw = |seed: u64| -> Vec<usize> {
        let mut rng = Rng::new(seed);
        let controller = improvement_controller(10.0);
        (0..50)
            .map(|_| controller.choose_action(0, 0.1, &mut rng))
            .collect()
    };
    assert_eq!(draw(9), draw(9));
    assert!(draw(9).iter().all(|&action| action < 4));
}

#[test]
fn improvement_schedule_caps_the_whole_epoch_gain_once() {
    let mut controller = improvement_controller(10.0);
    controller.observe_epoch(100.0, 86.49);
    let epsilon = controller.schedule_at(0.0, 0.0).epsilon;
    assert!((epsilon - 0.855).abs() < 1e-9, "{epsilon}");
}
