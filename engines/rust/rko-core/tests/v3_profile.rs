//! Integration tests for the opt-in RKO v3 parameter profile (#267).
//!
//! Objective:
//! - Verify `ParameterProfile::Default` parity, `ParameterProfile::V3` offline/online state
//!   validity, adjacent action graph construction, explicit rejection of unsupported methods,
//!   caller override precedence, budget/cancellation compliance, and single-worker determinism.
//!
//! Technical approach:
//! - Exercise `rko_core::presets::spec_for_profile`, `spec_with_override`, and
//!   `portfolio_for_profile` directly and through `rko_core::engine::run_portfolio`.
//!
//! Flow (pseudocode):
//! 1. Check profile parsing and `Default` bit-for-bit equality with `presets::spec`.
//! 2. Validate every supported algorithm under `V3` (both offline and adaptive) and verify
//!    `MultiStart` and adaptive `EILS` are explicitly rejected.
//! 3. Check override precedence and invalid-override rejection.
//! 4. Run `run_portfolio` with `portfolio_for_profile(V3, true)` verifying exact budgets,
//!    seeded determinism, and independent objective verification.
//!
//! Important criteria:
//! - Default profile and golden runs must remain completely unaltered.
//!
//! Inputs/Outputs:
//! - Input: synthetic sphere problem and algorithm enum variants.
//! - Output: deterministic test assertions.

use rko_core::config::Config;
use rko_core::engine::run_portfolio;
use rko_core::mh::Algorithm;
use rko_core::presets::{
    DEFAULT_PORTFOLIO, ParameterProfile, portfolio, portfolio_for_profile, spec, spec_for_profile,
    spec_with_override,
};
use rko_core::problem::Problem;
use rko_core::qlearning::ActionSpace;
use std::str::FromStr;

struct Sphere {
    dim: usize,
}

impl Problem for Sphere {
    fn dimension(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, keys: &[f64]) -> f64 {
        keys.iter().map(|x| (x - 0.5) * (x - 0.5)).sum()
    }
}

#[test]
fn profile_parses_and_rejects_unknown_names() {
    assert_eq!(
        ParameterProfile::from_str("default"),
        Ok(ParameterProfile::Default)
    );
    assert_eq!(ParameterProfile::from_str("v3"), Ok(ParameterProfile::V3));
    assert!(ParameterProfile::from_str("v2").is_err());
    assert!(ParameterProfile::from_str("").is_err());
}

#[test]
fn default_profile_matches_existing_presets_exactly() {
    for algorithm in DEFAULT_PORTFOLIO {
        for adaptive in [false, true] {
            let legacy = spec(algorithm, adaptive);
            let prof = spec_for_profile(algorithm, adaptive, ParameterProfile::Default)
                .expect("default profile must succeed");
            assert_eq!(legacy.offline, prof.offline);
            assert_eq!(legacy.states, prof.states);
            assert_eq!(legacy.adaptive, prof.adaptive);
            assert_eq!(legacy.action_space, prof.action_space);
        }
    }
    let legacy_port = portfolio();
    let prof_port = portfolio_for_profile(ParameterProfile::Default, true);
    assert_eq!(legacy_port.len(), prof_port.len());
    for (a, b) in legacy_port.iter().zip(prof_port.iter()) {
        assert_eq!(a.algorithm, b.algorithm);
        assert_eq!(a.offline, b.offline);
        assert_eq!(a.states, b.states);
    }
}

#[test]
fn v3_profile_validates_all_supported_methods_and_rejects_unsupported() {
    assert!(spec_for_profile(Algorithm::MultiStart, false, ParameterProfile::V3).is_err());
    assert!(spec_for_profile(Algorithm::MultiStart, true, ParameterProfile::V3).is_err());
    assert!(spec_for_profile(Algorithm::Eils, true, ParameterProfile::V3).is_err());
    assert!(spec_for_profile(Algorithm::Eils, false, ParameterProfile::V3).is_ok());

    let supported = [
        Algorithm::Sa,
        Algorithm::Ils,
        Algorithm::Vns,
        Algorithm::Lns,
        Algorithm::Brkga,
        Algorithm::BrkgaCs,
        Algorithm::Pso,
        Algorithm::Ga,
        Algorithm::Grasp,
        Algorithm::Ipr,
        Algorithm::De,
        Algorithm::Ts,
        Algorithm::Eda,
        Algorithm::Acor,
        Algorithm::Ails2,
        Algorithm::Alns,
    ];
    for algorithm in supported {
        let offline = spec_for_profile(algorithm, false, ParameterProfile::V3)
            .expect("v3 offline spec must validate");
        assert!(!offline.adaptive);
        assert_eq!(offline.action_space, ActionSpace::Unrestricted);

        let adaptive = spec_for_profile(algorithm, true, ParameterProfile::V3)
            .expect("v3 adaptive spec must validate");
        if algorithm == Algorithm::Ipr {
            assert!(!adaptive.adaptive);
            assert_eq!(adaptive.action_space, ActionSpace::Unrestricted);
        } else {
            assert!(adaptive.adaptive);
            assert!(!adaptive.states.is_empty());
            assert!(matches!(
                adaptive.action_space,
                ActionSpace::Adjacent { .. }
            ));
        }
    }
}

#[test]
fn override_precedence_and_validation() {
    let custom = [0.08, 0.25];
    let spec = spec_with_override(Algorithm::Ils, false, ParameterProfile::V3, Some(&custom))
        .expect("valid override must succeed");
    assert_eq!(spec.offline, custom);

    let invalid = [0.40, 0.10];
    assert!(
        spec_with_override(Algorithm::Ils, false, ParameterProfile::V3, Some(&invalid)).is_err()
    );
}

#[test]
fn v3_portfolio_is_deterministic_budget_exact_and_verifiable() {
    let problem = Sphere { dim: 10 };
    let specs = portfolio_for_profile(ParameterProfile::V3, true);
    let config = Config {
        time_limit: 60.0,
        seed: 42,
        threads: Some(1),
        max_evaluations: Some(150),
        ..Config::default()
    };
    let first = run_portfolio(&problem, &specs, &config).expect("first run must succeed");
    let second = run_portfolio(&problem, &specs, &config).expect("second run must succeed");
    assert_eq!(first.best_cost.to_bits(), second.best_cost.to_bits());
    assert_eq!(first.best_keys, second.best_keys);
    let total_evals: u64 = first.reports.iter().map(|r| r.evaluations).sum();
    assert_eq!(total_evals, 1_500);
    let verified = problem.evaluate(&first.best_keys);
    assert!((verified - first.best_cost).abs() <= 1e-12);
}
