//! Unit tests of the cross-setting validation and defaults of the native run configuration.
//!
//! Objective:
//! - Pin the default configuration and the portfolio rules that reject incompatible options.
//!
//! Technical approach:
//! - Each test builds a `Config` or `Spec` list and asserts the validation outcome.
//!
//! Flow (pseudocode):
//! 1. Construct the configuration under test.
//! 2. Run the validation or inspect the default value.
//! 3. Assert the outcome.
//!
//! Important criteria:
//! - Defaults must keep the legacy behaviour.
//!
//! Inputs/Outputs:
//! - Input: scripted configurations and portfolios.
//! - Output: assertions on validation results.

use super::*;

fn valid() -> Config {
    Config {
        seed: 1,
        ..Config::default()
    }
}

fn message(config: &Config) -> String {
    match config.validate() {
        Err(EngineError::Invalid(text)) => text,
        other => panic!("expected an invalid configuration, got {other:?}"),
    }
}

#[test]
fn accepts_the_boundaries() {
    let mut config = valid();
    config.time_limit = MAX_TIME_LIMIT;
    config.pool_size = MAX_POOL_SIZE;
    config.ls_strategy = 2;
    config.max_evaluations = Some(u64::MAX);
    assert!(config.validate().is_ok());
}

#[test]
fn rejects_times_that_would_overflow_a_duration() {
    for value in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        1e300,
        MAX_TIME_LIMIT * 1.0001,
    ] {
        let mut config = valid();
        config.time_limit = value;
        assert!(message(&config).contains("time_limit"), "{value}");
    }
}

#[test]
fn rejects_bad_strategy_pool_and_limit() {
    let mut config = valid();
    config.ls_strategy = 3;
    assert!(message(&config).contains("ls_strategy"));
    let mut config = valid();
    config.pool_size = 0;
    assert!(message(&config).contains("pool_size"));
    config.pool_size = MAX_POOL_SIZE + 1;
    assert!(message(&config).contains("pool_size"));
    let mut config = valid();
    config.max_evaluations = Some(0);
    assert!(message(&config).contains("max_evaluations"));
}
