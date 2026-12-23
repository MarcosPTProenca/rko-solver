//! Stagnation schedule deciding when the BRKGA-CS community step runs.
//!
//! Objective:
//! - Track consecutive non-improving generations and decide, per `CommunityRule`, whether the
//!   legacy or the RKO 3.0 community step is due.
//!
//! Technical approach:
//! - `observe(improved)` resets the stagnation count on a strict improvement and increments it
//!   otherwise.
//! - Legacy: due on the first generation and every tenth stagnant generation, when at least two
//!   elites exist. V3: due on any improvement and after more than `STAGNATION_LIMIT` stagnant
//!   generations, and `reset` restarts the count after a v3 step.
//!
//! Flow (pseudocode):
//! 1. After each ranking, call `observe(improved)`.
//! 2. Legacy: check `legacy_due(elite)` before offspring are ranked.
//! 3. V3: check `v3_due()` after `observe`; after the step, call `reset()`.
//!
//! Important criteria:
//! - Each rule answers `false` for the other rule's trigger, so the legacy schedule is untouched.
//!
//! Inputs/Outputs:
//! - Input: a `CommunityRule`, per-generation improvement flags and the elite count.
//! - Output: boolean trigger decisions.

use super::brkga_cs_community::{CommunityRule, STAGNATION_LIMIT};

/// Stagnation counter deciding when the community step runs under each rule.
#[derive(Clone, Copy, Debug)]
pub struct CommunityClock {
    rule: CommunityRule,
    stagnation: usize,
}

impl CommunityClock {
    /// Starts a schedule with no stagnant generations.
    ///
    /// # Arguments
    ///
    /// * `rule` - Community schedule in effect for the search.
    ///
    /// # Returns
    ///
    /// A clock whose stagnation counter is zero.
    pub fn new(rule: CommunityRule) -> Self {
        Self {
            rule,
            stagnation: 0,
        }
    }

    /// Legacy trigger, evaluated before the offspring are ranked: the first generation, every
    /// tenth stagnant generation, and only when at least two elites exist.
    ///
    /// # Arguments
    ///
    /// * `elite` - Number of elite slots of the current generation.
    ///
    /// # Returns
    ///
    /// `true` when the legacy rule is active and the community step is due.
    pub fn legacy_due(&self, elite: usize) -> bool {
        self.rule == CommunityRule::Legacy
            && elite > 1
            && (self.stagnation == 0 || self.stagnation.is_multiple_of(10))
    }

    /// Records the outcome of a generation: zero after an improvement, otherwise one more
    /// stagnant generation.
    ///
    /// # Arguments
    ///
    /// * `improved` - Whether the generation strictly improved the incumbent.
    pub fn observe(&mut self, improved: bool) {
        self.stagnation = if improved { 0 } else { self.stagnation + 1 };
    }

    /// V3 trigger, evaluated after `observe`: an improvement in this generation or more than
    /// `STAGNATION_LIMIT` stagnant generations since the last community step.
    ///
    /// # Returns
    ///
    /// `true` when the v3 rule is active and the community step is due.
    pub fn v3_due(&self) -> bool {
        self.rule == CommunityRule::V3
            && (self.stagnation == 0 || self.stagnation > STAGNATION_LIMIT)
    }

    /// Restarts the stagnation count after a v3 community step.
    pub fn reset(&mut self) {
        self.stagnation = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_fires_on_improvement_and_after_eleven_stagnant_generations() {
        let mut clock = CommunityClock::new(CommunityRule::V3);
        clock.observe(true);
        assert!(clock.v3_due());
        clock.reset();
        for _ in 0..STAGNATION_LIMIT {
            clock.observe(false);
            assert!(!clock.v3_due());
        }
        clock.observe(false);
        assert!(clock.v3_due());
        clock.reset();
        clock.observe(false);
        assert!(!clock.v3_due());
    }

    #[test]
    fn legacy_fires_on_every_tenth_stagnant_generation_and_never_under_v3() {
        let mut clock = CommunityClock::new(CommunityRule::Legacy);
        assert!(clock.legacy_due(4));
        assert!(!clock.legacy_due(1));
        clock.observe(false);
        assert!(!clock.legacy_due(4));
        for _ in 0..9 {
            clock.observe(false);
        }
        assert!(clock.legacy_due(4));
        assert!(!clock.v3_due());
        let mut v3 = CommunityClock::new(CommunityRule::V3);
        v3.observe(true);
        assert!(!v3.legacy_due(4));
    }
}
