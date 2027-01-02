//! Temporary and unapproved Markdown files.
//!
//! Objective: keep session notes and scratch documents out of version control.
//!
//! Approach: reject tracked files in `temp_docs/` and compare added or renamed Markdown files with
//! an allowlist.
//!
//! Flow: list tracked scratch files, list the added Markdown of the index or of a base-to-HEAD
//! diff, drop the approved paths, report the rest.
//!
//! Criteria: documents that already exist never fail. Root policy documents are also approved by
//! name in any directory.
//!
//! Inputs/outputs: the repository and the comparison in; unapproved paths out.

use crate::repository::Repository;
use crate::{Report, Result};

const SCRATCH: &str = "temp_docs/";
const SCRATCH_README: &str = "temp_docs/README.md";
const ALLOWED: [&str; 56] = [
    "research/cpp-reference/README.md",
    "README.md",
    "AGENTS.md",
    "AGENTS.override.md",
    "CLAUDE.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "LICENSE",
    "LICENSE.md",
    "docs/SUMMARY.md",
    "docs/installation.md",
    "docs/native-cli.md",
    "docs/native-problems.md",
    "docs/coding-agents.md",
    "docs/migration.md",
    "docs/local-search-budgets.md",
    "docs/references.md",
    "docs/scientific-qualification.md",
    "docs/scientific-qualification-pr-template.md",
    "docs/declarative-decoder.md",
    "docs/declarative-decoder-adr.md",
    "docs/declarative-ir-spec.md",
    "docs/ir_compilation.md",
    "docs/numba-decoders.md",
    ".github/pull_request_template.md",
    "skills/rko-evolve/SKILL.md",
    "skills/rko-problem/SKILL.md",
    "benchmarks/adjacent_qlearning/protocol.md",
    "benchmarks/acor_variants/protocol.md",
    "benchmarks/de_variants/protocol.md",
    "benchmarks/external_baselines/protocol.md",
    "benchmarks/chaos_local_search/protocol.md",
    "benchmarks/confirmation_study/table.md",
    "benchmarks/binary_epoch_reward/protocol.md",
    "benchmarks/blend_crossover/protocol.md",
    "benchmarks/improvement_schedule/protocol.md",
    "benchmarks/landscape/protocol.md",
    "benchmarks/multiobjective/protocol.md",
    "benchmarks/key_precision/protocol.md",
    "benchmarks/nm_budget/protocol.md",
    "benchmarks/nm_exchange/protocol.md",
    "benchmarks/pool_credit/protocol.md",
    "benchmarks/prefill_collision/protocol.md",
    "benchmarks/qtable_warmstart/protocol.md",
    "benchmarks/reflected_boundary/protocol.md",
    "benchmarks/restart_cycles/protocol.md",
    "benchmarks/replacement_policy/protocol.md",
    "benchmarks/v3_portfolio/protocol.md",
    "benchmarks/v3_portfolio/followup/protocol.md",
    "benchmarks/shake_moves/protocol.md",
    "benchmarks/swap_neighborhood/protocol.md",
    "benchmarks/rvnd_orchestration/protocol.md",
    "benchmarks/multiplicity/protocol.md",
    "benchmarks/v3_profile/protocol.md",
];

/// Changes that the gate compares with the allowlist.
pub enum Change<'a> {
    /// Files added to the index.
    Staged,
    /// Files added between a base revision and HEAD.
    Since(&'a str),
    /// No comparison; only tracked scratch files are checked.
    None,
}

/// Check a repository for unapproved documents.
pub fn check(repository: &Repository, change: &Change<'_>) -> Result<Report> {
    let tracked = repository.git(&["ls-files", "--", SCRATCH])?;
    let stray: Vec<String> = tracked
        .lines()
        .filter(|path| *path != SCRATCH_README)
        .map(str::to_string)
        .collect();
    if !stray.is_empty() {
        let title = "Document noise gate failed: temp_docs/ is untracked scratch space; \
                     move a real document out of it";
        return Ok(Report::fail(title, &stray));
    }
    let noise = unapproved(&added_files(repository, change)?);
    if noise.is_empty() {
        return Ok(Report::pass("Document noise gate: OK"));
    }
    let title = "Document noise gate failed: keep session notes in temp_docs/, or add a maintained \
                 document to ALLOWED in xtask/src/document_noise.rs";
    Ok(Report::fail(title, &noise))
}

fn added_files(repository: &Repository, change: &Change<'_>) -> Result<String> {
    let compared = match change {
        Change::Staged => "--cached".to_string(),
        Change::Since(base) => format!("{base}...HEAD"),
        Change::None => return Ok(String::new()),
    };
    repository.git(&[
        "diff",
        "--no-ext-diff",
        "--diff-filter=AR",
        "--name-only",
        &compared,
    ])
}

/// Keep the Markdown paths of a listing that are outside the allowlist.
pub fn unapproved(listing: &str) -> Vec<String> {
    let mut noise: Vec<String> = listing
        .lines()
        .filter(|path| path.ends_with(".md") && !path.starts_with(SCRATCH) && !is_allowed(path))
        .map(str::to_string)
        .collect();
    noise.sort();
    noise
}

fn is_allowed(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    path == "VISION.md" || ALLOWED.contains(&path) || ALLOWED.contains(&name)
}
