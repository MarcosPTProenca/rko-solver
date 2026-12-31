//! Precision-only diagnostics of one sample of chromosomes.
//!
//! Objective:
//! - Count what a view changes in ties, decoded solutions, objective, incremental scoring,
//!   neutral moves and key geometry.
//!
//! Technical approach:
//! - Every arm sees the same chromosomes, swaps and perturbed genes.
//! - A view is scored by its own keys, so no `f64` cost is attached to quantized keys.
//!
//! Flow (pseudocode):
//! 1. For each chromosome build the view and compare distinct values, phenotype and objective.
//! 2. Probe fixed random swaps and single-key moves.
//! 3. Compare distances of consecutive chromosomes.
//!
//! Important criteria:
//! - Phenotypes are canonical: an undirected tour, an assignment, a selection, or for a
//!   continuous problem an objective equal within a relative `1e-6`.
//!
//! Inputs/Outputs:
//! - Input: a subject and a flat row-major sample.
//! - Output: one `Report` per arm.

use crate::instance::Instance;
use crate::quantize::{ARMS, Arm};
use crate::{mdkp, qap, tsp};
use rko_core::problem::{Problem, Rastrigin, Tsp};
use rko_core::rng::Rng;

/// Perturbations of the neutral-move probe.
pub const DELTAS: [f64; 2] = [0.05, 0.000_001];

const SWAPS: usize = 8;
const MOVES: usize = 4;
const CONTINUOUS_TOLERANCE: f64 = 1e-6;

/// One problem under diagnosis.
pub enum Subject {
    /// A paper-set instance with its independent verifier, and the core evaluator of a tour.
    Paper(Box<Instance>, Option<Tsp>),
    /// Continuous control.
    Continuous(Rastrigin),
}

/// Canonical decoded solution of one key vector.
#[derive(Debug)]
pub enum Phenotype {
    /// A tour, assignment or selection.
    Discrete(Vec<usize>),
    /// Objective of a continuous problem.
    Continuous(f64),
}

impl Phenotype {
    /// Whether two decoded solutions are the same.
    #[must_use]
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Discrete(left), Self::Discrete(right)) => left == right,
            (Self::Continuous(left), Self::Continuous(right)) => {
                relative(*left, *right) <= CONTINUOUS_TOLERANCE
            }
            _ => false,
        }
    }
}

/// Counters of one arm over one sample.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// Chromosomes compared.
    pub chromosomes: u64,
    /// Chromosomes with fewer distinct key values than their `f64` original.
    pub collided: u64,
    /// Chromosomes whose phenotype changed.
    pub phenotype_changes: u64,
    /// Chromosomes whose objective changed.
    pub objective_changes: u64,
    /// Largest relative objective difference.
    pub max_objective_difference: f64,
    /// Swaps scored by the exact incremental path.
    pub exact_swaps: u64,
    /// Swaps probed.
    pub swaps: u64,
    /// Neutral single-key moves per perturbation.
    pub neutral: [u64; 2],
    /// Single-key moves probed per perturbation.
    pub moves: u64,
    /// Original keys outside `[0, 1)`, which every lossy view clamps.
    pub outside_domain: u64,
    /// Largest absolute per-key error.
    pub max_key_error: f64,
    /// Largest relative error of the L2 distance between consecutive chromosomes.
    pub max_l2_error: f64,
    /// Largest relative error of the cosine dissimilarity between consecutive chromosomes.
    pub max_cosine_error: f64,
}

fn relative(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(1.0)
}

/// Rotates a cyclic tour to start at city zero and fixes its direction.
#[must_use]
pub fn canonical_tour(tour: &[usize]) -> Vec<usize> {
    let size = tour.len();
    let start = tour.iter().position(|&city| city == 0).unwrap_or(0);
    let forward = tour[(start + 1) % size] <= tour[(start + size - 1) % size];
    (0..size)
        .map(|step| {
            let offset = if forward { step } else { size - step };
            tour[(start + offset) % size]
        })
        .collect()
}

impl Subject {
    /// Builds a paper-set subject, adding the core tour evaluator for TSP.
    #[must_use]
    pub fn paper(instance: Instance) -> Self {
        let tour = match &instance {
            Instance::Tsp(problem) => Some(Tsp::new(&problem.instance().coords)),
            _ => None,
        };
        Self::Paper(Box::new(instance), tour)
    }

    /// The problem that scores keys.
    #[must_use]
    pub fn problem(&self) -> &dyn Problem {
        match self {
            Self::Paper(instance, _) => instance.problem(),
            Self::Continuous(problem) => problem,
        }
    }

    /// Decodes the canonical phenotype of `keys`.
    #[must_use]
    pub fn phenotype(&self, keys: &[f64]) -> Phenotype {
        match self {
            Self::Continuous(problem) => Phenotype::Continuous(problem.evaluate(keys)),
            Self::Paper(instance, _) => Phenotype::Discrete(match instance.as_ref() {
                Instance::Tsp(_) => canonical_tour(&tsp::decode_tour(keys)),
                Instance::Qap(_) => qap::decode_assignment(keys),
                Instance::Mdkp(..) => mdkp::decode_selection(keys)
                    .into_iter()
                    .map(usize::from)
                    .collect(),
            }),
        }
    }

    fn exact_swaps(&self, keys: &[f64], pairs: &[(usize, usize)]) -> (u64, u64) {
        let Self::Paper(_, Some(tour)) = self else {
            return (0, 0);
        };
        let Some(state) = tour.incremental(keys) else {
            return (0, 0);
        };
        let exact = pairs
            .iter()
            .filter(|&&(i, j)| state.is_delta(keys, &[(i, keys[j]), (j, keys[i])]))
            .count();
        (exact as u64, pairs.len() as u64)
    }
}

fn distinct(keys: &[f64], scratch: &mut Vec<u64>) -> usize {
    scratch.clear();
    scratch.extend(keys.iter().map(|key| key.to_bits()));
    scratch.sort_unstable();
    scratch.dedup();
    scratch.len()
}

fn distances(left: &[f64], right: &[f64]) -> (f64, f64) {
    let (mut squared, mut dot, mut a, mut b) = (0.0, 0.0, 0.0, 0.0);
    for (&x, &y) in left.iter().zip(right) {
        squared += (x - y) * (x - y);
        dot += x * y;
        a += x * x;
        b += y * y;
    }
    (squared.sqrt(), 1.0 - dot / (a * b).sqrt())
}

/// Random probes shared by every arm for one chromosome.
struct Probes {
    swaps: [(usize, usize); SWAPS],
    genes: [usize; MOVES],
}

impl Probes {
    fn draw(dimension: usize, rng: &mut Rng) -> Self {
        let mut swaps = [(0, 1); SWAPS];
        for pair in &mut swaps {
            let first = rng.below(dimension);
            *pair = (first, (first + 1 + rng.below(dimension - 1)) % dimension);
        }
        let mut genes = [0; MOVES];
        for gene in &mut genes {
            *gene = rng.below(dimension);
        }
        Self { swaps, genes }
    }
}

/// Reusable buffers of one comparison.
#[derive(Default)]
struct Buffers {
    view: Vec<f64>,
    moved: Vec<f64>,
    distinct: Vec<u64>,
}

struct Original<'a> {
    keys: &'a [f64],
    previous: Option<&'a [f64]>,
    distinct: usize,
    phenotype: Phenotype,
    objective: f64,
}

fn accumulate(
    subject: &Subject,
    arm: Arm,
    original: &Original<'_>,
    probes: &Probes,
    buffers: &mut Buffers,
    report: &mut Report,
) {
    arm.view_into(original.keys, &mut buffers.view);
    let phenotype = compare_solution(subject, original, buffers, report);
    let (exact, swaps) = subject.exact_swaps(&buffers.view, &probes.swaps);
    report.exact_swaps += exact;
    report.swaps += swaps;
    probe_moves(subject, arm, original, &phenotype, probes, buffers, report);
    if let Some(previous) = original.previous {
        compare_geometry(arm, original.keys, previous, buffers, report);
    }
}

fn compare_solution(
    subject: &Subject,
    original: &Original<'_>,
    buffers: &mut Buffers,
    report: &mut Report,
) -> Phenotype {
    let view = &buffers.view;
    let phenotype = subject.phenotype(view);
    let objective = subject.problem().evaluate(view);
    report.chromosomes += 1;
    report.collided += u64::from(distinct(view, &mut buffers.distinct) < original.distinct);
    report.phenotype_changes += u64::from(!original.phenotype.matches(&phenotype));
    report.objective_changes += u64::from(objective != original.objective);
    report.max_objective_difference = report
        .max_objective_difference
        .max(relative(original.objective, objective));
    for (&key, &quantized) in original.keys.iter().zip(view) {
        report.max_key_error = report.max_key_error.max((key - quantized).abs());
        report.outside_domain += u64::from(!(0.0..1.0).contains(&key));
    }
    phenotype
}

fn shifted(key: f64, delta: f64) -> f64 {
    if key + delta < 1.0 {
        key + delta
    } else {
        key - delta
    }
}

fn probe_moves(
    subject: &Subject,
    arm: Arm,
    original: &Original<'_>,
    phenotype: &Phenotype,
    probes: &Probes,
    buffers: &mut Buffers,
    report: &mut Report,
) {
    for &gene in &probes.genes {
        report.moves += 1;
        for (slot, delta) in DELTAS.into_iter().enumerate() {
            buffers.moved.clone_from(&buffers.view);
            buffers.moved[gene] = arm.view(shifted(original.keys[gene], delta));
            let neutral = phenotype.matches(&subject.phenotype(&buffers.moved));
            report.neutral[slot] += u64::from(neutral);
        }
    }
}

fn relative_error(value: f64, reference: f64) -> f64 {
    if reference > 1e-9 {
        (value - reference).abs() / reference
    } else {
        0.0
    }
}

fn compare_geometry(
    arm: Arm,
    keys: &[f64],
    previous: &[f64],
    buffers: &mut Buffers,
    report: &mut Report,
) {
    let (l2, cosine) = distances(keys, previous);
    arm.view_into(previous, &mut buffers.moved);
    let (view_l2, view_cosine) = distances(&buffers.view, &buffers.moved);
    report.max_l2_error = report.max_l2_error.max(relative_error(view_l2, l2));
    report.max_cosine_error = report
        .max_cosine_error
        .max(relative_error(view_cosine, cosine));
}

/// Compares every arm on every chromosome of `rows`.
#[must_use]
pub fn diagnose(subject: &Subject, rows: &[f64], seed: u64) -> [(Arm, Report); 5] {
    let dimension = subject.problem().dimension();
    let mut reports = ARMS.map(|arm| (arm, Report::default()));
    let mut rng = Rng::new(seed);
    let mut buffers = Buffers::default();
    let mut scratch = Vec::new();
    let mut previous = None;
    for keys in rows.chunks_exact(dimension) {
        let probes = Probes::draw(dimension, &mut rng);
        let original = Original {
            keys,
            previous,
            distinct: distinct(keys, &mut scratch),
            phenotype: subject.phenotype(keys),
            objective: subject.problem().evaluate(keys),
        };
        for (arm, report) in &mut reports {
            accumulate(subject, *arm, &original, &probes, &mut buffers, report);
        }
        previous = Some(keys);
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samples::{Recorder, trajectory, uniform};

    const SQUARE: &str = "DIMENSION: 5\nNODE_COORD_SECTION\n\
                          1 0 0\n2 0 10\n3 12 10\n4 10 0\n5 3 4\nEOF\n";

    fn tour_subject() -> Subject {
        Subject::paper(Instance::load("tsp", SQUARE, 0).unwrap())
    }

    #[test]
    fn canonical_tour_ignores_rotation_and_direction() {
        let tour = canonical_tour(&[0, 1, 2, 3]);
        assert_eq!(canonical_tour(&[2, 3, 0, 1]), tour);
        assert_eq!(canonical_tour(&[3, 2, 1, 0]), tour);
    }

    #[test]
    fn baseline_arm_reports_no_change() {
        let subject = tour_subject();
        let rows = uniform(5, 50, 1);
        let (arm, report) = diagnose(&subject, &rows, 2)[0];
        assert_eq!(arm, Arm::F64);
        assert_eq!((report.collided, report.phenotype_changes), (0, 0));
        assert_eq!(report.objective_changes, 0);
        assert_eq!(report.max_key_error, 0.0);
        assert_eq!(report.outside_domain, 0);
        assert_eq!(report.chromosomes, 50);
        assert_eq!(report.swaps, 50 * SWAPS as u64);
    }

    #[test]
    fn a_tie_broken_by_index_changes_the_tour_and_its_witness() {
        let subject = tour_subject();
        let keys = [0.3 + 1e-12, 0.3, 0.5, 0.1, 0.9];
        let view: Vec<f64> = keys.iter().map(|&key| Arm::U32.view(key)).collect();
        assert!(!subject.phenotype(&keys).matches(&subject.phenotype(&view)));
        let Subject::Paper(instance, _) = &subject else {
            panic!("paper subject");
        };
        let original = subject.problem().evaluate(&keys);
        let quantized = subject.problem().evaluate(&view);
        assert!(instance.judge(&view, quantized).verified);
        assert_eq!(
            instance.judge(&view, original).verified,
            original == quantized
        );
    }

    #[test]
    fn recorder_counts_every_evaluation_and_samples_by_stride() {
        let subject = tour_subject();
        let recorder = Recorder::new(subject.problem(), 3);
        for keys in uniform(5, 10, 3).chunks(5) {
            recorder.evaluate(keys);
        }
        assert_eq!(recorder.evaluations(), 10);
        assert_eq!(recorder.into_rows().len(), 4 * 5);
    }

    #[test]
    fn trajectory_respects_the_budget_and_is_reproducible() {
        let subject = tour_subject();
        let first = trajectory(subject.problem(), 4, 500, 10).unwrap();
        assert!(!first.is_empty() && first.len() <= 50 * 5);
        assert_eq!(first, trajectory(subject.problem(), 4, 500, 10).unwrap());
    }
}
