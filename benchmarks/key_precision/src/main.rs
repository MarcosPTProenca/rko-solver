//! Command line of the key-precision study; every command prints CSV on standard output.
//!
//! Objective:
//! - Run the diagnostics, kernels, memory probe and decode timing of `protocol.md`.
//!
//! Technical approach:
//! - Instances are read from the digest-verified cache that `run_study.py` fills.
//!
//! Flow (pseudocode):
//! 1. `diagnostics <cache>` compares arms on uniform and trajectory samples.
//! 2. `kernels <rounds>` times every cell; `control <rounds>` times the post-hoc control.
//! 3. `memory <arm> <dimension> <population>` reports resident growth in a fresh process.
//! 4. `decode-cost <cache> <rounds>` times one `f64` evaluation per instance.
//!
//! Important criteria:
//! - A missing file or unknown command exits non-zero.
//!
//! Inputs/Outputs:
//! - Input: command arguments.
//! - Output: CSV with a header row.

use rko_core::problem::Rastrigin;
use rko_key_precision::diagnostics::{Report, Subject, diagnose};
use rko_key_precision::instance::Instance;
use rko_key_precision::kernels::{self, load_average, population_footprint, run_cell};
use rko_key_precision::quantize::Arm;
use rko_key_precision::samples::{trajectory, uniform};
use std::hint::black_box;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const PAPER: [(&str, &str, &str, usize); 11] = [
    ("eil51", "tsp", "tsplib/eil51.tsp", 0),
    ("st70", "tsp", "tsplib/st70.tsp", 0),
    ("kroA100", "tsp", "tsplib/kroA100.tsp", 0),
    ("a280", "tsp", "tsplib/a280.tsp", 0),
    ("rat783", "tsp", "tsplib/rat783.tsp", 0),
    ("nug20", "qap", "qap/nug20.qap", 0),
    ("chr12a", "qap", "qap/chr12a.qap", 0),
    ("tai12a", "qap", "qap/tai12a.qap", 0),
    ("mknapcb1-0", "mdkp", "orlib/mknapcb1.txt", 0),
    ("mknapcb1-1", "mdkp", "orlib/mknapcb1.txt", 1),
    ("mknapcb1-2", "mdkp", "orlib/mknapcb1.txt", 2),
];
const UNIFORM_COUNT: usize = 2000;
const TRAJECTORY_SEEDS: u64 = 10;
const TRAJECTORY_EVALUATIONS: u64 = 20_000;
const TRAJECTORY_STRIDE: u64 = 20;
const CONTROL_DIMENSION: usize = 50;

fn subjects(cache: &Path) -> Result<Vec<(&'static str, Subject)>, String> {
    let mut found = Vec::new();
    for (label, family, file, index) in PAPER {
        let path = cache.join(file);
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        found.push((label, Subject::paper(Instance::load(family, &text, index)?)));
    }
    let shifts = uniform(CONTROL_DIMENSION, 1, 50)
        .into_iter()
        .map(|unit| unit * 4.0 - 2.0)
        .collect();
    found.push(("rastrigin50", Subject::Continuous(Rastrigin::new(shifts))));
    Ok(found)
}

fn print_report(label: &str, source: &str, arm: Arm, report: &Report) {
    println!(
        "{label},{source},{},{},{},{},{},{:e},{},{},{},{},{},{},{:e},{:e},{:e}",
        arm.label(),
        report.chromosomes,
        report.collided,
        report.phenotype_changes,
        report.objective_changes,
        report.max_objective_difference,
        report.exact_swaps,
        report.swaps,
        report.neutral[0],
        report.neutral[1],
        report.moves,
        report.outside_domain,
        report.max_key_error,
        report.max_l2_error,
        report.max_cosine_error,
    );
}

fn diagnostics(cache: &Path) -> Result<(), String> {
    println!(
        "instance,source,arm,chromosomes,collided,phenotype_changes,objective_changes,\
         max_objective_difference,exact_swaps,swaps,neutral_large,neutral_small,moves,\
         outside_domain,max_key_error,max_l2_error,max_cosine_error"
    );
    for (label, subject) in subjects(cache)? {
        let dimension = subject.problem().dimension();
        let mut recorded = Vec::new();
        for seed in 0..TRAJECTORY_SEEDS {
            recorded.extend(trajectory(
                subject.problem(),
                seed,
                TRAJECTORY_EVALUATIONS,
                TRAJECTORY_STRIDE,
            )?);
        }
        let drawn = uniform(dimension, UNIFORM_COUNT, 414);
        for (source, rows) in [("uniform", drawn), ("trajectory", recorded)] {
            for (arm, report) in diagnose(&subject, &rows, 414) {
                print_report(label, source, arm, &report);
            }
        }
        eprintln!("diagnosed {label}");
    }
    Ok(())
}

fn kernel_campaign(selected: &[&'static str], rounds: usize) {
    println!("round,arm,kernel,dimension,population,genes,nanoseconds,load1");
    for dimension in kernels::DIMENSIONS {
        for population in kernels::POPULATIONS {
            run_cell((dimension, population), selected, rounds, &mut |s| {
                println!(
                    "{},{},{},{},{},{},{},{}",
                    s.round,
                    s.arm,
                    s.kernel,
                    s.dimension,
                    s.population,
                    s.genes,
                    s.nanoseconds,
                    s.load
                );
            });
            eprintln!("timed {dimension}x{population}");
        }
    }
}

fn memory(arm: &str, dimension: usize, population: usize) -> Result<(), String> {
    let (bytes, grown) = match arm {
        "f64" => (8, population_footprint::<f64>(dimension, population)),
        "f32" => (4, population_footprint::<f32>(dimension, population)),
        "u32" => (4, population_footprint::<u32>(dimension, population)),
        "u16" => (2, population_footprint::<u16>(dimension, population)),
        other => return Err(format!("unknown arm {other}")),
    };
    let grown = grown.ok_or("resident set size is unavailable")?;
    println!("arm,dimension,population,key_buffer_bytes,resident_growth_kib");
    println!(
        "{arm},{dimension},{population},{},{grown}",
        2 * bytes * dimension * population
    );
    Ok(())
}

fn decode_cost(cache: &Path, rounds: usize) -> Result<(), String> {
    println!("round,instance,dimension,evaluations,nanoseconds,load1");
    let subjects = subjects(cache)?;
    for round in 0..rounds {
        for (label, subject) in &subjects {
            let dimension = subject.problem().dimension();
            let rows = uniform(dimension, 2000, 414);
            let started = Instant::now();
            for keys in rows.chunks_exact(dimension) {
                black_box(subject.problem().evaluate(black_box(keys)));
            }
            println!(
                "{round},{label},{dimension},2000,{},{}",
                started.elapsed().as_nanos(),
                load_average()
            );
        }
    }
    Ok(())
}

fn number(text: &str) -> Result<usize, String> {
    text.parse().map_err(|_| format!("invalid number '{text}'"))
}

fn dispatch(arguments: &[String]) -> Result<(), String> {
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["diagnostics", cache] => diagnostics(Path::new(cache)),
        ["kernels", rounds] => {
            kernel_campaign(&kernels::KERNELS, number(rounds)?);
            Ok(())
        }
        ["control", rounds] => {
            kernel_campaign(&kernels::CONTROL_KERNELS, number(rounds)?);
            Ok(())
        }
        ["memory", arm, dimension, population] => {
            memory(arm, number(dimension)?, number(population)?)
        }
        ["decode-cost", cache, rounds] => decode_cost(Path::new(cache), number(rounds)?),
        _ => Err("expected diagnostics, kernels, control, memory or decode-cost".to_owned()),
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
