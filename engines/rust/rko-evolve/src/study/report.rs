//! Report of a complete study: raw cells, table, plot and LaTeX section.
//!
//! Objective:
//! - Give the artifacts of `docs/scientific-qualification.md` from the ledger alone, in the
//!   same format for every outcome.
//!
//! Technical approach:
//! - Plain text writers for CSV, SVG and LaTeX; no plotting or typesetting dependency.
//!
//! Flow (pseudocode):
//! 1. Require every cell and analyze them.
//! 2. Write `analysis.json`, `cells.csv`, `comparisons.csv`, `differences.svg` and
//!    `section.tex` into a new directory.
//!
//! Important criteria:
//! - An incomplete study gives no report.
//! - Failures, interrupted cells, evaluations and host load are always listed.
//! - No convergence plot: the solver documents carry no history against evaluations.
//!
//! Inputs/Outputs:
//! - Input: a study with a complete ledger.
//! - Output: the report files and a summary document.

use crate::study::analysis::Comparison;
use crate::study::analysis::Verdict;
use crate::study::analysis::analyze;
use crate::study::collector::Panel;
use crate::study::collector::ledger;
use crate::study::design::Arm;
use crate::study::design::Family;
use crate::study::ledger::Measurement;
use crate::study::manifest::Manifest;
use crate::study::manifest::Study;
use serde_json::Value;
use serde_json::json;
use std::fmt::Write;
use std::fs;
use std::path::Path;

/// Width of the plot.
const WIDTH: f64 = 720.0;
/// Height of one comparison row of the plot.
const ROW: f64 = 40.0;

/// Outcome counts and host load of one arm in one family.
struct Arms {
    /// Family.
    family: Family,
    /// Arm.
    arm: Arm,
    /// Cells.
    cells: usize,
    /// Failed cells.
    failures: usize,
    /// Cells given up after an interruption.
    interrupted: usize,
    /// Mean loss over cells.
    loss: f64,
    /// Evaluations of the verified cells.
    evaluations: u64,
    /// Mean load average.
    load: f64,
    /// Mean busy fraction.
    busy: f64,
}

/// Mean of the known values, zero without any.
fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0_u32), |(sum, count), value| (sum + value, count + 1));
    sum / f64::from(count.max(1))
}

/// Summary of one arm.
fn summarize(measurements: &[Measurement], family: Family, arm: Arm) -> Arms {
    let cells: Vec<&Measurement> = measurements
        .iter()
        .filter(|m| m.cell.family == family && m.cell.arm == arm)
        .collect();
    Arms {
        family,
        arm,
        cells: cells.len(),
        failures: cells.iter().filter(|m| m.failure.is_some()).count(),
        interrupted: cells.iter().filter(|m| m.interrupted).count(),
        loss: mean(cells.iter().map(|m| m.loss)),
        evaluations: cells.iter().filter_map(|m| m.evaluations).sum(),
        load: mean(cells.iter().filter_map(|m| m.load_average)),
        busy: mean(cells.iter().filter_map(|m| m.cpu_busy)),
    }
}

/// Summaries of every arm.
fn summaries(measurements: &[Measurement]) -> Vec<Arms> {
    Family::ALL
        .into_iter()
        .flat_map(|family| Arm::ALL.map(|arm| summarize(measurements, family, arm)))
        .collect()
}

/// Text of an optional number.
fn optional(value: Option<impl ToString>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

/// Raw cells in execution order.
fn cells_csv(measurements: &[Measurement]) -> String {
    let mut text = "order,family,instance,size,solver_seed,arm,loss,objective,evaluations,\
                    failure,interrupted,seconds,load_average,cpu_busy,binary_sha256\n"
        .to_owned();
    for (order, m) in measurements.iter().enumerate() {
        let failure = optional(m.failure.as_ref()).replace(['"', '\n'], " ");
        let _ = writeln!(
            text,
            "{order},{},{},{},{},{},{},{},{},\"{failure}\",{},{},{},{},{}",
            m.cell.family.label(),
            m.cell.instance,
            m.cell.size,
            m.cell.solver_seed,
            m.cell.arm.label(),
            m.loss,
            optional(m.objective),
            optional(m.evaluations),
            m.interrupted,
            m.seconds,
            optional(m.load_average),
            optional(m.cpu_busy),
            optional(m.binary_sha256.as_ref()),
        );
    }
    text
}

/// Name of a verdict.
fn verdict(value: Verdict) -> &'static str {
    match value {
        Verdict::Success => "success",
        Verdict::NotSupported => "not supported",
        Verdict::Inconclusive => "inconclusive",
        Verdict::Descriptive => "descriptive",
    }
}

/// Table of the comparisons.
fn comparisons_csv(comparisons: &[Comparison]) -> String {
    let mut text = "family,control,instances,mean_difference,low_95,high_95,wins,losses,ties,\
                    sign_p,holm_p,verdict\n"
        .to_owned();
    for c in comparisons {
        let _ = writeln!(
            text,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            c.family.label(),
            c.control.label(),
            c.differences.len(),
            c.mean,
            c.low,
            c.high,
            c.wins,
            c.losses,
            c.ties,
            c.p_value,
            optional(c.adjusted),
            verdict(c.verdict),
        );
    }
    text
}

/// One row of the plot: every paired difference, the interval and the mean.
fn plot_row(text: &mut String, comparison: &Comparison, y: f64, scale: f64) {
    let x = |value: f64| WIDTH / 2.0 + value * scale;
    let _ = writeln!(
        text,
        "<text x=\"4\" y=\"{}\">{} evolved - {}</text>",
        y - 14.0,
        comparison.family.label(),
        comparison.control.label()
    );
    for &difference in &comparison.differences {
        let _ = writeln!(
            text,
            "<circle cx=\"{:.2}\" cy=\"{y}\" r=\"3\" fill=\"#4a6\" fill-opacity=\"0.5\"/>",
            x(difference)
        );
    }
    let _ = writeln!(
        text,
        "<line x1=\"{:.2}\" x2=\"{:.2}\" y1=\"{2}\" y2=\"{2}\" stroke=\"#000\"/>",
        x(comparison.low),
        x(comparison.high),
        y + 8.0,
    );
    let _ = writeln!(
        text,
        "<rect x=\"{:.2}\" y=\"{}\" width=\"2\" height=\"10\"/>",
        x(comparison.mean) - 1.0,
        y + 3.0
    );
}

/// Distribution of the paired differences of every comparison.
fn plot(comparisons: &[Comparison]) -> String {
    let height = ROW * comparisons.len() as f64 + 40.0;
    let extent = comparisons
        .iter()
        .flat_map(|c| c.differences.iter())
        .fold(0.0_f64, |extent, value| extent.max(value.abs()))
        .max(f64::MIN_POSITIVE);
    let scale = (WIDTH / 2.0 - 20.0) / extent;
    let mut text = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{WIDTH}\" height=\"{height}\" \
         font-family=\"sans-serif\" font-size=\"11\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n\
         <line x1=\"{0}\" x2=\"{0}\" y1=\"0\" y2=\"{height}\" stroke=\"#999\"/>\n",
        WIDTH / 2.0
    );
    for (row, comparison) in comparisons.iter().enumerate() {
        plot_row(&mut text, comparison, ROW * row as f64 + 30.0, scale);
    }
    let _ = writeln!(
        text,
        "<text x=\"{}\" y=\"{}\">loss difference; full half-width = {extent:.6}</text>\n</svg>",
        WIDTH / 2.0 + 4.0,
        height - 6.0
    );
    text
}

/// Escapes the characters of a declared fact that LaTeX reads.
fn latex(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '_' | '%' | '&' | '#' | '$' | '{' | '}' => format!("\\{character}"),
            '\\' | '^' | '~' => " ".to_owned(),
            other => other.to_string(),
        })
        .collect()
}

/// Frozen identity and declared proposals.
fn provenance_tex(text: &mut String, manifest: &Manifest, digest: &str) {
    let _ = writeln!(
        text,
        "Manifest \\texttt{{{}}}, core revision \\texttt{{{}}}.\n\\begin{{itemize}}",
        &digest[..16],
        latex(manifest.core["git_revision"].as_str().unwrap_or("unknown")),
    );
    for family in &manifest.families {
        for proposal in &family.evolved.proposals {
            let _ = writeln!(
                text,
                "\\item {}: provider {}, harness {}, model {}, temperature {}, usage {}",
                family.family.label(),
                latex(&proposal.provider),
                latex(&proposal.harness),
                latex(&proposal.model),
                latex(&proposal.temperature),
                latex(&proposal.usage),
            );
        }
    }
    let _ = writeln!(text, "\\end{{itemize}}");
}

/// Comparison table of the section.
fn comparisons_tex(text: &mut String, comparisons: &[Comparison]) {
    let _ = writeln!(
        text,
        "\\begin{{tabular}}{{llrrrrrl}}\nFamily & Control & Mean & Low & High & $p$ & Holm $p$ \
         & Verdict \\\\\n\\hline"
    );
    for c in comparisons {
        let _ = writeln!(
            text,
            "{} & {} & {:.6} & {:.6} & {:.6} & {:.4} & {} & {} \\\\",
            c.family.label(),
            c.control.label(),
            c.mean,
            c.low,
            c.high,
            c.p_value,
            optional(c.adjusted.map(|p| format!("{p:.4}"))),
            verdict(c.verdict),
        );
    }
    let _ = writeln!(text, "\\end{{tabular}}\n");
}

/// Outcome, evaluation and load table of the section.
fn arms_tex(text: &mut String, arms: &[Arms]) {
    let _ = writeln!(
        text,
        "\\begin{{tabular}}{{llrrrrrrr}}\nFamily & Arm & Cells & Failed & Lost & Loss & \
         Evaluations & Load & Busy \\\\\n\\hline"
    );
    for a in arms {
        let _ = writeln!(
            text,
            "{} & {} & {} & {} & {} & {:.6} & {} & {:.2} & {:.2} \\\\",
            a.family.label(),
            a.arm.label(),
            a.cells,
            a.failures,
            a.interrupted,
            a.loss,
            a.evaluations,
            a.load,
            a.busy,
        );
    }
    let _ = writeln!(text, "\\end{{tabular}}\n");
}

/// LaTeX section of the study.
fn section(
    study: &Study,
    comparisons: &[Comparison],
    arms: &[Arms],
    charged_seconds: f64,
) -> String {
    let design = &study.manifest().design;
    let mut text = format!(
        "\\section{{Sealed confirmation of evolved decoders}}\n\
         Differences are evolved minus control, per instance with {} solver seeds averaged; \
         negative favors the evolved decoder. The sign test is one-sided, the interval is a \
         95\\% percentile bootstrap of {} resamples, and Holm covers the four primary \
         comparisons. Success needs adjusted $p<0.05$, the interval below zero and a mean \
         reduction of at least {}; any other verdict of a primary comparison fails it. Fixed work only: no equal-wall-time regime was registered, \
         no load threshold excludes runs, and the plot of paired differences is \
         \\texttt{{differences.svg}}. Charged time: {:.2} hours. No result changes a \
         default.\n\n",
        design.solver_seeds.len(),
        design.resamples,
        design.practical_effect,
        charged_seconds / 3600.0,
    );
    comparisons_tex(&mut text, comparisons);
    arms_tex(&mut text, arms);
    provenance_tex(&mut text, study.manifest(), study.digest());
    text
}

/// Writes the report of a complete study into a new directory.
///
/// # Errors
///
/// Returns a message for an incomplete study, an existing directory or a failed write.
pub fn write(study: &Study, output: &Path) -> Result<Value, String> {
    let panel = Panel::load(study)?;
    let ledger = ledger(study, &panel)?;
    let measurements = &ledger.measurements;
    if measurements.len() != panel.schedule.len() {
        return Err(format!(
            "the study is incomplete ({} of {} cells), so there is no inference",
            measurements.len(),
            panel.schedule.len()
        ));
    }
    let seed = u64::from_str_radix(&study.digest()[..16], 16).unwrap_or_default();
    let comparisons = analyze(measurements, &study.manifest().design, seed)?;
    let summary = json!({
        "manifest_sha256": study.digest(),
        "cohort_sha256": panel.cohort_sha256,
        "charged_seconds": ledger.charged(),
        "comparisons": comparisons,
    });
    let analysis = serde_json::to_string_pretty(&summary).map_err(|error| error.to_string())?;
    let arms = summaries(measurements);
    let files = [
        ("analysis.json", analysis),
        ("cells.csv", cells_csv(measurements)),
        ("comparisons.csv", comparisons_csv(&comparisons)),
        ("differences.svg", plot(&comparisons)),
        (
            "section.tex",
            section(study, &comparisons, &arms, ledger.charged()),
        ),
    ];
    fs::create_dir(output)
        .and_then(|()| {
            files
                .iter()
                .try_for_each(|(name, text)| fs::write(output.join(name), text))
        })
        .map_err(|error| format!("cannot write '{}': {error}", output.display()))?;
    Ok(summary)
}
