//! Versioned history of a batch and the plot that it supports.
//!
//! Objective:
//! - Keep every calibration and attempt, including rejected, failed and interrupted ones, in
//!   one document from which progress can be plotted without the campaigns.
//!
//! Technical approach:
//! - The journals are read in order. Each calibration or request opens an entry that later
//!   records fill; a fact that no record holds stays `null`.
//! - `plot` draws the verified incumbent loss against elapsed time from the document alone.
//!
//! Flow (pseudocode):
//! 1. Walk the records of every campaign of the batch.
//! 2. Write `timeline.json`, every retained decoder and `incumbent-loss.svg`.
//!
//! Important criteria:
//! - Only recorded facts appear; no credential, environment or harness transcript is read.
//! - Times have the one-second resolution of the journal.
//!
//! Inputs/Outputs:
//! - Input: a `Batch`.
//! - Output: a new directory and the timeline document.

use crate::batch::Batch;
use crate::campaign::Campaign;
use crate::evaluation::Evaluation;
use crate::evaluation::Outcome;
use crate::journal::Event;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;

/// Version of the timeline document.
pub const TIMELINE_VERSION: u64 = 1;
/// Width of the plot.
const WIDTH: f64 = 800.0;
/// Height of the plot.
const HEIGHT: f64 = 400.0;
/// Margin around the axes.
const MARGIN: f64 = 60.0;

/// Entry with every field unknown.
fn entry(kind: &str, campaign: u32, attempt: u32) -> Value {
    json!({
        "kind": kind,
        "campaign": campaign,
        "campaign_sha256": null,
        "attempt": attempt,
        "opened_at": null,
        "submitted_at": null,
        "evaluation_started_at": null,
        "finished_at": null,
        "elapsed_seconds": null,
        "parent_sha256": null,
        "source_sha256": null,
        "provenance": null,
        "authorization": null,
        "verdict": "open",
        "reason": null,
        "loss": null,
        "cells": null,
        "compile_seconds": null,
        "charged_seconds": null,
        "incumbent_sha256": null,
        "incumbent_loss": null,
    })
}

/// Copies a measurement into an entry.
fn measured(entry: &mut Value, evaluation: &Evaluation) {
    entry["cells"] = json!(evaluation.cells);
    entry["compile_seconds"] = json!(evaluation.compile_seconds);
    entry["charged_seconds"] = json!(evaluation.total_seconds);
    if let Outcome::Scored(loss) = evaluation.outcome {
        entry["loss"] = json!(loss);
    }
}

/// Fills an entry with the verdict on an attempt.
fn decided(latest: &mut Value, at: u64, event: &Event) {
    let Event::Decided {
        decision,
        reason,
        source_sha256,
        evaluation,
    } = event
    else {
        return;
    };
    latest["finished_at"] = json!(at);
    latest["verdict"] = json!(decision);
    latest["reason"] = json!(reason);
    if source_sha256.is_some() {
        latest["source_sha256"] = json!(source_sha256);
    }
    if let Some(evaluation) = evaluation {
        measured(latest, evaluation);
    }
}

/// Fills the latest entry with one record.
fn fill(latest: &mut Value, at: u64, event: &Event) {
    match event {
        Event::Submitted {
            source_sha256,
            provenance,
        } => {
            latest["submitted_at"] = json!(at);
            latest["source_sha256"] = json!(source_sha256);
            latest["provenance"] = json!(provenance);
        }
        Event::EvaluationStarted { unreviewed, .. } => {
            latest["evaluation_started_at"] = json!(at);
            latest["authorization"] = json!(if *unreviewed { "batch" } else { "review" });
            latest["verdict"] = json!("unknown_end");
        }
        Event::Calibrated {
            source_sha256,
            evaluation,
        } => {
            latest["finished_at"] = json!(at);
            latest["source_sha256"] = json!(source_sha256);
            latest["verdict"] = json!("calibrated");
            measured(latest, evaluation);
        }
        _ => decided(latest, at, event),
    }
}

/// The entry that a record opens, if it starts a calibration or an attempt.
fn opening(number: u32, event: &Event, attempts: &mut u32) -> Option<Value> {
    match event {
        Event::CalibrationStarted { .. } => {
            let mut opened = entry("calibration", number, *attempts);
            opened["verdict"] = json!("unknown_end");
            Some(opened)
        }
        Event::Requested { parent_sha256, .. } => {
            *attempts += 1;
            let mut opened = entry("attempt", number, *attempts);
            opened["parent_sha256"] = json!(parent_sha256);
            Some(opened)
        }
        _ => None,
    }
}

/// Makes the source of a calibrated or advanced entry the incumbent.
fn promote(latest: &mut Value, incumbent: &mut Option<(String, f64)>) {
    let advanced = matches!(latest["verdict"].as_str(), Some("calibrated" | "advanced"));
    if advanced && let Some(loss) = latest["loss"].as_f64() {
        let source = latest["source_sha256"].as_str().unwrap_or_default();
        *incumbent = Some((source.to_owned(), loss));
        latest["incumbent_sha256"] = json!(source);
        latest["incumbent_loss"] = json!(loss);
    }
}

/// Entries of one campaign, numbering attempts after those before it.
fn entries(number: u32, campaign: &Campaign, attempts: &mut u32, into: &mut Vec<Value>) {
    let mut incumbent: Option<(String, f64)> = None;
    for record in &campaign.state().records {
        if let Some(mut opened) = opening(number, &record.event, attempts) {
            opened["campaign_sha256"] = json!(campaign.spec_sha256());
            opened["opened_at"] = json!(record.at);
            opened["incumbent_sha256"] = json!(incumbent.as_ref().map(|best| &best.0));
            opened["incumbent_loss"] = json!(incumbent.as_ref().map(|best| best.1));
            into.push(opened);
        }
        if let Some(latest) = into.last_mut() {
            fill(latest, record.at, &record.event);
            promote(latest, &mut incumbent);
        }
    }
}

/// Builds the timeline of a batch.
///
/// # Errors
///
/// Returns a message for a damaged campaign.
pub fn timeline(batch: &Batch) -> Result<Value, String> {
    let campaigns = batch.campaigns()?;
    let mut list = Vec::new();
    let mut attempts = 0;
    for (number, campaign) in (1..).zip(&campaigns) {
        entries(number, campaign, &mut attempts, &mut list);
    }
    let started = list.first().and_then(|first| first["opened_at"].as_u64());
    for each in &mut list {
        let finished = each["finished_at"].as_u64();
        each["elapsed_seconds"] = json!(finished.zip(started).map(|(end, start)| end - start));
    }
    let spec = campaigns.first().map(Campaign::spec);
    Ok(json!({
        "timeline_version": TIMELINE_VERSION,
        "review": "pending",
        "authorization": batch.authorization(),
        "family": spec.map(|spec| &spec.family),
        "image": spec.map(|spec| &spec.image),
        "core": spec.map(|spec| &spec.core),
        "solver_seeds": spec.map(|spec| &spec.solver_seeds),
        "max_evaluations": spec.map(|spec| spec.max_evaluations),
        "started_at": started,
        "entries": list,
    }))
}

/// Finished entries with a verified incumbent, as elapsed seconds and loss.
fn points(document: &Value) -> Vec<(f64, f64)> {
    let entries = document["entries"].as_array().into_iter().flatten();
    entries
        .filter_map(|each| {
            each["elapsed_seconds"]
                .as_f64()
                .zip(each["incumbent_loss"].as_f64())
        })
        .collect()
}

/// Draws the incumbent loss against elapsed time as a step line in SVG.
#[must_use]
pub fn plot(document: &Value) -> String {
    let points = points(document);
    let last = points.iter().map(|point| point.0).fold(1.0, f64::max);
    let low = points.iter().map(|point| point.1).fold(f64::MAX, f64::min);
    let high = points.iter().map(|point| point.1).fold(f64::MIN, f64::max);
    let span = (high - low).max(1e-9);
    let x = |seconds: f64| MARGIN + seconds / last * (WIDTH - 2.0 * MARGIN);
    let y = |loss: f64| HEIGHT - MARGIN - (loss - low) / span * (HEIGHT - 2.0 * MARGIN);
    let mut line = String::new();
    let mut marks = String::new();
    let mut previous = None;
    for (seconds, loss) in &points {
        let held = previous.unwrap_or(*loss);
        line.push_str(&format!(
            "{:.1},{:.1} {:.1},{:.1} ",
            x(*seconds),
            y(held),
            x(*seconds),
            y(*loss)
        ));
        marks.push_str(&format!(
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\"/>",
            x(*seconds),
            y(*loss)
        ));
        previous = Some(*loss);
    }
    let labels = if points.is_empty() {
        "<text x=\"60\" y=\"200\">no verified incumbent yet</text>".to_owned()
    } else {
        format!(
            "<text x=\"4\" y=\"{MARGIN}\">{high:.6}</text><text x=\"4\" y=\"{}\">{low:.6}</text>\
             <text x=\"{}\" y=\"{}\">{last:.0} s</text>",
            HEIGHT - MARGIN,
            WIDTH - MARGIN - 20.0,
            HEIGHT - MARGIN + 20.0
        )
    };
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{WIDTH}\" height=\"{HEIGHT}\" \
         font-family=\"sans-serif\" font-size=\"11\">\
         <text x=\"60\" y=\"30\">Verified incumbent loss against elapsed time</text>\
         <path d=\"M {MARGIN} {MARGIN} V {base} H {right}\" fill=\"none\" stroke=\"black\"/>\
         <polyline points=\"{line}\" fill=\"none\" stroke=\"black\"/>{marks}{labels}</svg>\n",
        base = HEIGHT - MARGIN,
        right = WIDTH - MARGIN,
    )
}

/// Copies every decoder that the timeline names.
fn retain(batch: &Batch, document: &Value, directory: &Path) -> Result<(), String> {
    let campaigns = batch.campaigns()?;
    for each in document["entries"].as_array().into_iter().flatten() {
        let number = each["campaign"].as_u64().unwrap_or_default() as usize;
        let Some(hash) = each["source_sha256"].as_str() else {
            continue;
        };
        let bytes = campaigns[number - 1].retained(hash)?;
        fs::write(directory.join(format!("{hash}.rs")), bytes)
            .map_err(|error| format!("cannot write decoder {hash}: {error}"))?;
    }
    Ok(())
}

/// Writes the timeline, every retained decoder and the plot into a new directory.
///
/// # Errors
///
/// Returns a message for an existing directory, a changed decoder or a failed write.
pub fn export(batch: &Batch, directory: &Path) -> Result<Value, String> {
    let document = timeline(batch)?;
    let text = serde_json::to_vec_pretty(&document).map_err(|error| error.to_string())?;
    let failed = |error: std::io::Error| format!("cannot write '{}': {error}", directory.display());
    fs::create_dir(directory)
        .and_then(|()| fs::create_dir(directory.join("decoders")))
        .and_then(|()| fs::write(directory.join("timeline.json"), text))
        .and_then(|()| fs::write(directory.join("incumbent-loss.svg"), plot(&document)))
        .map_err(failed)?;
    retain(batch, &document, &directory.join("decoders"))?;
    Ok(document)
}
