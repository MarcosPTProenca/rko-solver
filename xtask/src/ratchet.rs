//! Limits with recorded legacy debt that may shrink but never grow.
//!
//! Objective: apply one allowance rule to every measured function.
//!
//! Approach: a measurement passes at `max(limit, recorded value)`. Tightening keeps only the
//! recorded entries that still exceed a limit, at the lower of the two values, so no command can
//! admit new debt.
//!
//! Flow: load the recorded entries, compare or tighten, write the result.
//!
//! Criteria: a missing baseline records no debt. Only `functions` sections are interpreted.
//!
//! Inputs/outputs: measurements by function key in, violations or a smaller baseline out.

use crate::Result;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Metric values of one function, by metric name.
pub type Metrics = BTreeMap<String, u64>;
/// Metrics by function key, `path::name`.
pub type Measurements = BTreeMap<String, Metrics>;

/// Limits of a family of metrics and the file that records its debt.
pub struct Ratchet {
    limits: &'static [(&'static str, u64)],
    path: PathBuf,
    recorded: Measurements,
}

impl Ratchet {
    /// Load the recorded debt of `path`.
    pub fn load(path: PathBuf, limits: &'static [(&'static str, u64)]) -> Result<Self> {
        let recorded = read_section(&path, "functions")?;
        Ok(Self {
            limits,
            path,
            recorded,
        })
    }

    /// List every measurement above its allowance.
    pub fn violations(&self, measured: &Measurements) -> Vec<String> {
        let mut found = Vec::new();
        for (key, metrics) in self.exceeding(measured) {
            for (metric, value) in metrics {
                let recorded = self.recorded_value(&key, &metric);
                let allowed = self.limit(&metric).max(recorded);
                if value > allowed {
                    found.push(format!("{key}: {metric}={value} exceeds {allowed}"));
                }
            }
        }
        found
    }

    /// Note how many recorded functions a tightened baseline would drop or lower.
    pub fn improvement(&self, measured: &Measurements) -> String {
        let kept = self.tightened(measured);
        let improved = self
            .recorded
            .iter()
            .filter(|(key, metrics)| kept.get(*key) != Some(metrics))
            .count();
        match improved {
            0 => String::new(),
            count => format!(" ({count} baselined functions improved; run --tighten)"),
        }
    }

    /// Lower the recorded debt to the measured values and write it.
    pub fn tighten(&self, measured: &Measurements) -> Result<()> {
        let functions = self.tightened(measured);
        write_json(&self.path, &json!({"functions": functions, "version": 1}))
    }

    fn tightened(&self, measured: &Measurements) -> Measurements {
        let mut kept = Measurements::new();
        for (key, metrics) in self.exceeding(measured) {
            for (metric, value) in metrics {
                let recorded = self.recorded_value(&key, &metric);
                if recorded > 0 {
                    let entry = kept.entry(key.clone()).or_default();
                    entry.insert(metric, value.min(recorded));
                }
            }
        }
        kept
    }

    fn exceeding(&self, measured: &Measurements) -> Measurements {
        let mut found = Measurements::new();
        for (key, metrics) in measured {
            let over: Metrics = metrics
                .iter()
                .filter(|(metric, value)| **value > self.limit(metric))
                .map(|(metric, value)| (metric.clone(), *value))
                .collect();
            if !over.is_empty() {
                found.insert(key.clone(), over);
            }
        }
        found
    }

    fn limit(&self, metric: &str) -> u64 {
        self.limits
            .iter()
            .find(|(name, _)| *name == metric)
            .map_or(0, |(_, limit)| *limit)
    }

    fn recorded_value(&self, key: &str, metric: &str) -> u64 {
        let value = self.recorded.get(key).and_then(|found| found.get(metric));
        value.copied().unwrap_or(0)
    }
}

/// Parse a JSON file, or return null when it does not exist.
pub fn read_json(path: &Path) -> Result<Value> {
    if !path.exists() {
        return Ok(Value::Null);
    }
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()).into())
}

/// Write a JSON file with sorted keys and a final newline.
pub fn write_json(path: &Path, content: &Value) -> Result<()> {
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory)?;
    }
    std::fs::write(path, format!("{content:#}\n"))?;
    Ok(())
}

/// Read one section of a JSON baseline, or an empty one when it is absent.
pub fn read_section<T: DeserializeOwned + Default>(path: &Path, name: &str) -> Result<T> {
    match read_json(path)?.get(name) {
        Some(value) => Ok(serde_json::from_value(value.clone())?),
        None => Ok(T::default()),
    }
}
