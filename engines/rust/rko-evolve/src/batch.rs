//! One authorization for a bounded batch of attempts over linked campaigns.
//!
//! Objective:
//! - Let the owner authorize 1 to 20 attempts once, without a prompt for each candidate and
//!   without raising the limit of one campaign.
//!
//! Technical approach:
//! - A batch directory holds the frozen authorization and numbered campaigns of at most 10
//!   attempts. A new campaign starts from the incumbent of the previous one with the same
//!   protocol, the budget that the batch has left, its seen sources and its patience count.
//!
//! Flow (pseudocode):
//! 1. `authorize` freezes the batch and its first campaign.
//! 2. `advance` calibrates, resumes or links as needed, then hands out the open request.
//! 3. `submit` screens the source and runs it at once under the authorization.
//!
//! Important criteria:
//! - The attempt count and the budgets are ceilings; nothing restarts a stopped batch.
//! - An attempt is evaluated at most once. An evaluation of unknown end blocks the batch.
//! - Candidates run only in the qualified container of the campaign; a failed qualification
//!   runs nothing.
//! - Results stay pending review: nothing adopts or publishes a decoder.
//!
//! Inputs/Outputs:
//! - Input: a batch directory, a proposed source and a `Runner`.
//! - Output: JSON documents and campaign journals.

pub mod cli;

use crate::campaign::Campaign;
use crate::campaign::lock;
use crate::campaign::store;
use crate::evaluation::check_capacity;
use crate::journal::Grant;
use crate::journal::Phase;
use crate::journal::now;
use crate::runner::Runner;
use crate::source::Source;
use crate::source::sha256;
use crate::spec;
use problem_package::input::read_file;
use serde_json::Value;
use serde_json::json;
use std::fs;
use std::path::Path;

/// Most attempts that one authorization covers.
pub const MAX_ATTEMPTS: u32 = 20;
/// Most attempts of one campaign.
const SEGMENT: u32 = 10;

/// What the owner authorized, frozen in `batch.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Authorization {
    /// Version of this document.
    pub schema_version: u64,
    /// Seconds since the Unix epoch at which it was given.
    pub authorized_at: u64,
    /// Attempts of the whole batch.
    pub attempts: u32,
    /// Charged seconds of isolated work of the whole batch.
    pub cpu_seconds: u64,
    /// Wall seconds of the whole batch, from its first calibration.
    pub elapsed_seconds: u64,
}

/// What the owner asks for; an absent budget is that of the configuration per campaign.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bounds {
    /// Attempts of the whole batch.
    pub attempts: u32,
    /// Charged seconds of the whole batch.
    pub cpu_seconds: Option<u64>,
    /// Wall seconds of the whole batch.
    pub elapsed_seconds: Option<u64>,
}

/// Opened and locked batch.
#[derive(Debug)]
pub struct Batch {
    /// Batch directory.
    directory: std::path::PathBuf,
    /// Frozen authorization.
    authorization: Authorization,
    /// Hash of the authorization file.
    sha256: String,
    /// Held for the lifetime of the batch value.
    _lock: fs::File,
}

/// Directory of one campaign of a batch.
fn segment(directory: &Path, number: u32) -> std::path::PathBuf {
    directory.join("campaigns").join(number.to_string())
}

/// The document that freezes the bounds, after narrowing the first campaign to them.
fn grantable(bounds: Bounds, spec: &mut spec::Spec) -> Result<Authorization, String> {
    if !(1..=MAX_ATTEMPTS).contains(&bounds.attempts) {
        return Err(format!("attempts must be from 1 to {MAX_ATTEMPTS}"));
    }
    let segments = u64::from(bounds.attempts.div_ceil(SEGMENT));
    let (cpu, elapsed) = (spec.limits.cpu_seconds, spec.limits.elapsed_seconds);
    let authorization = Authorization {
        schema_version: spec::SCHEMA_VERSION,
        authorized_at: now(),
        attempts: bounds.attempts,
        cpu_seconds: budget("cpu_seconds", bounds.cpu_seconds, cpu, segments)?,
        elapsed_seconds: budget("elapsed_seconds", bounds.elapsed_seconds, elapsed, segments)?,
    };
    spec.limits.proposals = bounds.attempts.min(SEGMENT);
    spec.limits.cpu_seconds = cpu.min(authorization.cpu_seconds);
    spec.limits.elapsed_seconds = elapsed.min(authorization.elapsed_seconds);
    check_capacity(spec).map(|()| authorization)
}

/// Takes a requested budget, which the linked campaigns must be able to hold.
fn budget(name: &str, asked: Option<u64>, each: u64, segments: u64) -> Result<u64, String> {
    let value = asked.unwrap_or(each * segments);
    let ceiling = each * segments;
    if (1..=ceiling).contains(&value) {
        Ok(value)
    } else {
        Err(format!("{name} of the batch must be from 1 to {ceiling}"))
    }
}

impl Batch {
    /// Freezes an authorization and its first campaign into a new directory.
    ///
    /// # Errors
    ///
    /// Returns a message for an invalid bound or configuration, or an existing directory.
    pub fn authorize(directory: &Path, configuration: &Path, bounds: Bounds) -> Result<(), String> {
        let (mut spec, seed) = spec::freeze(configuration)?;
        let authorization = grantable(bounds, &mut spec)?;
        let text = serde_json::to_vec_pretty(&authorization).map_err(|error| error.to_string())?;
        fs::create_dir(directory)
            .and_then(|()| fs::create_dir(directory.join("campaigns")))
            .map_err(|error| format!("cannot create '{}': {error}", directory.display()))?;
        store(&directory.join("batch.json"), &text)?;
        Campaign::with_spec(&segment(directory, 1), spec, &seed)?.authorize(Grant {
            batch_sha256: sha256(&text),
            ..Grant::default()
        })
    }

    /// Opens an existing batch.
    ///
    /// # Errors
    ///
    /// Returns a message for an unreadable authorization or a second controller.
    pub fn open(directory: &Path) -> Result<Self, String> {
        let text = read_file(&directory.join("batch.json"), spec::MAX_SPEC_BYTES)
            .map_err(|error| format!("cannot open the batch: {error}"))?;
        let authorization = serde_json::from_slice(&text)
            .map_err(|error| format!("malformed authorization: {error}"))?;
        Ok(Self {
            directory: directory.to_owned(),
            authorization,
            sha256: sha256(&text),
            _lock: lock(directory)?,
        })
    }

    /// What the owner authorized.
    #[must_use]
    pub fn authorization(&self) -> &Authorization {
        &self.authorization
    }

    /// Number of linked campaigns.
    fn count(&self) -> u32 {
        (1..=MAX_ATTEMPTS)
            .take_while(|number| segment(&self.directory, *number).is_dir())
            .last()
            .unwrap_or(0)
    }

    /// Opens one campaign, which this authorization must cover.
    ///
    /// # Errors
    ///
    /// Returns a message when the campaign is damaged or belongs to another authorization.
    pub fn campaign(&self, number: u32) -> Result<Campaign, String> {
        let campaign = Campaign::open(&segment(&self.directory, number))?;
        let grant = campaign.state().grant.as_ref();
        if grant.is_some_and(|grant| grant.batch_sha256 == self.sha256) {
            Ok(campaign)
        } else {
            Err("the authorization differs from the one that was given".to_owned())
        }
    }

    /// Every campaign in order.
    ///
    /// # Errors
    ///
    /// Returns a message for a damaged or foreign campaign.
    pub fn campaigns(&self) -> Result<Vec<Campaign>, String> {
        (1..=self.count())
            .map(|number| self.campaign(number))
            .collect()
    }

    /// The latest campaign.
    fn current(&self) -> Result<Campaign, String> {
        self.campaign(self.count())
    }

    /// Attempts used by every campaign, given the latest one.
    fn used(&self, current: &Campaign) -> u32 {
        (self.count() - 1) * SEGMENT + current.state().attempts
    }

    /// Describes the batch.
    ///
    /// # Errors
    ///
    /// Returns a message for a damaged campaign.
    pub fn status(&self) -> Result<Value, String> {
        let campaigns = self.campaigns()?;
        let charged: f64 = campaigns.iter().map(|each| each.state().charged).sum();
        let current = campaigns.last().ok_or("the batch has no campaign")?;
        Ok(json!({
            "schema_version": spec::SCHEMA_VERSION,
            "review": "pending",
            "attempts": { "used": self.used(current), "limit": self.authorization.attempts },
            "cpu_seconds": { "charged": charged, "limit": self.authorization.cpu_seconds },
            "campaigns": campaigns.len(),
            "current": current.status(),
        }))
    }

    /// Releases the latest campaign and reports why no further step runs.
    fn halted(&self, current: Campaign, status: &str, reason: &str) -> Result<Value, String> {
        drop(current);
        let mut document = self.status()?;
        document["status"] = json!(status);
        document["reason"] = json!(reason);
        Ok(document)
    }

    /// Stops the batch for good.
    ///
    /// # Errors
    ///
    /// Returns a message when it already stopped.
    pub fn stop(&mut self) -> Result<Value, String> {
        self.current()?.stop()?;
        self.status()
    }

    /// Does whatever is pending and returns the open request, or why there is none.
    ///
    /// # Errors
    ///
    /// Returns a message when the runtime does not qualify or a write fails; nothing ran then
    /// beyond what the journals record, and a later call resumes.
    pub fn advance(&mut self, runner: &mut dyn Runner) -> Result<Value, String> {
        loop {
            if let Some(answer) = self.step(self.current()?, runner)? {
                return Ok(answer);
            }
        }
    }

    /// Takes one step of the latest campaign; `None` means that another step follows.
    fn step(
        &self,
        mut current: Campaign,
        runner: &mut dyn Runner,
    ) -> Result<Option<Value>, String> {
        if let Some(reason) = current.state().ended.clone() {
            return self.halted(current, "finished", &reason).map(Some);
        }
        let done = match current.state().phase.clone() {
            Phase::Created => current.calibrate(runner),
            Phase::Submitted(source) => current.approve_unreviewed(&source, runner),
            Phase::Requested(request) => {
                return self.open_request(&current, &request).map(Some);
            }
            Phase::Ready => return self.proceed(current),
            _ => Err("an execution has an unknown end; see the latest campaign".to_owned()),
        };
        match done {
            Ok(_) => Ok(None),
            Err(reason) => self.halted(current, "blocked", &reason).map(Some),
        }
    }

    /// Reserves the next attempt, links the next campaign or ends the batch.
    fn proceed(&self, mut current: Campaign) -> Result<Option<Value>, String> {
        if self.used(&current) >= self.authorization.attempts {
            let reason = "every authorized attempt was used";
            return self.halted(current, "finished", reason).map(Some);
        }
        if current.state().attempts >= current.spec().limits.proposals {
            drop(current);
            return match self.link()? {
                Some(reason) => self.halted(self.current()?, "finished", &reason).map(Some),
                None => Ok(None),
            };
        }
        match current.stop_reason() {
            Some(reason) => self.halted(current, "finished", &reason).map(Some),
            None => current.request().map(Some),
        }
    }

    /// Returns the stored document of the request that waits for a source.
    fn open_request(&self, current: &Campaign, request_sha256: &str) -> Result<Value, String> {
        let file = format!("requests/{}.json", current.state().attempts);
        let text = read_file(
            &segment(&self.directory, self.count()).join(file),
            spec::MAX_SPEC_BYTES,
        )
        .map_err(|error| format!("cannot read the open request: {error}"))?;
        if sha256(&text) != request_sha256 {
            return Err("the open request was changed".to_owned());
        }
        let request: Value = serde_json::from_slice(&text).map_err(|error| error.to_string())?;
        Ok(json!({
            "schema_version": spec::SCHEMA_VERSION,
            "status": "requested",
            "request_sha256": request_sha256,
            "request": request,
        }))
    }

    /// Charged and wall seconds that the batch has left.
    fn left(&self, campaigns: &[Campaign]) -> (u64, u64) {
        let charged: f64 = campaigns.iter().map(|each| each.state().charged).sum();
        let started = campaigns.first().and_then(|first| first.state().started);
        let elapsed = now().saturating_sub(started.unwrap_or_else(now));
        (
            (self.authorization.cpu_seconds as f64 - charged).max(0.0) as u64,
            self.authorization.elapsed_seconds.saturating_sub(elapsed),
        )
    }

    /// Why no further campaign may start, if anything forbids it.
    fn spent(&self, campaigns: &[Campaign], previous: &Campaign) -> Option<String> {
        let (cpu, wall) = self.left(campaigns);
        let patience = previous.spec().limits.patience.unwrap_or(u32::MAX);
        if cpu.min(wall) == 0 {
            Some("the budget of the batch is used".to_owned())
        } else if previous.state().stale >= patience {
            Some("the declared patience was reached".to_owned())
        } else {
            None
        }
    }

    /// The protocol of the next campaign, with the seed and what the batch has left.
    fn next_spec(&self, campaigns: &[Campaign], previous: &Campaign, seed: &Source) -> spec::Spec {
        let (cpu, wall) = self.left(campaigns);
        let mut spec = previous.spec().clone();
        spec.seed_sha256 = seed.sha256().to_owned();
        spec.limits.proposals = (self.authorization.attempts - self.used(previous)).min(SEGMENT);
        spec.limits.cpu_seconds = spec.limits.cpu_seconds.min(cpu);
        spec.limits.elapsed_seconds = spec.limits.elapsed_seconds.min(wall);
        spec
    }

    /// Starts the next campaign from the incumbent, or says why none can start.
    fn link(&self) -> Result<Option<String>, String> {
        let campaigns = self.campaigns()?;
        let previous = campaigns.last().ok_or("the batch has no campaign")?;
        if let Some(reason) = self.spent(&campaigns, previous) {
            return Ok(Some(reason));
        }
        let seed = previous.source(&previous.state().incumbent()?.sha256)?;
        let spec = self.next_spec(&campaigns, previous, &seed);
        let grant = Grant {
            batch_sha256: self.sha256.clone(),
            previous_sha256: previous.spec_sha256(),
            seen: previous.state().seen.clone(),
            stale: previous.state().stale,
        };
        self.append_campaign(spec, &seed, grant)?;
        Ok(None)
    }

    /// Creates the next campaign aside and renames it into place once it is complete.
    fn append_campaign(&self, spec: spec::Spec, seed: &Source, grant: Grant) -> Result<(), String> {
        let partial = self.directory.join("campaigns").join("partial");
        if partial.exists() {
            fs::remove_dir_all(&partial).map_err(|error| error.to_string())?;
        }
        Campaign::with_spec(&partial, spec, seed)?.authorize(grant)?;
        fs::rename(&partial, segment(&self.directory, self.count() + 1))
            .map_err(|error| format!("cannot link the next campaign: {error}"))
    }

    /// Binds a source to the open request and runs it under the authorization.
    ///
    /// # Errors
    ///
    /// Returns a message for a stale request or a runtime that does not qualify. A screened
    /// source stays open then and `advance` runs it later.
    pub fn submit(
        &mut self,
        request_sha256: &str,
        bytes: &[u8],
        provenance: crate::journal::Provenance,
        runner: &mut dyn Runner,
    ) -> Result<Value, String> {
        let mut current = self.current()?;
        if let Some(reason) = &current.state().ended {
            return Err(format!("the batch ended: {reason}"));
        }
        let submitted = current.submit(request_sha256, bytes, provenance)?;
        match current.state().phase.clone() {
            Phase::Submitted(source) => current.approve_unreviewed(&source, runner),
            _ => Ok(submitted),
        }
    }
}
