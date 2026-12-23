//! Per-search endpoints for explicit Q-table import and export.
//!
//! Objective:
//! - Give each search at most one optional imported snapshot and one optional export slot, so
//!   that warm starts and captures never cross between searches or leak into a default run.
//!
//! Technical approach:
//! - `QTableExchange` holds an `Arc` of the imported snapshot shared by the whole portfolio
//!   (read-only) and, only when export is requested, a private `Mutex` slot per search.
//! - The adaptive adapter of a search publishes its final table into the slot when it is dropped,
//!   so every algorithm exports on every stop path without changing its signature. The engine
//!   takes the table once the search has ended and stamps its provenance.
//! - The default exchange has neither an import nor a slot, so no snapshot is ever created.
//!
//! Flow (pseudocode):
//! 1. The engine builds one exchange per search from the configuration.
//! 2. The adapter asks for the import matching its algorithm and, if exporting, clones the slot.
//! 3. When the adapter drops, it writes its snapshot into the slot.
//! 4. After the search, the engine takes the snapshot and attaches the provenance.
//!
//! Important criteria:
//! - A slot is written at most once per adaptive adapter and read only by the owning search.
//! - An import applies only to searches of the snapshot's algorithm.
//!
//! Inputs/Outputs:
//! - Input: an optional imported `QTableSnapshot` and an export flag.
//! - Output: the import for an algorithm, the export slot, and the taken snapshot.

use crate::config::Config;
use crate::mh::{Algorithm, Context, Spec};
use crate::qlearning::QLearning;
use crate::qlearning::snapshot::{Provenance, QTableSnapshot};
use crate::search::{Search, Stop};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

/// Shared slot in which an adaptive adapter publishes its final table.
pub type ExportSlot = Arc<Mutex<Option<QTableSnapshot>>>;

/// Import and export endpoints of one search.
#[derive(Clone, Debug, Default)]
pub struct QTableExchange {
    import: Option<Arc<QTableSnapshot>>,
    export: Option<ExportSlot>,
}

impl QTableExchange {
    /// Builds the endpoints of one search.
    ///
    /// # Arguments
    ///
    /// * `import` - Snapshot shared by the portfolio, or `None` for a cold start.
    /// * `export` - `true` allocates a private slot so the final table can be taken.
    ///
    /// # Returns
    ///
    /// The exchange with an import and/or an export slot as requested.
    #[must_use]
    pub fn new(import: Option<Arc<QTableSnapshot>>, export: bool) -> Self {
        Self {
            import,
            export: export.then(|| Arc::new(Mutex::new(None))),
        }
    }

    /// Builds the endpoints of one search from the portfolio configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - Portfolio configuration carrying the import and the export flag.
    ///
    /// # Returns
    ///
    /// The exchange of the search.
    #[must_use]
    pub fn from_config(config: &Config) -> Self {
        Self::new(config.qtable_import.clone(), config.qtable_export)
    }

    /// Returns the imported snapshot when it belongs to `algorithm`.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - Algorithm of the search asking for a warm start.
    ///
    /// # Returns
    ///
    /// The snapshot to load, or `None` when there is no import for this algorithm.
    #[must_use]
    pub fn import_for(&self, algorithm: Algorithm) -> Option<&QTableSnapshot> {
        self.import
            .as_deref()
            .filter(|snapshot| snapshot.algorithm == algorithm)
    }

    /// Returns a handle to the export slot, when export is enabled.
    ///
    /// # Returns
    ///
    /// A clone of the slot, or `None` when export is disabled.
    #[must_use]
    pub fn export_slot(&self) -> Option<ExportSlot> {
        self.export.clone()
    }

    /// Removes the published table of the search and stamps its provenance.
    ///
    /// # Arguments
    ///
    /// * `provenance` - Provenance of the finished search.
    ///
    /// # Returns
    ///
    /// The snapshot with its provenance, or `None` when export is disabled or nothing was
    /// published (for example, an offline search).
    #[must_use]
    pub fn take(&self, provenance: Provenance) -> Option<QTableSnapshot> {
        let slot = self.export.as_ref()?;
        let snapshot = slot.lock().ok()?.take()?;
        Some(snapshot.with_provenance(provenance))
    }
}

/// Adaptive controller of one search that publishes its final Q-table when it is dropped.
///
/// Every algorithm that learns online owns one of these, so the export does not depend on which
/// algorithm loop ends the search. It dereferences to `QLearning`, and dropping it on any stop
/// path writes the table into the search's export slot, when export was requested.
pub struct ExportedController {
    controller: QLearning,
    algorithm: Algorithm,
    slot: Option<ExportSlot>,
}

impl ExportedController {
    /// Builds the controller of a search and attaches its export slot.
    ///
    /// # Arguments
    ///
    /// * `spec` - Adaptive search specification.
    /// * `context` - Context of the search; supplies the import, the export slot and the RNG.
    ///
    /// # Returns
    ///
    /// The exported controller, warm-started when the search has a matching import.
    ///
    /// # Errors
    ///
    /// Returns `Stop::InvalidCost` when the graph cannot be built or the import cannot be loaded.
    pub fn for_search(spec: &Spec, context: &mut Context<'_, '_>) -> Result<Self, Stop> {
        let slot = context.search.qtable().export_slot();
        let controller = QLearning::for_context(spec, context)?;
        Ok(Self {
            controller,
            algorithm: spec.algorithm,
            slot,
        })
    }
}

impl Deref for ExportedController {
    type Target = QLearning;

    /// Exposes the wrapped controller for reads.
    ///
    /// # Returns
    ///
    /// A shared reference to the controller.
    fn deref(&self) -> &QLearning {
        &self.controller
    }
}

impl DerefMut for ExportedController {
    /// Exposes the wrapped controller for updates.
    ///
    /// # Returns
    ///
    /// An exclusive reference to the controller.
    fn deref_mut(&mut self) -> &mut QLearning {
        &mut self.controller
    }
}

impl Drop for ExportedController {
    /// Publishes the final Q-table into the export slot, if one was requested.
    ///
    /// A poisoned slot is skipped; the engine then reports no table for this search.
    fn drop(&mut self) {
        if let Some(slot) = self.slot.as_ref()
            && let Ok(mut guard) = slot.lock()
        {
            *guard = Some(self.controller.snapshot(self.algorithm));
        }
    }
}

impl<'a> Search<'a> {
    /// Attaches the Q-table import and export endpoints of this search.
    ///
    /// # Arguments
    ///
    /// * `qtable` - Endpoints built from the portfolio configuration.
    ///
    /// # Returns
    ///
    /// The search with the endpoints attached.
    #[must_use]
    pub fn with_qtable(mut self, qtable: QTableExchange) -> Self {
        self.qtable = qtable;
        self
    }

    /// Returns the Q-table endpoints of this search.
    ///
    /// # Returns
    ///
    /// A shared reference to the endpoints.
    #[must_use]
    pub fn qtable(&self) -> &QTableExchange {
        &self.qtable
    }
}
