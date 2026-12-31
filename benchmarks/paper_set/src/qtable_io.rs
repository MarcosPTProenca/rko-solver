//! File-backed Q-table snapshot import and atomic export with I/O timing for `rko-paper-set`.
//!
//! Objective:
//! - Load and validate `RKO-QTABLE 1` snapshot files for warm-start experiments and export
//!   learned snapshots atomically while measuring serialization and disk I/O overhead.
//!
//! Technical approach:
//! - Import reads at most `MAX_SNAPSHOT_BYTES` of UTF-8 snapshot text from disk and decodes it
//!   via `QTableSnapshot::decode`.
//! - Export encodes the first captured adaptive snapshot from `PortfolioResult::reports`, writes
//!   it to a sibling temporary file, and renames it atomically onto the target path.
//! - Elapsed wall time and serialized byte size are returned in `QTableIoStats` for JSON output.
//!
//! Flow (pseudocode):
//! 1. `load_qtable(path)`: time the bounded read + `QTableSnapshot::decode`.
//! 2. `export_qtable(result, path)`: find first `report.qtable`, encode, write temp file, rename.
//! 3. `QTableIoStats::json_field()`: emit the `qtable_io` JSON member, or nothing when no
//!    snapshot was read or written, so default output is unchanged.
//!
//! Important criteria:
//! - Reject malformed snapshots and missing export tables explicitly; never silently ignore errors.
//! - Never write partial snapshot files to the target path.
//!
//! Inputs/Outputs:
//! - Input: filesystem paths and finished `PortfolioResult`.
//! - Output: `Arc<QTableSnapshot>` and `QTableIoStats`.

use rko_core::qlearning::QTableSnapshot;
use rko_core::report::PortfolioResult;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Largest accepted snapshot file in bytes.
const MAX_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024;

/// Measured Q-table snapshot import/export I/O overhead.
#[derive(Clone, Copy, Debug, Default)]
pub struct QTableIoStats {
    /// Seconds spent reading and decoding the imported snapshot (zero if unused).
    pub import_s: f64,
    /// Seconds spent encoding and atomically writing the exported snapshot (zero if unused).
    pub export_s: f64,
    /// Serialized snapshot byte count (import or export; zero if neither was used).
    pub bytes: usize,
}

impl QTableIoStats {
    /// Renders the `qtable_io` JSON member with its trailing comma.
    ///
    /// Returns an empty string when no snapshot was read or written.
    #[must_use]
    pub fn json_field(self) -> String {
        if self.bytes == 0 {
            return String::new();
        }
        format!(
            "\"qtable_io\":{{\"import_s\":{:.6},\"export_s\":{:.6},\"bytes\":{}}},",
            self.import_s, self.export_s, self.bytes
        )
    }
}

/// Reads and decodes a `RKO-QTABLE 1` snapshot file, measuring I/O time and byte size.
///
/// # Arguments
///
/// * `path` - Filesystem path to the UTF-8 snapshot document.
///
/// # Errors
///
/// Returns an error if reading the file fails, the file exceeds `MAX_SNAPSHOT_BYTES`, or
/// `QTableSnapshot::decode` rejects the document.
pub fn load_qtable(path: &Path) -> Result<(Arc<QTableSnapshot>, QTableIoStats), String> {
    let start = Instant::now();
    let mut text = String::new();
    let bytes = File::open(path)
        .and_then(|file| file.take(MAX_SNAPSHOT_BYTES + 1).read_to_string(&mut text))
        .map_err(|err| format!("failed to read Q-table '{}': {err}", path.display()))?;
    if bytes as u64 > MAX_SNAPSHOT_BYTES {
        return Err(format!(
            "Q-table '{}' exceeds {MAX_SNAPSHOT_BYTES} bytes",
            path.display()
        ));
    }
    let snapshot = QTableSnapshot::decode(&text)
        .map_err(|err| format!("invalid Q-table '{}': {err}", path.display()))?;
    let stats = QTableIoStats {
        import_s: start.elapsed().as_secs_f64(),
        export_s: 0.0,
        bytes,
    };
    Ok((Arc::new(snapshot), stats))
}

/// Encodes and atomically writes the first exported snapshot from `result` to `path`.
///
/// # Arguments
///
/// * `result` - Completed portfolio result containing at least one exported Q-table.
/// * `path` - Destination file path.
///
/// # Errors
///
/// Returns an error if no snapshot was captured or if writing/renaming fails.
pub fn export_qtable(result: &PortfolioResult, path: &Path) -> Result<(f64, usize), String> {
    let snapshot = result
        .reports
        .iter()
        .find_map(|report| report.qtable.as_ref())
        .ok_or_else(|| "no exported Q-table snapshot found in portfolio reports".to_owned())?;
    let start = Instant::now();
    let encoded = snapshot.encode();
    let bytes = encoded.len();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create '{}': {err}", parent.display()))?;
    }
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp_path, encoded.as_bytes())
        .map_err(|err| format!("failed to write '{}': {err}", tmp_path.display()))?;
    fs::rename(&tmp_path, path)
        .map_err(|err| format!("failed to rename onto '{}': {err}", path.display()))?;
    Ok((start.elapsed().as_secs_f64(), bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rko_core::mh::Algorithm;
    use rko_core::qlearning::{Provenance, SnapshotState};

    #[test]
    fn roundtrip_load_and_rejects_malformed() {
        let dir = std::env::temp_dir().join(format!("rko_qtable_io_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let good_path = dir.join("good.qtable");
        let bad_path = dir.join("bad.qtable");
        let snapshot = QTableSnapshot {
            algorithm: Algorithm::Brkga,
            provenance: Provenance {
                dimension: 10,
                seed: 243,
                evaluations: 100,
                index: 0,
            },
            states: vec![SnapshotState {
                parameters: vec![1.0],
                actions: vec![(0, 0.25)],
            }],
        };
        fs::write(&good_path, snapshot.encode()).expect("write good snapshot");
        let (loaded, stats) = load_qtable(&good_path).expect("load good snapshot");
        assert_eq!(*loaded, snapshot);
        assert!(stats.bytes > 0);
        assert!(stats.import_s >= 0.0);

        fs::write(&bad_path, "NOT-A-QTABLE\n").expect("write bad snapshot");
        assert!(load_qtable(&bad_path).is_err());
        let oversized = usize::try_from(MAX_SNAPSHOT_BYTES + 1).expect("limit fits usize");
        fs::write(&bad_path, vec![b'x'; oversized]).expect("write oversized snapshot");
        assert!(
            load_qtable(&bad_path)
                .expect_err("oversized snapshot")
                .contains("exceeds")
        );
        assert!(QTableIoStats::default().json_field().is_empty());
        assert!(stats.json_field().starts_with("\"qtable_io\":{"));
        let _ = fs::remove_file(&good_path);
        let _ = fs::remove_file(&bad_path);
        let _ = fs::remove_dir(&dir);
    }
}
