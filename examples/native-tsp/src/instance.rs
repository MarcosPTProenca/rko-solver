//! Typed, validated and immutable reader of a TSPLIB subset.
//!
//! Objective:
//! - Turn an untrusted TSPLIB file into data the search can trust without further checks.
//!
//! Technical approach:
//! - Bounded read, a line parser that accepts only the documented keywords, then semantic
//!   checks and a distance matrix computed once.
//!
//! Flow (pseudocode):
//! 1. Read the file with the `MAX_FILE_BYTES` limit and require UTF-8.
//! 2. Read `KEYWORD : value` lines up to `NODE_COORD_SECTION`.
//! 3. Read `id x y` lines up to `EOF` or the end of the file.
//! 4. Check the header, the city count, the ids and the coordinates.
//! 5. Compute the rounded distances.
//!
//! Important criteria:
//! - Keywords: `NAME`, `TYPE : TSP`, `DIMENSION`, `EDGE_WEIGHT_TYPE : EUC_2D`, each exactly
//!   once, and any number of `COMMENT`. Every other keyword or section is rejected by name.
//! - Ids are 1 to `DIMENSION` in any order; the index of a city is its id minus one.
//! - Coordinates are finite and at most `MAX_COORDINATE` in magnitude.
//! - An `Instance` cannot be modified after loading.
//!
//! Inputs/Outputs:
//! - Input: a TSPLIB file with node coordinates.
//! - Output: `Instance`, or `InstanceError` naming the violated rule.

use crate::input::read_file;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// Largest accepted instance file.
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Smallest accepted number of cities.
pub const MIN_CITIES: usize = 3;
/// Largest accepted number of cities; the distance matrix grows with its square.
pub const MAX_CITIES: usize = 2_000;
/// Largest accepted coordinate magnitude.
pub const MAX_COORDINATE: f64 = 1e6;
/// Header keywords that must appear exactly once.
const REQUIRED: [&str; 4] = ["NAME", "TYPE", "DIMENSION", "EDGE_WEIGHT_TYPE"];

/// Validated, immutable TSP instance.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Value of `NAME`.
    name: String,
    /// Coordinates by city index.
    coordinates: Vec<(f64, f64)>,
    /// Rounded distances in row-major order.
    distances: Vec<u32>,
}

/// Reason an instance was rejected.
#[derive(Debug)]
pub enum InstanceError {
    /// The file could not be read or is larger than `MAX_FILE_BYTES`.
    Io(std::io::Error),
    /// A line does not follow the format.
    Malformed {
        /// One-based line number.
        line: usize,
        /// Violated rule.
        reason: String,
    },
    /// The file uses a TSPLIB feature outside the subset.
    Unsupported(String),
    /// A semantic rule was violated.
    Invalid(String),
}

impl fmt::Display for InstanceError {
    /// Writes a one-line diagnostic.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "cannot read instance: {error}"),
            Self::Malformed { line, reason } => {
                write!(formatter, "malformed instance: line {line}: {reason}")
            }
            Self::Unsupported(feature) => write!(formatter, "unsupported instance: {feature}"),
            Self::Invalid(message) => write!(formatter, "invalid instance: {message}"),
        }
    }
}

impl std::error::Error for InstanceError {}

/// Numbered non-blank line.
type Line<'a> = (usize, &'a str);

/// One parsed `id x y` line.
type Node = (usize, f64, f64);

impl Instance {
    /// Loads and validates an instance file with a bounded read.
    ///
    /// # Errors
    ///
    /// Returns `InstanceError` for unreadable, oversized, malformed or invalid files.
    pub fn load(path: &Path) -> Result<Self, InstanceError> {
        Self::parse(&read_file(path, MAX_FILE_BYTES).map_err(InstanceError::Io)?)
    }

    /// Parses and validates an instance document.
    ///
    /// # Errors
    ///
    /// Returns `InstanceError` for malformed, unsupported or invalid documents.
    pub fn parse(bytes: &[u8]) -> Result<Self, InstanceError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| InstanceError::Invalid("the file is not UTF-8".to_owned()))?;
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(index, line)| (index + 1, line.trim()))
            .filter(|(_, line)| !line.is_empty());
        let header = read_header(&mut lines)?;
        let dimension = check_header(&header)?;
        let nodes = read_nodes(&mut lines)?;
        let coordinates = place(&nodes, dimension).map_err(InstanceError::Invalid)?;
        Ok(Self {
            name: header["NAME"].to_owned(),
            distances: distances(&coordinates),
            coordinates,
        })
    }

    /// Name declared by the file.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// City coordinates; the index of a city is the index of its random key.
    #[must_use]
    pub fn coordinates(&self) -> &[(f64, f64)] {
        &self.coordinates
    }

    /// Rounded distance between two city indices.
    #[must_use]
    pub fn distance(&self, from: usize, to: usize) -> u64 {
        u64::from(self.distances[from * self.coordinates.len() + to])
    }
}

/// Reads the keyword lines, consuming `NODE_COORD_SECTION`.
fn read_header<'a>(
    lines: &mut impl Iterator<Item = Line<'a>>,
) -> Result<HashMap<&'a str, &'a str>, InstanceError> {
    let mut header = HashMap::new();
    for (line, text) in lines {
        if text == "NODE_COORD_SECTION" {
            return Ok(header);
        }
        let (keyword, value) = text.split_once(':').unwrap_or((text, ""));
        let (keyword, value) = (keyword.trim(), value.trim());
        if keyword == "COMMENT" {
            continue;
        }
        if !REQUIRED.contains(&keyword) {
            return Err(InstanceError::Unsupported(format!("keyword '{keyword}'")));
        }
        if value.is_empty() || header.insert(keyword, value).is_some() {
            let reason = format!("{keyword} needs exactly one value");
            return Err(InstanceError::Malformed { line, reason });
        }
    }
    Err(InstanceError::Invalid(
        "NODE_COORD_SECTION is missing".to_owned(),
    ))
}

/// Checks the header values and returns the declared city count.
fn check_header(header: &HashMap<&str, &str>) -> Result<usize, InstanceError> {
    if let Some(keyword) = REQUIRED.iter().find(|name| !header.contains_key(*name)) {
        return Err(InstanceError::Invalid(format!("{keyword} is missing")));
    }
    for (keyword, supported) in [("TYPE", "TSP"), ("EDGE_WEIGHT_TYPE", "EUC_2D")] {
        if header[keyword] != supported {
            let feature = format!("{keyword} '{}', only {supported}", header[keyword]);
            return Err(InstanceError::Unsupported(feature));
        }
    }
    header["DIMENSION"]
        .parse()
        .ok()
        .filter(|count| (MIN_CITIES..=MAX_CITIES).contains(count))
        .ok_or_else(|| {
            InstanceError::Invalid(format!(
                "DIMENSION must be from {MIN_CITIES} to {MAX_CITIES}"
            ))
        })
}

/// Reads the coordinate lines up to `EOF`, after which nothing may follow.
fn read_nodes<'a>(lines: &mut impl Iterator<Item = Line<'a>>) -> Result<Vec<Node>, InstanceError> {
    let mut nodes = Vec::new();
    for (line, text) in lines.by_ref() {
        if text == "EOF" {
            break;
        }
        nodes.push(node(text).ok_or_else(|| InstanceError::Malformed {
            line,
            reason: "expected 'id x y'".to_owned(),
        })?);
    }
    match lines.next() {
        None => Ok(nodes),
        Some((line, _)) => Err(InstanceError::Malformed {
            line,
            reason: "content after EOF".to_owned(),
        }),
    }
}

/// Parses one `id x y` line.
fn node(text: &str) -> Option<Node> {
    let mut fields = text.split_whitespace();
    let node = (
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
    );
    fields.next().is_none().then_some(node)
}

/// Orders the coordinates by id, returning the first violated rule.
fn place(nodes: &[Node], dimension: usize) -> Result<Vec<(f64, f64)>, String> {
    if nodes.len() != dimension {
        let count = nodes.len();
        return Err(format!("{count} coordinates, DIMENSION is {dimension}"));
    }
    let mut placed = vec![None; dimension];
    for &(id, x, y) in nodes {
        if [x, y]
            .iter()
            .any(|v| !v.is_finite() || v.abs() > MAX_COORDINATE)
        {
            return Err(format!("city {id}: coordinate not within 1e6 of zero"));
        }
        let slot = id.checked_sub(1).and_then(|index| placed.get_mut(index));
        let Some(slot) = slot else {
            return Err(format!("city id {id} is not from 1 to {dimension}"));
        };
        if slot.replace((x, y)).is_some() {
            return Err(format!("duplicate city id {id}"));
        }
    }
    Ok(placed.into_iter().flatten().collect())
}

/// Row-major matrix of distances rounded to the nearest integer.
fn distances(coordinates: &[(f64, f64)]) -> Vec<u32> {
    let mut matrix = Vec::with_capacity(coordinates.len() * coordinates.len());
    for &(x1, y1) in coordinates {
        for &(x2, y2) in coordinates {
            let (dx, dy) = (x1 - x2, y1 - y2);
            matrix.push(((dx * dx + dy * dy).sqrt() + 0.5) as u32);
        }
    }
    matrix
}
