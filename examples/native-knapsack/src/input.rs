//! Bounded reads and strict JSON objects for untrusted files.
//!
//! Objective:
//! - Keep an oversized or loosely shaped file from reaching the problem modules.
//!
//! Technical approach:
//! - Reads stop one byte past the limit, which is enough to detect a larger source.
//! - `Object` deserializes only from a JSON object; a derived `serde` structure on its own
//!   also accepts an array with the fields in declaration order.
//!
//! Flow (pseudocode):
//! 1. Read at most `limit + 1` bytes and fail when the limit was passed.
//! 2. Hand the map entries of an object to the wrapped type.
//!
//! Important criteria:
//! - Unknown, missing and duplicate fields are still judged by the wrapped type.
//!
//! Inputs/Outputs:
//! - Input: a path or reader with a byte limit, or a deserializer.
//! - Output: the bytes, or the typed value.

use serde::Deserialize;
use serde::Deserializer;
use serde::de::MapAccess;
use serde::de::Visitor;
use serde::de::value::MapAccessDeserializer;
use std::fmt;
use std::fs::File;
use std::io;
use std::io::Read;
use std::marker::PhantomData;
use std::path::Path;

/// Reads a whole file of at most `limit` bytes.
///
/// # Errors
///
/// Returns the I/O error, or `ErrorKind::FileTooLarge` above the limit.
pub fn read_file(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    read_bounded(File::open(path)?, limit)
}

/// Reads a whole source of at most `limit` bytes, consuming at most `limit + 1`.
///
/// # Errors
///
/// Returns the I/O error, or `ErrorKind::FileTooLarge` above the limit.
pub fn read_bounded(source: impl Read, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    source.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!("file exceeds {limit} bytes"),
        ));
    }
    Ok(bytes)
}

/// Value that must be written as a JSON object.
#[derive(Clone, Copy, Debug)]
pub struct Object<T>(pub T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    /// Accepts a map and rejects every other shape.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

/// Visitor that forwards map entries to `T`.
struct ObjectVisitor<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
    type Value = Object<T>;

    /// Describes the only accepted shape.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object")
    }

    /// Deserializes the wrapped type from the map.
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        T::deserialize(MapAccessDeserializer::new(map)).map(Object)
    }
}
