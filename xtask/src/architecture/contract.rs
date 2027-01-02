//! Declared package and module boundaries.
//!
//! Objective: read `architecture.toml` into typed rules.
//!
//! Approach: deserialize the document by hand from its TOML value, so a malformed entry names the
//! contract and the field.
//!
//! Flow: parse, build layers, packages, boundaries and exceptions, then reject unsound entries.
//!
//! Criteria: every package names a declared layer; every exception names a declared package and a
//! reason. A field of the wrong type is an error, because dropping it would disable its rule.
//!
//! Inputs/outputs: contract text in, [`Contract`] out.

use crate::Result;
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet};
use toml::{Table, Value};

/// File that holds the contract.
pub const CONTRACT: &str = "architecture.toml";

/// Rules of one layer.
pub struct Layer {
    /// Directory prefix of its packages.
    pub root: String,
    /// Layers its packages may depend on by path.
    pub may_depend_on: Vec<String>,
    /// Whether the layer is never compiled and never reachable from a product package.
    pub isolated: bool,
    /// Whether the module boundaries apply to its packages.
    pub module_boundaries: bool,
}

/// One declared package.
pub struct Package {
    /// Layer name.
    pub layer: String,
    /// Allowed direct dependencies, as `<kind> <name> <source>`.
    pub dependencies: BTreeSet<String>,
    /// Source file by module name.
    pub modules: BTreeMap<String, String>,
}

/// Modules that must compile without the rest of their package.
pub struct Boundary {
    /// Rule name.
    pub rule: String,
    /// Allowed modules.
    pub modules: Vec<String>,
}

/// Parsed contract.
pub struct Contract {
    /// Layers by name.
    pub layers: BTreeMap<String, Layer>,
    /// Packages by directory.
    pub packages: BTreeMap<String, Package>,
    /// Module boundaries.
    pub boundaries: Vec<Boundary>,
    /// Reviewed foreign files by package directory.
    pub exceptions: BTreeMap<String, BTreeSet<String>>,
}

impl Contract {
    /// Parse and validate a contract.
    pub fn parse(text: &str) -> Result<Self> {
        let document = versioned(text)?;
        let mut contract = Self {
            layers: layers(&document)?,
            packages: BTreeMap::new(),
            boundaries: Vec::new(),
            exceptions: BTreeMap::new(),
        };
        contract.add_each(&document, "boundary", Self::add_boundary)?;
        contract.add_each(&document, "package", Self::add_package)?;
        contract.add_each(&document, "exception", Self::add_exception)?;
        Ok(contract)
    }

    /// Tell whether a repository path lies under an isolated layer.
    pub fn isolated(&self, path: &str) -> bool {
        self.layers
            .values()
            .any(|layer| layer.isolated && path.starts_with(&layer.root))
    }

    fn add_each(
        &mut self,
        document: &Table,
        name: &str,
        add: fn(&mut Self, &Table) -> Result<()>,
    ) -> Result<()> {
        let entries: Vec<Table> = defaulted(document, name)?;
        entries.iter().try_for_each(|entry| add(self, entry))
    }

    fn add_boundary(&mut self, entry: &Table) -> Result<()> {
        self.boundaries.push(Boundary {
            rule: required(entry, "rule")?,
            modules: required(entry, "modules")?,
        });
        Ok(())
    }

    fn add_package(&mut self, entry: &Table) -> Result<()> {
        let path: String = required(entry, "path")?;
        let layer: String = required(entry, "layer")?;
        if !self.layers.contains_key(&layer) {
            return Err(format!("{CONTRACT}: {path} names unknown layer {layer}").into());
        }
        let package = Package {
            layer,
            dependencies: defaulted(entry, "dependencies")?,
            modules: defaulted(entry, "modules")?,
        };
        self.packages.insert(path, package);
        Ok(())
    }

    fn add_exception(&mut self, entry: &Table) -> Result<()> {
        let package: String = required(entry, "package")?;
        let reason: String = defaulted(entry, "reason")?;
        if reason.trim().is_empty() || !self.packages.contains_key(&package) {
            return Err(format!(
                "{CONTRACT}: exception of {package} needs a declared package and a reason"
            )
            .into());
        }
        let files = self.exceptions.entry(package).or_default();
        files.extend(required::<Vec<String>>(entry, "files")?);
        Ok(())
    }
}

fn versioned(text: &str) -> Result<Table> {
    let document: Table = text
        .parse()
        .map_err(|error| format!("{CONTRACT}: {error}"))?;
    if document.get("version").and_then(Value::as_integer) != Some(1) {
        return Err(format!("{CONTRACT}: version must be 1").into());
    }
    Ok(document)
}

fn layers(document: &Table) -> Result<BTreeMap<String, Layer>> {
    let declared: BTreeMap<String, Table> = required(document, "layers")?;
    let mut layers = BTreeMap::new();
    for (name, entry) in &declared {
        let layer = Layer {
            root: required(entry, "root")?,
            may_depend_on: required(entry, "may_depend_on")?,
            isolated: defaulted(entry, "isolated")?,
            module_boundaries: defaulted(entry, "module_boundaries")?,
        };
        layers.insert(name.clone(), layer);
    }
    Ok(layers)
}

fn defaulted<T: DeserializeOwned + Default>(entry: &Table, field: &str) -> Result<T> {
    Ok(optional(entry, field)?.unwrap_or_default())
}

fn required<T: DeserializeOwned>(entry: &Table, field: &str) -> Result<T> {
    optional(entry, field)?
        .ok_or_else(|| format!("{CONTRACT}: an entry has no field `{field}`").into())
}

fn optional<T: DeserializeOwned>(entry: &Table, field: &str) -> Result<Option<T>> {
    let value = entry.get(field).cloned().map(Value::try_into).transpose();
    value.map_err(|error| format!("{CONTRACT}: field `{field}`: {error}").into())
}
