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
//! reason.
//!
//! Inputs/outputs: contract text in, [`Contract`] out.

use crate::Result;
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
            boundaries: tables(&document, "boundary")
                .map(boundary)
                .collect::<Result<_>>()?,
            exceptions: BTreeMap::new(),
        };
        tables(&document, "package").try_for_each(|entry| contract.add_package(entry))?;
        tables(&document, "exception").try_for_each(|entry| contract.add_exception(entry))?;
        Ok(contract)
    }

    /// Tell whether a repository path lies under an isolated layer.
    pub fn isolated(&self, path: &str) -> bool {
        self.layers
            .values()
            .any(|layer| layer.isolated && path.starts_with(&layer.root))
    }

    fn add_package(&mut self, entry: &Table) -> Result<()> {
        let path = string(entry, "path")?;
        let layer = string(entry, "layer")?;
        if !self.layers.contains_key(&layer) {
            return Err(format!("{CONTRACT}: {path} names unknown layer {layer}").into());
        }
        let modules = entry.get("modules").and_then(Value::as_table);
        let modules = modules
            .into_iter()
            .flatten()
            .filter_map(|(name, file)| Some((name.clone(), file.as_str()?.to_string())))
            .collect();
        let package = Package {
            layer,
            dependencies: strings(entry, "dependencies").into_iter().collect(),
            modules,
        };
        self.packages.insert(path, package);
        Ok(())
    }

    fn add_exception(&mut self, entry: &Table) -> Result<()> {
        let package = string(entry, "package")?;
        let reason = string(entry, "reason").unwrap_or_default();
        if reason.trim().is_empty() || !self.packages.contains_key(&package) {
            return Err(format!(
                "{CONTRACT}: exception of {package} needs a declared package and a reason"
            )
            .into());
        }
        let files = self.exceptions.entry(package).or_default();
        files.extend(strings(entry, "files"));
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

fn boundary(entry: &Table) -> Result<Boundary> {
    Ok(Boundary {
        rule: string(entry, "rule")?,
        modules: strings(entry, "modules"),
    })
}

fn layers(document: &Table) -> Result<BTreeMap<String, Layer>> {
    let declared = document.get("layers").and_then(Value::as_table);
    let declared = declared.ok_or_else(|| format!("{CONTRACT}: [layers] is missing"))?;
    let mut layers = BTreeMap::new();
    for (name, value) in declared {
        let entry = value
            .as_table()
            .ok_or_else(|| format!("{CONTRACT}: layer {name} is not a table"))?;
        let flag = |field: &str| entry.get(field).and_then(Value::as_bool) == Some(true);
        let layer = Layer {
            root: string(entry, "root")?,
            may_depend_on: strings(entry, "may_depend_on"),
            isolated: flag("isolated"),
            module_boundaries: flag("module_boundaries"),
        };
        layers.insert(name.clone(), layer);
    }
    Ok(layers)
}

fn tables<'t>(document: &'t Table, name: &str) -> impl Iterator<Item = &'t Table> {
    let entries = document.get(name).and_then(Value::as_array);
    entries.into_iter().flatten().filter_map(Value::as_table)
}

fn string(entry: &Table, field: &str) -> Result<String> {
    let value = entry.get(field).and_then(Value::as_str);
    value
        .map(str::to_string)
        .ok_or_else(|| format!("{CONTRACT}: an entry has no text field `{field}`").into())
}

fn strings(entry: &Table, field: &str) -> Vec<String> {
    let values = entry.get(field).and_then(Value::as_array);
    let values = values.into_iter().flatten();
    values
        .filter_map(|value| value.as_str().map(str::to_string))
        .collect()
}
