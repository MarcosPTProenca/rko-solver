//! PyO3 predicate-atom dictionary extraction for IR v2 declarative plans.
//!
//! Objective:
//! - Parse typed `PredicateAtom` dictionaries with explicit `PyBool` rejection before validation
//!   and compilation in `rko_core`.
//!
//! Technical approach:
//! - Delegate each `PredicateAtom` tag to focused single-variant extraction helpers so every
//!   function stays within `<= 7` cyclomatic complexity.
//!
//! Flow (pseudocode):
//! 1. Iterate Python list entries in `parse_predicates`.
//! 2. Match `"kind"` in `parse_predicate_atom` across static equality/membership helpers.
//! 3. Delegate relation, group-uniformity, capacity, and time-conflict variants.
//!
//! Important criteria:
//! - Zero `unsafe` code, zero `//` comments, and explicit `PyValueError` on unknown kinds.
//!
//! Inputs/Outputs:
//! - Input: Bound `PyList` of predicate dictionaries matching `predicate_lower.py`.
//! - Output: `Vec<PredicateAtom>` or `PyValueError`.

use crate::decoder_parse::{
    extract_i64_vec, optional_usize, require_bool, require_i64, require_item, require_list,
    require_string, require_usize,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rko_core::decoder::PredicateAtom;

pub(super) fn parse_predicates(items: &Bound<'_, PyList>) -> PyResult<Vec<PredicateAtom>> {
    items
        .iter()
        .map(|item| parse_predicate_atom(item.cast::<PyDict>()?))
        .collect()
}

fn parse_predicate_atom(entry: &Bound<'_, PyDict>) -> PyResult<PredicateAtom> {
    let kind = require_string(entry, "kind")?;
    match kind.as_str() {
        "entity_resource_attr_eq" => parse_entity_resource_eq(entry),
        "entity_attr_eq_const" => parse_const_eq(entry, true),
        "resource_attr_eq_const" => parse_const_eq(entry, false),
        "entity_attr_in_set" => parse_in_set(entry, true),
        "resource_attr_in_set" => parse_in_set(entry, false),
        _ => parse_rel_or_dynamic_atom(entry, &kind),
    }
}

fn parse_entity_resource_eq(entry: &Bound<'_, PyDict>) -> PyResult<PredicateAtom> {
    Ok(PredicateAtom::EntityResourceAttrEq {
        entity_attr: require_usize(entry, "entity_attr")?,
        resource_attr: require_usize(entry, "resource_attr")?,
    })
}

fn parse_const_eq(entry: &Bound<'_, PyDict>, is_entity: bool) -> PyResult<PredicateAtom> {
    let attr = require_usize(entry, "attr")?;
    let value = require_i64(entry, "value")?;
    if is_entity {
        Ok(PredicateAtom::EntityAttrEqConst { attr, value })
    } else {
        Ok(PredicateAtom::ResourceAttrEqConst { attr, value })
    }
}

fn parse_in_set(entry: &Bound<'_, PyDict>, is_entity: bool) -> PyResult<PredicateAtom> {
    let attr = require_usize(entry, "attr")?;
    let values = extract_i64_vec(&require_item(entry, "values")?, "values")?;
    if is_entity {
        Ok(PredicateAtom::EntityAttrInSet { attr, values })
    } else {
        Ok(PredicateAtom::ResourceAttrInSet { attr, values })
    }
}

fn parse_rel_or_dynamic_atom(entry: &Bound<'_, PyDict>, kind: &str) -> PyResult<PredicateAtom> {
    match kind {
        "compatible_entity_resource" => parse_compat_atom(entry, true),
        "compatible_entity_entity" => parse_compat_atom(entry, false),
        "same_entity_attr" => parse_same_attr_atom(entry),
        "capacity_fits" => Ok(PredicateAtom::CapacityFits {
            capacity_buffer: require_usize(entry, "capacity_buffer")?,
        }),
        "no_time_conflict" => parse_time_conflict_atom(entry),
        other => Err(PyValueError::new_err(format!(
            "unsupported predicate kind {other:?}"
        ))),
    }
}

fn parse_compat_atom(entry: &Bound<'_, PyDict>, entity_res: bool) -> PyResult<PredicateAtom> {
    let relation = require_usize(entry, "relation")?;
    let forbid = require_bool(entry, "forbid")?;
    if entity_res {
        Ok(PredicateAtom::CompatibleEntityResource { relation, forbid })
    } else {
        Ok(PredicateAtom::CompatibleEntityEntity { relation, forbid })
    }
}

fn parse_same_attr_atom(entry: &Bound<'_, PyDict>) -> PyResult<PredicateAtom> {
    let attr = require_usize(entry, "attr")?;
    let guards = require_list(entry, "resource_filter")?;
    Ok(PredicateAtom::SameEntityAttr {
        attr,
        resource_filter: parse_predicates(&guards)?,
    })
}

fn parse_time_conflict_atom(entry: &Bound<'_, PyDict>) -> PyResult<PredicateAtom> {
    Ok(PredicateAtom::NoTimeConflict {
        interval_table: require_usize(entry, "interval_table")?,
        entity_owner_attr: optional_usize(entry, "entity_owner_attr")?,
        resource_owner_attr: optional_usize(entry, "resource_owner_attr")?,
    })
}
