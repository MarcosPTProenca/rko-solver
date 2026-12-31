//! Tests of the random-edit operators and of the fixed TSP reference.
//!
//! Objective:
//! - Show that each registered operator changes only its own site, reproducibly, and that the
//!   reference tour matches a known optimum.
//!
//! Technical approach:
//! - Small decoder texts with one kind of site each; many seeds enumerate every outcome.
//!
//! Flow (pseudocode):
//! 1. Draw edits of one source with many streams.
//! 2. Compare the set of results with the expected one.
//!
//! Important criteria:
//! - No container and no model is needed.
//!
//! Inputs/Outputs:
//! - Input: decoder texts and coordinates.
//! - Output: test verdicts.

use rko_evolve::edit::Operator;
use rko_evolve::edit::random_edit;
use rko_evolve::stream::Stream;
use rko_evolve::tour::reference_length;
use std::collections::BTreeSet;

/// Every distinct edit of `source` over many seeds.
fn outcomes(source: &str) -> BTreeSet<String> {
    (0..200)
        .filter_map(|seed| {
            let mut stream = Stream::new("test", &[seed]);
            random_edit(source, &mut stream).unwrap()
        })
        .map(|edit| edit.source)
        .collect()
}

/// Operators drawn for `source`.
fn operators(source: &str) -> Vec<Operator> {
    let drawn: Vec<Operator> = (0..200)
        .filter_map(|seed| {
            let mut stream = Stream::new("test", &[seed]);
            random_edit(source, &mut stream).unwrap()
        })
        .map(|edit| edit.operator)
        .collect();
    Operator::ALL
        .into_iter()
        .filter(|operator| drawn.contains(operator))
        .collect()
}

/// Expected set of edited sources.
fn set<const N: usize>(sources: [&str; N]) -> BTreeSet<String> {
    sources.map(str::to_owned).into()
}

#[test]
fn a_literal_is_doubled_or_halved() {
    assert_eq!(
        outcomes("const A: usize = 6;"),
        set(["const A: usize = 12;", "const A: usize = 3;"])
    );
    assert_eq!(
        outcomes("let a = 0.5f64 + t.0;"),
        set(["let a = 1.0f64 + t.0;", "let a = 0.25f64 + t.0;"])
    );
    assert_eq!(
        outcomes("for i in 0..1 {}"),
        set(["for i in 0..2 {}", "for i in 0..0 {}"])
    );
    assert!(outcomes("let zero = 0; let text = \"7 < 8\"; let v: Vec<u8>;").is_empty());
}

#[test]
fn a_comparison_is_reversed_but_not_generics_or_arrows() {
    let source = "fn f<T>(a: Vec<T>) -> bool { if a <= b { x => y } c > d }";
    assert_eq!(
        outcomes(source),
        set([
            "fn f<T>(a: Vec<T>) -> bool { if a >= b { x => y } c > d }",
            "fn f<T>(a: Vec<T>) -> bool { if a <= b { x => y } c < d }",
        ])
    );
    assert_eq!(
        outcomes("v.sort_by(|a, b| a.total_cmp(b));"),
        set(["v.sort_by(|a, b| a.total_cmp(b).reverse());"])
    );
}

#[test]
fn sort_key_terms_are_swapped() {
    let chain = "v.sort_by(|a, b| { k[*a].max(k[*b]).then_with(|| a.len()) });";
    assert!(
        outcomes(chain).contains("v.sort_by(|a, b| { a.len().then_with(|| k[*a].max(k[*b])) });")
    );
    let tuple = "v.sort_by_key(|&i| (w[i], p[i]));";
    assert_eq!(outcomes(tuple), set(["v.sort_by_key(|&i| (p[i], w[i]));"]));
}

#[test]
fn only_later_passes_of_decode_are_deleted() {
    let source = "fn polish(t: &mut T) {} pub fn decode(t: &mut T) { for a in t.a() { a.b(); } \
                  polish(t); while t.c() {} }";
    let edits = outcomes(source);
    assert_eq!(edits.len(), 2, "{edits:?}");
    assert!(edits.iter().all(|edit| edit.contains("for a in t.a()")));
    assert_eq!(operators(source), [Operator::Pass]);
}

#[test]
fn the_seed_decoders_of_both_families_have_sites() {
    let decoders = [
        include_str!("../../../../examples/native-knapsack/src/decoder.rs"),
        include_str!("../../../../examples/native-tsp/src/decoder.rs"),
    ];
    for source in decoders {
        assert_eq!(operators(source), [Operator::Comparison, Operator::SortKey]);
        for edit in outcomes(source) {
            assert_ne!(edit, source);
            assert!(edit.parse::<proc_macro2::TokenStream>().is_ok());
        }
    }
}

#[test]
fn the_reference_tour_finds_the_known_optimum() {
    let cities = [
        (12, 40),
        (55, 8),
        (31, 27),
        (60, 45),
        (4, 9),
        (38, 52),
        (22, 5),
        (47, 30),
    ];
    assert_eq!(reference_length(&cities).unwrap(), 198);
    assert!(reference_length(&cities[..3]).is_err());
}
