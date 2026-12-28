//! Tests of the source screen and of the exact reference.
//!
//! Objective:
//! - Show what the screen refuses and that ordinary decoders pass.
//!
//! Technical approach:
//! - One short source per rule, including spellings that avoid the plain identifier.
//!
//! Flow (pseudocode):
//! 1. Accept the maintained decoder.
//! 2. Refuse each escape and check the reason.
//!
//! Important criteria:
//! - Words inside literals and comments are not identifiers and stay allowed.
//!
//! Inputs/Outputs:
//! - Input: source texts and small instances.
//! - Output: test verdicts.

use problem_package::instance::Instance;
use rko_evolve::reference;
use rko_evolve::source::Source;
use rko_evolve::spec::Direction;

#[test]
fn accepts_the_maintained_decoder_and_harmless_words() {
    let seed = include_bytes!("../../../../examples/native-knapsack/src/decoder.rs");
    assert!(Source::parse(seed).is_ok());
    let tsp_seed = include_bytes!("../../../../examples/native-tsp/src/decoder.rs");
    assert!(Source::parse(tsp_seed).is_ok());
    for text in [
        "/// Reads no file with std::fs.\npub(crate) fn f() {}",
        "const NAME: &str = \"unsafe extern static\";",
        "use crate::instance::Item;\nuse std::cmp::Ordering;",
    ] {
        assert!(Source::parse(text.as_bytes()).is_ok(), "{text}");
    }
}

#[test]
fn refuses_paths_out_of_the_decoder() {
    for (text, word) in [
        (
            "const A: &str = include_str!(\"/etc/passwd\");",
            "include_str",
        ),
        (
            "const A: &[u8] = include_bytes!(\"verify.rs\");",
            "include_bytes",
        ),
        ("include!(\"other.rs\");", "include"),
        ("const A: &str = env!(\"HOME\");", "env"),
        (
            "const A: Option<&str> = option_env!(\"HOME\");",
            "option_env",
        ),
        ("#[path = \"/tmp/x.rs\"] mod x;", "mod"),
        ("extern \"C\" { fn abort(); }", "extern"),
        ("#[link(name = \"c\")] struct A;", "link"),
        ("fn f() { unsafe {} }", "unsafe"),
        ("use std::{cmp, fs as cmp2};", "fs"),
        ("use std::r#fs::read;", "fs"),
        ("fn f() { std::process::exit(0) }", "process"),
        ("fn f() { println!(\"{}\", 1) }", "println"),
        ("fn f() { vec![std::io::stdout()]; }", "io"),
        ("fn f() { std::net::TcpStream::connect(\"a\"); }", "net"),
        ("fn f() { std::thread::spawn(|| ()); }", "thread"),
        ("static A: u8 = 0;", "static"),
        ("macro_rules! m { () => {} }", "macro_rules"),
        ("use rko_core::engine;", "rko_core"),
        ("use super::verify;", "super"),
    ] {
        let error = Source::parse(text.as_bytes()).unwrap_err();
        assert!(error.contains(&format!("'{word}'")), "{text}: {error}");
    }
    for text in [
        "use crate::input::read_file;",
        "use crate::{input, instance};",
        "use crate as root;",
        "use crate::*;",
        "fn f() { vec![crate::solve::portfolio()]; }",
    ] {
        let error = Source::parse(text.as_bytes()).unwrap_err();
        assert!(error.contains("crate::instance"), "{text}: {error}");
    }
}

#[test]
fn refuses_text_that_a_reviewer_could_misread() {
    for bytes in [
        "/* \u{202e} */".as_bytes(),
        "fn \u{0430}() {}".as_bytes(),
        b"fn a() {}\r\n",
        b"fn a() {}\x1b[2K",
        b"\xff",
        b"",
        b"fn a( {}",
    ] {
        assert!(Source::parse(bytes).is_err());
    }
}

#[test]
fn deep_nesting_does_not_exhaust_the_stack() {
    let depth = 16 * 1024;
    let text = format!("{}{}", "(".repeat(depth), ")".repeat(depth));
    let _ = Source::parse(text.as_bytes());
}

#[test]
fn the_reference_matches_enumeration() {
    let text = include_bytes!("../../../../examples/native-knapsack/instances/tiny.json");
    let instance = Instance::parse(text).unwrap();
    let items = instance.items();
    let best = (0_u32..1 << items.len())
        .filter_map(|mask| {
            let chosen = (0..items.len()).filter(|index| mask >> index & 1 == 1);
            let (weight, profit) = chosen.fold((0, 0), |(weight, profit), index| {
                (weight + items[index].weight, profit + items[index].profit)
            });
            (weight <= instance.capacity()).then_some(profit)
        })
        .max()
        .unwrap();
    assert_eq!(reference::optimum(&instance), Ok(best));
    assert!(reference::greedy(&instance) <= best);
    assert_eq!(reference::loss(10, 7), Ok(0.3));
    assert!(reference::loss(10, 11).is_err());
    assert_eq!(
        reference::external_loss(Direction::Minimize, Some(100.0), 125.0),
        Ok(0.25)
    );
    assert_eq!(
        reference::external_loss(Direction::Maximize, Some(100.0), 80.0),
        Ok(0.20)
    );
    assert_eq!(
        reference::external_loss(Direction::Minimize, None, 42.0),
        Ok(42.0)
    );
    assert_eq!(
        reference::external_loss(Direction::Maximize, None, 42.0),
        Ok(-42.0)
    );
    assert!(reference::external_loss(Direction::Minimize, Some(0.0), 10.0).is_err());
    assert!(reference::external_loss(Direction::Minimize, None, f64::NAN).is_err());
}
