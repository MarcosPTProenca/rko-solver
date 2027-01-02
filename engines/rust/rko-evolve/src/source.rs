//! Bounded, screened and content-addressed decoder source.
//!
//! Objective:
//! - Reduce a proposal to one reviewable text whose exact bytes have one identity.
//!
//! Technical approach:
//! - Accept printable ASCII only, so the reviewed text cannot hide or reorder characters.
//! - Tokenize without executing or expanding anything and refuse identifiers that reach
//!   files, processes, other modules, foreign code or the output of the worker.
//!
//! Flow (pseudocode):
//! 1. Check size and characters.
//! 2. Tokenize and visit every token, including the contents of macro calls.
//! 3. Hash the bytes with SHA-256.
//!
//! Important criteria:
//! - The screen narrows what a reviewer has to look for. It is not the security boundary: the
//!   container is, and it must hold for sources that would pass or evade this screen.
//! - `crate` may only lead to `crate::instance`, the read-only problem data.
//!
//! Inputs/Outputs:
//! - Input: the bytes of a proposed `decoder.rs`.
//! - Output: `Source`, or the reason it was refused.

use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use sha2::Digest;
use sha2::Sha256;

/// Largest accepted decoder.
pub const MAX_BYTES: usize = 32 * 1024;

/// Identifiers that a decoder never needs.
pub const FORBIDDEN: &[&str] = &[
    "asm",
    "dbg",
    "env",
    "eprint",
    "eprintln",
    "export_name",
    "extern",
    "fs",
    "global_asm",
    "include",
    "include_bytes",
    "include_str",
    "io",
    "link",
    "link_section",
    "macro_rules",
    "mod",
    "naked_asm",
    "net",
    "no_mangle",
    "option_env",
    "os",
    "print",
    "println",
    "problem_package",
    "process",
    "rko_core",
    "serde",
    "serde_json",
    "static",
    "super",
    "thread",
    "thread_local",
    "time",
    "unsafe",
];

/// Lowercase hexadecimal SHA-256 of `bytes`.
#[must_use]
pub fn sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Whether `text` is a lowercase hexadecimal SHA-256.
#[must_use]
pub fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Decoder text that passed the screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    /// Exact text.
    text: String,
    /// Hash of the exact bytes.
    sha256: String,
}

impl Source {
    /// Screens the bytes of a decoder file.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if !(1..=MAX_BYTES).contains(&bytes.len()) {
            return Err(format!("source must have 1 to {MAX_BYTES} bytes"));
        }
        if !bytes
            .iter()
            .all(|byte| matches!(byte, b' '..=b'~' | b'\n' | b'\t'))
        {
            return Err("source must be printable ASCII with LF line ends".to_owned());
        }
        let text: String = bytes.iter().copied().map(char::from).collect();
        let tokens: TokenStream = text
            .parse()
            .map_err(|_| "source is not a sequence of Rust tokens".to_owned())?;
        screen(tokens)?;
        Ok(Self {
            text,
            sha256: sha256(bytes),
        })
    }

    /// The exact text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Identity of the source.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// Token trees of a stream, one nesting level at a time, without recursion.
pub(crate) struct Levels(Vec<TokenStream>);

impl Levels {
    /// Starts at the outermost level of `tokens`.
    pub(crate) fn new(tokens: TokenStream) -> Self {
        Self(vec![tokens])
    }
}

impl Iterator for Levels {
    type Item = Vec<TokenTree>;

    fn next(&mut self) -> Option<Self::Item> {
        let trees: Vec<TokenTree> = self.0.pop()?.into_iter().collect();
        for tree in &trees {
            if let TokenTree::Group(group) = tree {
                self.0.push(group.stream());
            }
        }
        Some(trees)
    }
}

/// Checks the identifiers of every level.
fn screen(tokens: TokenStream) -> Result<(), String> {
    for trees in Levels::new(tokens) {
        for (index, tree) in trees.iter().enumerate() {
            if let TokenTree::Ident(ident) = tree {
                check(&ident.to_string(), &trees[index + 1..])?;
            }
        }
    }
    Ok(())
}

/// Refuses a forbidden identifier and any path from `crate` other than `crate::instance`.
fn check(ident: &str, rest: &[TokenTree]) -> Result<(), String> {
    let ident = ident.trim_start_matches("r#");
    if FORBIDDEN.contains(&ident) {
        return Err(format!("source uses the forbidden identifier '{ident}'"));
    }
    if ident != "crate" || rest.is_empty() {
        return Ok(());
    }
    let next: Vec<String> = rest.iter().take(3).map(ToString::to_string).collect();
    if next == [":", ":", "instance"] {
        Ok(())
    } else {
        Err("source may only use 'crate::instance' of the package".to_owned())
    }
}
