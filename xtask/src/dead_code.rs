//! Items that nothing in the repository names.
//!
//! Objective: find public items that the compiler cannot report as dead, because another crate
//! might use them.
//!
//! Approach: `rustc` already rejects unused private items, imports and variables under
//! `-D warnings`. For the rest, compare names as `vulture` does for Python: an item is a candidate
//! when its name appears in no Rust source except where it is declared.
//!
//! Flow: count every word of every Rust source, list the declarations of the measured sources,
//! keep the names whose occurrences are all declarations.
//!
//! Criteria: tests, benchmarks, examples and string literals count as use, because format strings and
//! derive attributes name items. Members of trait implementations, test functions, the global
//! allocator, `main` and names that start with `_` are never candidates. A name shared with
//! unrelated code hides a dead item, so the check reports too little rather than too much.
//!
//! Inputs/outputs: measured sources and all Rust sources in, `path:line: name` findings out.

use crate::lexer::{Kind, Token, tokenize};
use crate::repository::Source;
use std::collections::HashMap;

const DECLARING: [&str; 8] = [
    "fn",
    "struct",
    "enum",
    "trait",
    "type",
    "const",
    "static",
    "macro_rules",
];

/// List the unused items of the measured sources.
pub fn candidates(measured: &[Source], all: &[Source]) -> Vec<String> {
    let words = words(all);
    let mut declared: HashMap<&str, usize> = HashMap::new();
    let mut found = Vec::new();
    for source in measured {
        for name in declarations(&source.text) {
            *declared.entry(name.text).or_default() += 1;
            found.push((source, name));
        }
    }
    found.retain(|(_, name)| words.get(name.text) == declared.get(name.text));
    found
        .iter()
        .map(|(source, name)| format!("{}:{}: {}", source.path, name.line, name.text))
        .collect()
}

fn words(sources: &[Source]) -> HashMap<&str, usize> {
    let mut words: HashMap<&str, usize> = HashMap::new();
    let tokens = sources.iter().flat_map(|source| tokenize(&source.text));
    for token in tokens.filter(|token| matches!(token.kind, Kind::Word | Kind::Literal)) {
        let text = token.text;
        for word in text.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
            *words.entry(word).or_default() += 1;
        }
    }
    words
}

/// Position inside the items of one source.
#[derive(Default)]
struct Scope {
    braces: Vec<bool>,
    implements_trait: bool,
    exempt: bool,
}

impl Scope {
    fn enter(&mut self, tokens: &[Token<'_>], at: usize) {
        match tokens[at].text {
            "impl" if follows(tokens, at, &["", "}", ";", "]", "{", "unsafe"]) => {
                self.implements_trait = implements_trait(&tokens[at..]);
            }
            "{" => self.braces.push(std::mem::take(&mut self.implements_trait)),
            "}" => drop(self.braces.pop()),
            "test" | "global_allocator" => self.exempt |= follows(tokens, at, &["["]),
            _ => {}
        }
    }
}

fn declarations(source: &str) -> Vec<Token<'_>> {
    let mut tokens = tokenize(source);
    tokens.retain(|token| token.kind != Kind::Comment);
    let mut scope = Scope::default();
    let mut found = Vec::new();
    for at in 0..tokens.len() {
        scope.enter(&tokens, at);
        let Some(name) = declared_name(&tokens[at..]) else {
            continue;
        };
        let exempt = std::mem::take(&mut scope.exempt);
        if !exempt && scope.braces.last() != Some(&true) {
            found.push(name);
        }
    }
    found
}

fn declared_name<'a>(tokens: &[Token<'a>]) -> Option<Token<'a>> {
    const MODIFIERS: [&str; 6] = ["fn", "unsafe", "extern", "async", "mut", "main"];
    if !DECLARING.contains(&tokens[0].text) {
        return None;
    }
    let name = tokens[1..].iter().find(|token| token.text != "!")?;
    let named = name.kind == Kind::Word && !name.text.starts_with('_');
    (named && !MODIFIERS.contains(&name.text)).then_some(*name)
}

fn follows(tokens: &[Token<'_>], at: usize, previous: &[&str]) -> bool {
    let text = at.checked_sub(1).map_or("", |before| tokens[before].text);
    previous.contains(&text)
}

fn implements_trait(tokens: &[Token<'_>]) -> bool {
    tokens
        .windows(2)
        .take_while(|pair| pair[0].text != "{")
        .any(|pair| pair[0].text == "for" && pair[1].text != "<")
}
