//! Duplicate code between Rust sources.
//!
//! Objective: count the code clones of the measured sources.
//!
//! Approach: the detector of `jscpd` 4.3.0, which set the recorded baseline, over the shared token
//! scanner. The Rust releases of `jscpd` need a newer compiler than this workspace supports. Every
//! window of 50 tokens is looked up among the windows already seen; consecutive hits form one
//! clone.
//!
//! Flow: convert tokens to clone units, number the distinct units, slide the window over each file
//! in path order, keep clones of at least five lines.
//!
//! Criteria: whitespace never counts. A comment, a literal and a one-line attribute are one unit
//! each. Clones may lie inside one file.
//!
//! Inputs/outputs: sources in, clones out.

use crate::lexer::{Kind, Token, tokenize};
use crate::repository::Source;
use std::collections::HashMap;
use std::fmt;

const WINDOW: usize = 50;
const MINIMUM_LINES: usize = 5;
const KEYWORDS: [&str; 51] = [
    "abstract",
    "alignof",
    "as",
    "be",
    "box",
    "break",
    "const",
    "continue",
    "crate",
    "do",
    "else",
    "enum",
    "extern",
    "false",
    "final",
    "fn",
    "for",
    "if",
    "impl",
    "in",
    "let",
    "loop",
    "match",
    "mod",
    "move",
    "mut",
    "offsetof",
    "once",
    "override",
    "priv",
    "pub",
    "pure",
    "ref",
    "return",
    "sizeof",
    "static",
    "self",
    "struct",
    "super",
    "true",
    "trait",
    "type",
    "typeof",
    "unsafe",
    "unsized",
    "use",
    "virtual",
    "where",
    "while",
    "yield",
    "macro_rules",
];

/// A run of lines that repeats earlier code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clone {
    /// File and first line of the repetition.
    pub copy: (String, usize),
    /// File and first line of the earlier code.
    pub original: (String, usize),
    /// Repeated lines.
    pub lines: usize,
}

impl fmt::Display for Clone {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ((copy, line), (original, first)) = (&self.copy, &self.original);
        write!(formatter, "{copy}:{line} ~ {original}:{first}")
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Class {
    Plain,
    Call,
}

struct Unit {
    id: u32,
    line: usize,
    end_line: usize,
}

/// Find the clones of a set of sources.
pub fn clones(sources: &[Source]) -> Vec<Clone> {
    let mut ids = HashMap::new();
    let files: Vec<Vec<Unit>> = sources
        .iter()
        .map(|source| units(&source.text, &mut ids))
        .collect();
    let keys: Vec<Vec<u32>> = files
        .iter()
        .map(|file| file.iter().map(|unit| unit.id).collect())
        .collect();
    let mut seen: HashMap<&[u32], (usize, usize)> = HashMap::new();
    let mut found = Vec::new();
    for (index, file) in files.iter().enumerate().rev() {
        let mut open: Option<Clone> = None;
        for at in 0..file.len().saturating_sub(WINDOW) {
            let window = &keys[index][at..at + WINDOW];
            let Some(&(other, line)) = seen.get(window) else {
                seen.insert(window, (index, file[at].line));
                found.extend(open.take());
                continue;
            };
            let clone = open.get_or_insert_with(|| Clone {
                copy: (sources[index].path.clone(), file[at].line),
                original: (sources[other].path.clone(), line),
                lines: 0,
            });
            clone.lines = file[at + WINDOW].end_line - clone.copy.1;
        }
        found.extend(open);
    }
    found.retain(|clone| clone.lines >= MINIMUM_LINES);
    found
}

fn units<'a>(source: &'a str, ids: &mut HashMap<(Class, &'a str), u32>) -> Vec<Unit> {
    let tokens = tokenize(source);
    let mut units = Vec::with_capacity(tokens.len());
    let mut at = 0;
    while at < tokens.len() {
        let (length, class) = match attribute(&tokens[at..]) {
            Some(length) => (length, Class::Plain),
            None => group(&tokens[at..]),
        };
        let (first, last) = (tokens[at], tokens[at + length - 1]);
        let next = ids.len() as u32;
        units.push(Unit {
            id: *ids
                .entry((class, &source[first.start..last.end()]))
                .or_insert(next),
            line: first.line,
            end_line: last.end_line,
        });
        at += length;
    }
    units
}

fn group(tokens: &[Token<'_>]) -> (usize, Class) {
    let text = |at: usize| tokens.get(at).map_or("", |token| token.text);
    let name = tokens[0].kind == Kind::Word && !KEYWORDS.contains(&text(0));
    if !name {
        return (1, Class::Plain);
    }
    let touches = tokens.len() > 1 && tokens[0].end() == tokens[1].start;
    match (text(1), touches) {
        ("(", _) => (1, Class::Call),
        ("!", true) => (2, Class::Call),
        ("?", true) => (2, Class::Plain),
        _ => (1, Class::Plain),
    }
}

fn attribute(tokens: &[Token<'_>]) -> Option<usize> {
    let line = tokens[0].line;
    let marks = ["#", "!", "["];
    let open = tokens.iter().take(3).position(|token| token.text == "[")?;
    if tokens[0].text != "#"
        || !tokens[..open]
            .iter()
            .all(|token| marks.contains(&token.text))
    {
        return None;
    }
    tokens[open..]
        .iter()
        .take_while(|token| token.end_line == line)
        .position(|token| token.text == "]")
        .map(|length| open + length + 1)
}
