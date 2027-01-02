//! Lexical scanner for Rust sources.
//!
//! Objective: give every source metric one token stream, so that comments, strings and lifetimes
//! are classified once.
//!
//! Approach: walk the source by byte offset and take the longest token at each position. The
//! scanner never fails: an unterminated literal extends to the end of the file and an unknown
//! character becomes punctuation.
//!
//! Flow: skip whitespace, classify the next token, record its text and line range, repeat.
//!
//! Criteria: raw strings, nested block comments, character literals and lifetimes follow the Rust
//! reference. A path separator is two `:` tokens, as in `jscpd`. Generic closers such as `>>` stay
//! one token, because no metric parses types.
//!
//! Inputs/outputs: source text in, tokens in source order out.

/// Lexical class of a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Identifier or keyword, with its `r#` prefix when raw.
    Word,
    /// Lifetime or loop label.
    Lifetime,
    /// Integer or float literal, with its suffix.
    Number,
    /// String, byte string, raw string, character or byte literal.
    Literal,
    /// Line or block comment, documentation included.
    Comment,
    /// Operator or delimiter.
    Punctuation,
}

/// One token with its one-based line range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token<'a> {
    /// Lexical class.
    pub kind: Kind,
    /// Exact source text.
    pub text: &'a str,
    /// Byte offset of the first character.
    pub start: usize,
    /// Line of the first character.
    pub line: usize,
    /// Line of the last character.
    pub end_line: usize,
}

impl Token<'_> {
    /// Tell whether the token is a `///` or `//!` line.
    pub fn is_doc_comment(&self) -> bool {
        self.text.starts_with("///") || self.text.starts_with("//!")
    }

    /// Byte offset after the last character.
    pub fn end(&self) -> usize {
        self.start + self.text.len()
    }
}

const OPERATORS: [&str; 20] = [
    "<<=", ">>=", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=",
    "^=", "&=", "|=", "<<", ">>",
];

/// Split a Rust source into tokens, dropping whitespace.
pub fn tokenize(source: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let (mut start, mut line) = (0, 1);
    while let Some(first) = source[start..].chars().next() {
        if first.is_whitespace() {
            line += usize::from(first == '\n');
            start += first.len_utf8();
            continue;
        }
        let (kind, length) = scan(&source[start..], first);
        let text = &source[start..start + length];
        let end_line = line + text.matches('\n').count();
        tokens.push(Token {
            kind,
            text,
            start,
            line,
            end_line,
        });
        (start, line) = (start + length, end_line);
    }
    tokens
}

fn scan(rest: &str, first: char) -> (Kind, usize) {
    if let Some(length) = comment(rest) {
        return (Kind::Comment, length);
    }
    if let Some(length) = literal(rest) {
        return (Kind::Literal, length);
    }
    if first == '\'' {
        return (Kind::Lifetime, 1 + word(&rest[1..]));
    }
    if first.is_ascii_digit() {
        return (Kind::Number, number(rest));
    }
    let raw = if rest.starts_with("r#") { 2 } else { 0 };
    let length = word(&rest[raw..]);
    if length > 0 {
        return (Kind::Word, raw + length);
    }
    (Kind::Punctuation, punctuation(rest, first))
}

fn word(rest: &str) -> usize {
    rest.find(|c: char| !(c.is_alphanumeric() || c == '_'))
        .unwrap_or(rest.len())
}

fn comment(rest: &str) -> Option<usize> {
    if rest.starts_with("//") {
        return Some(rest.find('\n').unwrap_or(rest.len()));
    }
    rest.starts_with("/*").then(|| block_comment(rest))
}

fn block_comment(rest: &str) -> usize {
    let (mut depth, mut at) = (0_usize, 0);
    while at < rest.len() {
        let tail = &rest.as_bytes()[at..];
        if tail.starts_with(b"/*") {
            depth += 1;
            at += 2;
        } else if tail.starts_with(b"*/") {
            depth -= 1;
            at += 2;
            if depth == 0 {
                return at;
            }
        } else {
            at += 1;
        }
    }
    rest.len()
}

fn literal(rest: &str) -> Option<usize> {
    let prefix = ["br", "cr", "b", "c", "r"].into_iter().find(|prefix| {
        let tail = rest.strip_prefix(prefix);
        tail.is_some_and(|tail| tail.starts_with(['"', '\'', '#']))
    });
    let prefix = prefix.unwrap_or("");
    let body = &rest[prefix.len()..];
    let length = if prefix.ends_with('r') {
        raw_string(body)?
    } else if body.starts_with('"') {
        quoted(body, '"')
    } else {
        character(body)?
    };
    Some(prefix.len() + length)
}

fn raw_string(body: &str) -> Option<usize> {
    let hashes = body.find(|c| c != '#')?;
    if !body[hashes..].starts_with('"') {
        return None;
    }
    let close = format!("\"{}", &body[..hashes]);
    let open = hashes + 1;
    Some(
        body[open..]
            .find(&close)
            .map_or(body.len(), |at| open + at + close.len()),
    )
}

fn quoted(body: &str, quote: char) -> usize {
    let mut escaped = false;
    for (at, c) in body.char_indices().skip(1) {
        if !escaped && c == quote {
            return at + 1;
        }
        escaped = !escaped && c == '\\';
    }
    body.len()
}

fn character(body: &str) -> Option<usize> {
    let mut chars = body.chars();
    if chars.next() != Some('\'') {
        return None;
    }
    let content = chars.next()?;
    let simple = chars.next() == Some('\'');
    (content == '\\' || simple).then(|| quoted(body, '\''))
}

fn number(rest: &str) -> usize {
    let whole = digits(rest);
    let fraction = rest[whole..]
        .strip_prefix('.')
        .filter(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
        .map_or(0, |tail| 1 + digits(tail));
    whole + fraction
}

fn digits(rest: &str) -> usize {
    let length = word(rest);
    let exponent = !rest.starts_with("0x") && rest[..length].ends_with(['e', 'E']);
    match rest[length..].strip_prefix(['+', '-']) {
        Some(tail) if exponent && tail.starts_with(|c: char| c.is_ascii_digit()) => {
            length + 1 + word(tail)
        }
        _ => length,
    }
}

fn punctuation(rest: &str, first: char) -> usize {
    if first == '.' {
        return rest.find(|c| c != '.').unwrap_or(rest.len());
    }
    OPERATORS
        .into_iter()
        .find(|operator| rest.starts_with(operator))
        .map_or(first.len_utf8(), str::len)
}
