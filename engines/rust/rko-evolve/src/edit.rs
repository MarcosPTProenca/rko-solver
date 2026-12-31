//! Random decoder edits, the control arm of the sealed confirmation study.
//!
//! Objective:
//! - Change one decoder the way an uninformed proposer would, under the same campaign rules,
//!   budget and review as a proposal of a coding harness.
//!
//! Technical approach:
//! - `proc-macro2` tokens with their byte ranges locate the sites of the four registered
//!   operators; the edit replaces only those bytes of the parent source.
//! - `Literal` doubles or halves one decimal numeric literal other than zero.
//! - `Comparison` reverses one spaced `<`, `<=`, `>` or `>=`, or one `cmp`, `total_cmp` or
//!   `partial_cmp` call.
//! - `SortKey` swaps two terms of a `then` or `then_with` chain, or of the tuple that a
//!   `*_by_key` closure returns.
//! - `Pass` deletes one loop or local function call among the top-level statements of
//!   `decode`, except the first one, which builds the solution.
//!
//! Flow (pseudocode):
//! 1. Collect the sites of every operator in the parent.
//! 2. Draw an operator uniformly among those with a site, then one of its sites.
//! 3. Apply the replacements and submit the result to the open request of the campaign.
//!
//! Important criteria:
//! - The draw depends only on the seed, the attempt number and the parent.
//! - An edit that does not compile, or that repeats a source, consumes its attempt.
//! - The edit is submitted, never run: the owner approves its hash like any proposal.
//!
//! Inputs/Outputs:
//! - Input: a parent source and a seed, or a `Campaign`.
//! - Output: an edited source and its description, or the document of the submission.

use crate::campaign::Campaign;
use crate::journal::Phase;
use crate::journal::Provenance;
use crate::stream::Stream;
use proc_macro2::Delimiter;
use proc_macro2::Group;
use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use serde_json::Value;
use std::collections::HashSet;
use std::ops::Range;

/// Harness name that marks a proposal of this control.
pub const HARNESS: &str = "random-edit";

/// Numeric type suffixes of literals.
const SUFFIXES: [&str; 14] = [
    "usize", "isize", "u128", "i128", "u16", "u32", "u64", "i16", "i32", "i64", "f32", "f64", "u8",
    "i8",
];

/// Registered edit operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operator {
    /// Double or halve one numeric literal.
    Literal,
    /// Reverse one comparison.
    Comparison,
    /// Swap two sort-key terms.
    SortKey,
    /// Delete one optional improvement pass.
    Pass,
}

impl Operator {
    /// Every operator, in drawing order.
    pub const ALL: [Self; 4] = [Self::Literal, Self::Comparison, Self::SortKey, Self::Pass];
}

/// Replacement of one byte range.
type Patch = (Range<usize>, String);

/// Place where one operator applies; `Literal` offers its alternatives as separate sites.
type Site = Vec<Vec<Patch>>;

/// One drawn edit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edit {
    /// Operator that was drawn.
    pub operator: Operator,
    /// Edited source.
    pub source: String,
}

/// Sites of every operator, in drawing order.
struct Sites<'a> {
    /// Parent source.
    text: &'a str,
    /// Names of the functions that the source defines.
    functions: HashSet<String>,
    /// Sites by operator.
    found: [Vec<Site>; 4],
}

/// Byte range of a token tree.
fn range(tree: &TokenTree) -> Range<usize> {
    tree.span().byte_range()
}

/// Whether a tree is the given punctuation character.
fn is_punct(tree: Option<&TokenTree>, expected: char) -> bool {
    matches!(tree, Some(TokenTree::Punct(punct)) if punct.as_char() == expected)
}

/// Name of an identifier tree.
fn ident(tree: Option<&TokenTree>) -> Option<String> {
    match tree {
        Some(TokenTree::Ident(ident)) => Some(ident.to_string()),
        _ => None,
    }
}

/// Group of a tree with the given delimiter.
fn group(tree: Option<&TokenTree>, delimiter: Delimiter) -> Option<&Group> {
    match tree {
        Some(TokenTree::Group(group)) if group.delimiter() == delimiter => Some(group),
        _ => None,
    }
}

/// Splits a numeric literal into its digits and its type suffix.
fn split_suffix(literal: &str) -> (&str, &str) {
    let suffix = SUFFIXES.iter().find(|suffix| literal.ends_with(*suffix));
    literal.split_at(literal.len() - suffix.map_or(0, |suffix| suffix.len()))
}

/// Double and half of a decimal literal, leaving out a result equal to the literal.
fn scaled(literal: &str) -> Vec<String> {
    let decimal = literal.starts_with(|first: char| first.is_ascii_digit())
        && !["0x", "0o", "0b"]
            .iter()
            .any(|radix| literal.starts_with(radix));
    if !decimal {
        return Vec::new();
    }
    let (digits, suffix) = split_suffix(literal);
    let digits = digits.replace('_', "");
    let float = digits.contains(['.', 'e', 'E']) || suffix.starts_with('f');
    let values: Vec<String> = if float {
        let value: f64 = digits.parse().unwrap_or_default();
        let scaled = [value * 2.0, value / 2.0];
        let usable = scaled.into_iter().filter(|other| {
            other.is_finite() && other.to_bits() != value.to_bits() && value != 0.0
        });
        usable.map(|other| format!("{other:?}")).collect()
    } else {
        let value: u128 = digits.parse().unwrap_or_default();
        let scaled = [value.checked_mul(2), Some(value / 2)];
        let usable = scaled.into_iter().flatten().filter(|other| *other != value);
        usable.map(|other| other.to_string()).collect()
    };
    values
        .into_iter()
        .map(|value| format!("{value}{suffix}"))
        .collect()
}

/// Index of the first tree of the expression that ends before `end`.
fn expression_start(trees: &[TokenTree], end: usize) -> usize {
    let boundary = |tree: &TokenTree| {
        ['|', ';', '=', ',']
            .iter()
            .any(|c| is_punct(Some(tree), *c))
            || ident(Some(tree)).is_some_and(|name| name == "return")
    };
    trees[..end].iter().rposition(boundary).map_or(0, |i| i + 1)
}

/// Tokens before the term in the call at `index`: the `||` of a `then_with` closure.
fn closure_tokens(trees: &[TokenTree], index: usize) -> Option<usize> {
    let name = ident(trees.get(index + 1)).filter(|_| is_punct(trees.get(index), '.'))?;
    match name.as_str() {
        "then" => Some(0),
        "then_with" => Some(2),
        _ => None,
    }
}

/// Term of a `then` or `then_with` call that starts at the dot at `index`.
fn chained_term(trees: &[TokenTree], index: usize) -> Option<Range<usize>> {
    let skipped = closure_tokens(trees, index)?;
    let call = group(trees.get(index + 2), Delimiter::Parenthesis)?;
    let inner: Vec<TokenTree> = call.stream().into_iter().collect();
    let first = inner.get(skipped)?;
    let last = inner.iter().rev().find(|tree| !is_punct(Some(tree), ','))?;
    Some(range(first).start..range(last).end)
}

/// Terms of the chain whose first call starts at `index`, the receiver included.
fn chain(trees: &[TokenTree], index: usize) -> Vec<Range<usize>> {
    let start = expression_start(trees, index);
    let continued = index >= 3 && chained_term(trees, index - 3).is_some();
    if continued || start >= index || chained_term(trees, index).is_none() {
        return Vec::new();
    }
    let receiver = range(&trees[start]).start..range(&trees[index - 1]).end;
    let calls = (index..trees.len()).step_by(3);
    std::iter::once(receiver)
        .chain(calls.map_while(|at| chained_term(trees, at)))
        .collect()
}

/// Terms of the tuple that the closure of a `*_by_key` call returns.
fn key_tuple(trees: &[TokenTree], index: usize) -> Vec<Range<usize>> {
    let Some(call) = ident(trees.get(index))
        .filter(|name| name.ends_with("by_key") || name.ends_with("by_cached_key"))
        .and_then(|_| group(trees.get(index + 1), Delimiter::Parenthesis))
    else {
        return Vec::new();
    };
    let closure: Vec<TokenTree> = call.stream().into_iter().collect();
    let Some(tuple) = group(closure.last(), Delimiter::Parenthesis) else {
        return Vec::new();
    };
    let inner: Vec<TokenTree> = tuple.stream().into_iter().collect();
    inner
        .split(|tree| is_punct(Some(tree), ','))
        .filter_map(|term| Some(range(term.first()?).start..range(term.last()?).end))
        .collect()
}

impl Sites<'_> {
    /// Records one site of an operator.
    fn add(&mut self, operator: Operator, site: Site) {
        if !site.is_empty() {
            self.found[operator as usize].push(site);
        }
    }

    /// Records the alternatives of a numeric literal that is not a tuple field.
    fn literal(&mut self, trees: &[TokenTree], index: usize) {
        let field = index >= 1
            && is_punct(trees.get(index - 1), '.')
            && !(index >= 2 && is_punct(trees.get(index - 2), '.'));
        let TokenTree::Literal(literal) = &trees[index] else {
            return;
        };
        if field {
            return;
        }
        let at = range(&trees[index]);
        let site = scaled(&literal.to_string())
            .into_iter()
            .map(|value| vec![(at.clone(), value)])
            .collect();
        self.add(Operator::Literal, site);
    }

    /// Records a spaced ordering operator.
    fn relation(&mut self, tree: &TokenTree) {
        let at = range(tree);
        let bytes = self.text.as_bytes();
        let spaced = |index: usize| bytes.get(index).is_none_or(u8::is_ascii_whitespace);
        let inclusive = bytes.get(at.end) == Some(&b'=');
        let end = at.end + usize::from(inclusive);
        if at.start == 0 || !spaced(at.start - 1) || !spaced(end) {
            return;
        }
        let reversed = if is_punct(Some(tree), '<') { ">" } else { "<" };
        self.add(Operator::Comparison, vec![vec![(at, reversed.to_owned())]]);
    }

    /// Records a comparing method call, reversed by an adapter after it.
    fn comparison_call(&mut self, trees: &[TokenTree], index: usize) {
        let adapter = match ident(trees.get(index + 1)).as_deref() {
            Some("cmp" | "total_cmp") => ".reverse()",
            Some("partial_cmp") => ".map(std::cmp::Ordering::reverse)",
            _ => return,
        };
        if let Some(call) = group(trees.get(index + 2), Delimiter::Parenthesis) {
            let end = call.span().byte_range().end;
            self.add(
                Operator::Comparison,
                vec![vec![(end..end, adapter.to_owned())]],
            );
        }
    }

    /// Records every pair of terms as one swap.
    fn swaps(&mut self, terms: &[Range<usize>]) {
        for (first, left) in terms.iter().enumerate() {
            for right in &terms[first + 1..] {
                let swap = vec![
                    (left.clone(), self.text[right.clone()].to_owned()),
                    (right.clone(), self.text[left.clone()].to_owned()),
                ];
                self.add(Operator::SortKey, vec![swap]);
            }
        }
    }

    /// Whether the statement that starts at `index` is a loop or a local function call.
    fn pass_end(&self, body: &[TokenTree], index: usize) -> Option<usize> {
        let name = ident(body.get(index))?;
        let block = |tree: &TokenTree| group(Some(tree), Delimiter::Brace).is_some();
        if ["for", "while", "loop"].contains(&name.as_str()) {
            return body[index..].iter().position(block).map(|at| index + at);
        }
        let call = self.functions.contains(&name)
            && group(body.get(index + 1), Delimiter::Parenthesis).is_some()
            && is_punct(body.get(index + 2), ';');
        call.then_some(index + 2)
    }

    /// Records every top-level pass of a `decode` body after the first one.
    fn passes(&mut self, body: &Group) {
        let trees: Vec<TokenTree> = body.stream().into_iter().collect();
        let starts = |index: usize| {
            index == 0
                || is_punct(trees.get(index - 1), ';')
                || group(trees.get(index - 1), Delimiter::Brace).is_some()
        };
        let passes: Vec<Range<usize>> = (0..trees.len())
            .filter(|&index| starts(index))
            .filter_map(|index| {
                let end = self.pass_end(&trees, index)?;
                Some(range(&trees[index]).start..range(&trees[end]).end)
            })
            .collect();
        for pass in passes.into_iter().skip(1) {
            self.add(Operator::Pass, vec![vec![(pass, String::new())]]);
        }
    }

    /// Records the sites that start at one tree.
    fn tree(&mut self, trees: &[TokenTree], index: usize) {
        match &trees[index] {
            TokenTree::Literal(_) => self.literal(trees, index),
            TokenTree::Punct(punct) if matches!(punct.as_char(), '<' | '>') => {
                self.relation(&trees[index]);
            }
            TokenTree::Punct(punct) if punct.as_char() == '.' => {
                self.comparison_call(trees, index);
                let terms = chain(trees, index);
                self.swaps(&terms);
            }
            TokenTree::Ident(_) => {
                let terms = key_tuple(trees, index);
                self.swaps(&terms);
            }
            TokenTree::Punct(_) | TokenTree::Group(_) => {}
        }
    }

    /// Visits every level of the source.
    fn walk(&mut self, tokens: TokenStream) {
        let mut streams = vec![tokens];
        while let Some(stream) = streams.pop() {
            let trees: Vec<TokenTree> = stream.into_iter().collect();
            for (index, tree) in trees.iter().enumerate() {
                self.tree(&trees, index);
                if let TokenTree::Group(group) = tree {
                    streams.push(group.stream());
                }
            }
        }
    }
}

/// Top-level function names and the body of `decode`.
fn functions(tokens: TokenStream) -> (HashSet<String>, Option<Group>) {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    let mut names = HashSet::new();
    let mut decode = None;
    for index in 0..trees.len() {
        let Some(name) = ident(trees.get(index + 1))
            .filter(|_| ident(trees.get(index)).as_deref() == Some("fn"))
        else {
            continue;
        };
        if name == "decode" {
            decode = trees[index..]
                .iter()
                .find_map(|tree| group(Some(tree), Delimiter::Brace).cloned());
        }
        names.insert(name);
    }
    (names, decode)
}

/// Sites of every operator in `text`.
fn sites(text: &str) -> Result<[Vec<Site>; 4], String> {
    let parse = || {
        text.parse::<TokenStream>()
            .map_err(|_| "source is not a sequence of Rust tokens".to_owned())
    };
    let (names, decode) = functions(parse()?);
    let mut sites = Sites {
        text,
        functions: names,
        found: Default::default(),
    };
    if let Some(body) = &decode {
        sites.passes(body);
    }
    sites.walk(parse()?);
    Ok(sites.found)
}

/// Replaces the patched ranges, which do not overlap.
fn apply(text: &str, mut patches: Vec<Patch>) -> String {
    patches.sort_by_key(|(range, _)| std::cmp::Reverse(range.start));
    let mut edited = text.to_owned();
    for (range, replacement) in patches {
        edited.replace_range(range, &replacement);
    }
    edited
}

/// Draws one edit of `source`, or `None` when no operator has a site.
///
/// The operator is uniform among those that apply to the source.
///
/// # Errors
///
/// Returns a message when the source is not a sequence of Rust tokens.
pub fn random_edit(source: &str, stream: &mut Stream) -> Result<Option<Edit>, String> {
    let mut found = sites(source)?;
    let applicable: Vec<Operator> = Operator::ALL
        .into_iter()
        .filter(|operator| !found[*operator as usize].is_empty())
        .collect();
    if applicable.is_empty() {
        return Ok(None);
    }
    let operator = applicable[stream.index(applicable.len())];
    let candidates = &mut found[operator as usize];
    let mut site = candidates.swap_remove(stream.index(candidates.len()));
    let patches = site.swap_remove(stream.index(site.len()));
    Ok(Some(Edit {
        operator,
        source: apply(source, patches),
    }))
}

/// Hash of the open request, reserving one when none is open.
fn open_request(campaign: &mut Campaign) -> Result<String, String> {
    if let Phase::Requested(sha256) = &campaign.state().phase {
        return Ok(sha256.clone());
    }
    let document = campaign.request()?;
    document["request_sha256"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| "the request has no hash".to_owned())
}

/// Submits one random edit of the incumbent to the campaign, which then waits for review.
///
/// # Errors
///
/// Returns a message when no attempt may start or the campaign cannot be written.
pub fn submit_random_edit(campaign: &mut Campaign, seed: u64) -> Result<Value, String> {
    let request = open_request(campaign)?;
    let parent = campaign.source(&campaign.state().incumbent()?.sha256)?;
    let attempt = u64::from(campaign.state().attempts);
    let mut stream = Stream::new("rko-random-edit-v1", &[seed, attempt]);
    let edit = random_edit(parent.text(), &mut stream)?;
    let (source, hypothesis) = match edit {
        Some(edit) => (edit.source, format!("random edit: {:?}", edit.operator)),
        None => (parent.text().to_owned(), "no operator applies".to_owned()),
    };
    let provenance = Provenance {
        hypothesis,
        provider: "none".to_owned(),
        harness: HARNESS.to_owned(),
        model: "none".to_owned(),
        temperature: "none".to_owned(),
        usage: format!("edit seed {seed}; no tokens"),
    };
    campaign.submit(&request, source.as_bytes(), provenance)
}
