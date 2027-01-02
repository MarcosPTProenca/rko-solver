//! Size and complexity of Rust functions.
//!
//! Objective: measure cyclomatic complexity, code lines and parameters of every function body.
//!
//! Approach: a single pass over the token stream with one stack of open functions and one stack of
//! open braces. No Rust library measures these three values on stable Rust 1.90, so the counting
//! rules follow `lizard` 1.25.1, which set the recorded baselines.
//!
//! Flow: on `fn name`, skip generics, count parameters and open the function at its body; count
//! every branching token into the innermost open function; close the function at its last brace.
//!
//! Criteria: each `if`, `while`, `for`, `where`, `&&`, `||`, `?`, `let ... else` and each match arm
//! after the first adds one to a complexity that starts at one. A nested function is measured apart
//! from its parent. The braces of a block, macro or const argument inside a condition, scrutinee or
//! signature never count as the body that follows it. Blank and comment lines are not code. A comma inside a parameter type counts as
//! a separator.
//!
//! Inputs/outputs: tokens in, one [`Function`] per body out, in closing order.

use crate::lexer::{Kind, Token};

const BRANCHES: [&str; 6] = ["if", "for", "while", "where", "&&", "?"];
const CLOSURE_OPENERS: [&str; 15] = [
    "(", "[", "{", ",", ";", ":", "=", "=>", "->", "&&", "||", "|", "move", "async", "return",
];
const OPERAND_OPENERS: [&str; 12] = [
    "match", "if", "while", "else", "unsafe", "loop", "async", "move", "const", "|", "||", "<",
];

/// Measurements of one function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    /// Bare name.
    pub name: String,
    /// Line of the `fn` keyword.
    pub line: usize,
    /// Line of the closing brace.
    pub end_line: usize,
    /// Cyclomatic complexity.
    pub complexity: u64,
    /// Lines that hold code.
    pub code_lines: u64,
    /// Parameters, receiver included.
    pub parameters: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brace {
    Block,
    IfBody,
    Function,
    MatchArms { seen: bool },
}

#[derive(Clone, Copy)]
struct Pending {
    brace: Brace,
    nesting: usize,
}

struct Scanner<'a> {
    tokens: Vec<Token<'a>>,
    open: Vec<Function>,
    braces: Vec<Brace>,
    pending: Vec<Pending>,
    nesting: usize,
    last_line: usize,
    after_if: bool,
    done: Vec<Function>,
}

/// Measure every function that has a body.
pub fn functions(tokens: &[Token<'_>]) -> Vec<Function> {
    let mut scanner = Scanner {
        tokens: code(tokens),
        open: Vec::new(),
        braces: Vec::new(),
        pending: Vec::new(),
        nesting: 0,
        last_line: 0,
        after_if: false,
        done: Vec::new(),
    };
    let mut at = 0;
    while at < scanner.tokens.len() {
        at = scanner.step(at);
    }
    scanner.done
}

fn code<'a>(tokens: &[Token<'a>]) -> Vec<Token<'a>> {
    let mut kept = Vec::with_capacity(tokens.len());
    kept.extend(tokens.iter().filter(|token| token.kind != Kind::Comment));
    kept
}

impl Scanner<'_> {
    fn step(&mut self, at: usize) -> usize {
        let token = self.tokens[at];
        let after_if = std::mem::take(&mut self.after_if);
        self.count_lines(&token);
        match token.text {
            "fn" => self.declare(at),
            "{" => self.open_brace(at),
            "}" => self.close_brace(token.line),
            "=>" => self.arm(),
            "else" if !after_if => self.branch(),
            _ => {
                self.condition(at);
                self.track(token.text);
            }
        }
        at + 1
    }

    fn count_lines(&mut self, token: &Token<'_>) {
        let first = usize::from(token.line > self.last_line);
        self.last_line = token.end_line;
        if let Some(function) = self.open.last_mut() {
            function.code_lines += (first + token.end_line - token.line) as u64;
        }
    }

    fn expect(&mut self, brace: Brace) {
        self.pending.push(Pending {
            brace,
            nesting: self.nesting,
        });
    }

    fn branch(&mut self) {
        if let Some(function) = self.open.last_mut() {
            function.complexity += 1;
        }
    }

    fn condition(&mut self, at: usize) {
        let text = self.tokens[at].text;
        if BRANCHES.contains(&text) || (text == "||" && !self.follows_closure_opener(at)) {
            self.branch();
        }
    }

    fn track(&mut self, text: &str) {
        match text {
            "if" => self.expect(Brace::IfBody),
            "match" => self.expect(Brace::MatchArms { seen: false }),
            "(" | "[" => self.nesting += 1,
            ")" | "]" => self.leave(),
            _ => {}
        }
    }

    fn leave(&mut self) {
        self.nesting = self.nesting.saturating_sub(1);
        let nesting = self.nesting;
        self.pending.retain(|pending| pending.nesting <= nesting);
    }

    fn follows_closure_opener(&self, at: usize) -> bool {
        at > 0 && CLOSURE_OPENERS.contains(&self.tokens[at - 1].text)
    }

    fn declare(&mut self, at: usize) {
        let signature = &self.tokens[at + 1..];
        let named = signature
            .first()
            .filter(|token| token.kind == Kind::Word && has_body(signature));
        let Some(name) = named else {
            return;
        };
        self.open.push(Function {
            name: name.text.to_string(),
            line: self.tokens[at].line,
            end_line: self.tokens[at].line,
            complexity: 1,
            code_lines: 1,
            parameters: parameters(&signature[1..]),
        });
        self.expect(Brace::Function);
    }

    fn open_brace(&mut self, at: usize) {
        let operand = opens_operand(&self.tokens, at);
        let brace = self
            .pending
            .pop_if(|pending| !operand && pending.nesting == self.nesting)
            .map_or(Brace::Block, |pending| pending.brace);
        self.braces.push(brace);
        self.nesting += 1;
    }

    fn close_brace(&mut self, line: usize) {
        self.leave();
        match self.braces.pop() {
            Some(Brace::IfBody) => self.after_if = true,
            Some(Brace::Function) => {
                if let Some(mut function) = self.open.pop() {
                    function.end_line = line;
                    self.done.push(function);
                }
            }
            _ => {}
        }
    }

    fn arm(&mut self) {
        let nesting = self.nesting;
        self.pending
            .pop_if(|guard| guard.brace == Brace::IfBody && guard.nesting == nesting);
        if let Some(Brace::MatchArms { seen }) = self.braces.last_mut()
            && std::mem::replace(seen, true)
        {
            self.branch();
        }
    }
}

fn opens_operand(tokens: &[Token<'_>], at: usize) -> bool {
    match &tokens[..at] {
        [.., name, mark] if mark.text == "!" => name.kind == Kind::Word,
        [.., previous] => OPERAND_OPENERS.contains(&previous.text),
        [] => false,
    }
}

fn has_body(signature: &[Token<'_>]) -> bool {
    let mut nesting = 0_usize;
    for (at, token) in signature.iter().enumerate() {
        let body = token.text == "{" && !opens_operand(signature, at);
        if nesting == 0 && (body || token.text == ";") {
            return body;
        }
        nesting += usize::from(matches!(token.text, "(" | "[" | "{"));
        nesting = nesting.saturating_sub(usize::from(matches!(token.text, ")" | "]" | "}")));
    }
    false
}

fn parameters(after_name: &[Token<'_>]) -> u64 {
    let list = skip_generics(after_name);
    let mut nesting = 0_usize;
    let end = list.iter().position(|token| {
        nesting += usize::from(token.text == "(");
        nesting -= usize::from(token.text == ")" && nesting > 0);
        nesting == 0
    });
    list[..end.unwrap_or(0)]
        .split(|token| token.text == ",")
        .filter(|parameter| names_parameter(parameter))
        .count() as u64
}

fn skip_generics<'a, 'b>(tokens: &'b [Token<'a>]) -> &'b [Token<'a>] {
    let mut depth = 0_usize;
    let end = tokens.iter().position(|token| {
        match token.text {
            "<" => depth += 1,
            "<<" => depth += 2,
            ">" => depth = depth.saturating_sub(1),
            ">>" => depth = depth.saturating_sub(2),
            _ => {}
        }
        depth == 0 && token.text == "("
    });
    &tokens[end.unwrap_or(tokens.len())..]
}

fn names_parameter(parameter: &[Token<'_>]) -> bool {
    let is_name = |token: &Token<'_>| matches!(token.kind, Kind::Word | Kind::Number);
    let typed = parameter
        .windows(2)
        .any(|pair| is_name(&pair[0]) && pair[1].text == ":");
    let last = parameter
        .iter()
        .rev()
        .find(|token| !matches!(token.text, "(" | ")"));
    typed || last.is_some_and(is_name)
}
