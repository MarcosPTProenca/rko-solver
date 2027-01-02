//! Contract of the gates that read a change: comments, documents and the scientific claim.

use crate::common::Scratch;
use std::collections::BTreeSet;
use xtask::comments::{added_lines, python_comments, rust_comments};
use xtask::document_noise::unapproved;
use xtask::scientific_claim::{parse, violations};

const YES: &str = "Scientific claim: yes\n\
                   Protocol: docs/protocol.md\n\
                   Experiment: benchmarks/run.py\n\
                   Table: benchmarks/table.csv\n\
                   Plot: benchmarks/plot.svg\n\
                   Report: benchmarks/report.tex\n";

fn artifacts() -> Scratch {
    Scratch::new(&[
        ("docs/protocol.md", "protocol"),
        ("benchmarks/run.py", "print()"),
        ("benchmarks/table.csv", "a,b"),
        ("benchmarks/plot.svg", "<svg/>"),
        ("benchmarks/report.tex", "report"),
    ])
}

fn rust(line: &str) -> Vec<(usize, String)> {
    rust_comments(line, &BTreeSet::from([1]))
}

fn python(source: &str, lines: &[usize]) -> Vec<(usize, String)> {
    python_comments(source, &lines.iter().copied().collect())
}

#[test]
fn hunks_map_to_new_line_numbers() {
    let diff = "--- a/src/a.py\n+++ b/src/a.py\n@@ -3,1 +3,2 @@\n-old\n+first\n+++ b/fake\n\
                --- a/src/b.rs\n+++ b/src/b.rs\n@@ -10,0 +11 @@ fn x()\n+let x = 1;\n\
                --- a/gone.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n";
    let found = added_lines(diff);
    assert_eq!(found.len(), 2);
    assert_eq!(found["src/a.py"], BTreeSet::from([3, 4]));
    assert_eq!(found["src/b.rs"], BTreeSet::from([11]));
}

#[test]
fn rust_comments_are_reported_unless_they_document() {
    for line in [
        "let x = 1; // why",
        "// standalone",
        "/* block */ let y = 2;",
        "let c = '\"'; // c",
    ] {
        assert_eq!(rust(line).len(), 1, "{line}");
    }
    for line in [
        "/// Item.",
        "//! Module.",
        "let url = \"https://example.com/a//b\";",
    ] {
        assert!(rust(line).is_empty(), "{line}");
    }
    let block = "/* one\n   two */\n";
    assert_eq!(
        rust_comments(block, &BTreeSet::from([2])),
        [(1, "/* one".to_string())]
    );
}

#[test]
fn python_comments_on_added_lines_are_reported() {
    let found = python("x = 1\n# restates\n", &[2]);
    assert_eq!(found, [(2, "# restates".to_string())]);
    assert!(python("x = 1\n# old\n", &[1]).is_empty());
    assert!(python("#!/usr/bin/env python3\nx = 1\n", &[1]).is_empty());
    assert!(
        python(
            "def f():\n    \"\"\"Not # one.\"\"\"\n    x = '#'\n",
            &[1, 2, 3]
        )
        .is_empty()
    );
    assert_eq!(python("x = 'a\\'#'  # b\n", &[1]).len(), 1);
    for pragma in [
        "noqa: E501",
        "type: ignore[x]",
        "pragma: no cover",
        "nosec B101",
    ] {
        assert!(
            python(&format!("x = 1  # {pragma}\n"), &[1]).is_empty(),
            "{pragma}"
        );
    }
}

#[test]
fn comment_command_compares_with_the_base() {
    let scratch = Scratch::new(&[("a.rs", "// old\nfn a() {}\n")]);
    let base = scratch.commit();
    scratch.append("a.rs", "// new\n");
    scratch.commit();
    assert_eq!(scratch.xtask(&["comments"]).0, 0);
    assert_eq!(scratch.xtask(&["comments", "--require-base"]).0, 1);
    let check = |base| xtask::comments::check(&scratch.repository, Some(base), true);
    let report = check(&base).unwrap();
    assert!(!report.passed);
    assert!(report.text.ends_with("- a.rs:3: // new"), "{}", report.text);
    assert!(check("HEAD").unwrap().passed);
    assert!(check("missing-revision").is_err());
}

#[test]
fn maintained_documents_are_approved_and_lookalikes_are_not() {
    for (listing, expected) in [
        (
            ".github/pull_request_template.md\nSECURITY.md\nVISION.md\ndocs/VISION.md\n\
             docs/local-search-budgets.md\ndocs/scratch-notes.md",
            &["docs/VISION.md", "docs/scratch-notes.md"][..],
        ),
        (
            "docs/references.md\ndocs/references-notes.md",
            &["docs/references-notes.md"],
        ),
        (
            "skills/rko-problem/SKILL.md\nskills/rko-evolve/SKILL.md\nskills/other/SKILL.md",
            &["skills/other/SKILL.md"],
        ),
        (
            "CODE_OF_CONDUCT.md\nCODE_OF_CONDUCT-notes.md",
            &["CODE_OF_CONDUCT-notes.md"],
        ),
        ("temp_docs/a.md\nsrc/a.rs\nexamples/x/README.md", &[]),
    ] {
        assert_eq!(unapproved(listing), expected, "{listing}");
    }
}

#[test]
fn document_command_checks_staged_and_committed_additions() {
    let scratch = Scratch::new(&[("old.md", "kept")]);
    let base = scratch.commit();
    assert_eq!(scratch.xtask(&["document-noise", "--staged"]).0, 0);
    scratch.write("notes.md", "notes");
    scratch.write("docs/anotações.md", "notes");
    scratch.git(&["add", "--all"]);
    let (status, output) = scratch.xtask(&["document-noise", "--staged"]);
    assert_eq!(status, 1);
    assert!(
        output.contains("- docs/anotações.md\n- notes.md"),
        "{output}"
    );
    scratch.commit();
    let since = xtask::document_noise::Change::Since(&base);
    let report = xtask::document_noise::check(&scratch.repository, &since).unwrap();
    assert!(!report.passed && report.text.contains("- notes.md"));
    assert_eq!(scratch.xtask(&["document-noise", "--require-base"]).0, 1);
    assert_eq!(scratch.xtask(&["document-noise"]).0, 0);
    scratch.write("temp_docs/session.md", "scratch");
    scratch.git(&["add", "--force", "temp_docs/session.md"]);
    assert!(
        scratch
            .xtask(&["document-noise"])
            .1
            .contains("temp_docs/session.md")
    );
}

#[test]
fn a_description_declares_its_claim_exactly_once() {
    for (body, problem) in [
        ("Only a summary.", "missing"),
        ("Scientific claim: <none | yes>", "missing"),
        (
            "Scientific claim: none\nScientific claim: yes",
            "more than once",
        ),
        ("Scientific claim: yes\nTable: a.csv", "requires artifacts"),
        ("Scientific claim: yes\nTable: <a table, .csv>", "malformed"),
        (
            "Scientific claim: yes\nTable: a.csv\nTable: b.csv",
            "repeated",
        ),
    ] {
        assert!(parse(body).unwrap_err().contains(problem), "{body}");
    }
    for body in [
        "Fixes a typo.\n\nScientific claim: none",
        "```text\nScientific claim: yes\n```\n\nScientific claim: none",
        "Scientific claim: none\nReport: see the CI logs for details.",
        "Scientific claim: none\nTable: benchmarks/table.csv",
    ] {
        assert!(parse(body).unwrap().is_empty(), "{body}");
    }
}

#[test]
fn claimed_artifacts_are_repository_files_of_the_expected_type() {
    let scratch = artifacts();
    let found = |body: &str| violations(scratch.root(), &parse(body).unwrap()).unwrap();
    assert!(found(YES).is_empty());
    for (from, to, problem) in [
        (
            "benchmarks/table.csv",
            "benchmarks/none.csv",
            "Table: file does not exist",
        ),
        (
            "benchmarks/table.csv",
            "benchmarks",
            "Table: file does not exist",
        ),
        (
            "benchmarks/table.csv",
            "/etc/passwd",
            "Table: path must be relative",
        ),
        (
            "benchmarks/table.csv",
            "../outside.csv",
            "Table: path must be relative",
        ),
        (
            "benchmarks/table.csv",
            "benchmarks\\table.csv",
            "Table: path must be relative",
        ),
        (
            "benchmarks/plot.svg",
            "benchmarks/run.py",
            "Plot: expected one of .png, .svg, .pdf",
        ),
    ] {
        let violations = found(&YES.replace(from, to));
        assert_eq!(violations.len(), 1, "{to}");
        assert!(violations[0].starts_with(problem), "{violations:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_link_cannot_leave_the_repository() {
    let scratch = artifacts();
    std::fs::remove_file(scratch.root().join("docs/protocol.md")).unwrap();
    let outside = crate::common::project().join("README.md");
    std::os::unix::fs::symlink(outside, scratch.root().join("docs/protocol.md")).unwrap();
    let found = violations(scratch.root(), &parse(YES).unwrap()).unwrap();
    assert_eq!(
        found,
        ["Protocol: path escapes the repository: docs/protocol.md"]
    );
}

#[test]
fn claim_command_reads_a_body_file() {
    let scratch = artifacts();
    let body = scratch.root().join("body.md");
    let body = body.to_str().unwrap();
    for (text, expected) in [
        ("No declaration.", 1),
        (YES, 0),
        ("Scientific claim: none", 0),
    ] {
        scratch.write("body.md", text);
        let (status, output) = scratch.xtask(&["scientific-claim", "--body-file", body]);
        assert_eq!(status, expected, "{output}");
    }
    let (status, output) = scratch.xtask(&["scientific-claim"]);
    assert_eq!(status, 1);
    assert!(output.contains("PR_BODY"), "{output}");
}
