//! Command line of the repository tooling.
//!
//! Objective: run one check of [`xtask`] and exit with its verdict.
//!
//! Approach: parse the few options each check has and call its library function.
//!
//! Flow: read the command, resolve the repository, run, print, exit.
//!
//! Criteria: 0 means the check holds, 1 that it failed or could not run, 2 a usage error.
//!
//! Inputs/outputs: process arguments, `BASE_REF` and `PR_BODY` in; a report and an exit status out.

use pico_args::Arguments;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use xtask::document_noise::Change;
use xtask::quality::QualityGate;
use xtask::repository::Repository;
use xtask::{Report, Result};
use xtask::{
    architecture, comments, debt, docs, document_noise, hooks, licenses, mutation, rust_functions,
    scientific_claim,
};

const USAGE: &str = "\
usage: cargo xtask COMMAND [OPTIONS]

  quality [--tighten]                    file, function and comment limits
  rust-functions [--tighten]             Clippy function limits
  debt [--tighten]                       complexity, duplication and dead-code counters
  architecture                           package and module boundaries
  document-noise [--staged] [--require-base]
                                         unapproved Markdown, since BASE_REF or staged
  comments [--require-base]              explanatory comments added since BASE_REF
  scientific-claim [--body-file FILE]    declaration of a pull request, or PR_BODY
  mutation --outcomes FILE [--tighten]   mutation score floors
  licenses [--check]                     third-party notices of the native binaries
  docs [--stage]                         build and check the documentation site
  hook pre-commit|pre-push               run a local hook
  install-hooks                          install both local hooks

Every command accepts --root DIRECTORY. --tighten only lowers recorded debt.";

fn main() -> ExitCode {
    let mut arguments = Arguments::from_env();
    let command = arguments.subcommand().ok().flatten();
    let Some(command) = command.filter(|_| !arguments.contains(["-h", "--help"])) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match dispatch(&command, arguments) {
        Ok(Some(report)) => {
            println!("{}", report.text);
            ExitCode::from(u8::from(!report.passed))
        }
        Ok(None) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Err(error) => {
            eprintln!("{command}: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Options that every command reads from the process.
struct Context {
    repository: Repository,
    options: Arguments,
    base: Option<String>,
}

type Command = fn(&mut Context) -> Result<Report>;

const COMMANDS: [(&str, Command); 12] = [
    ("quality", quality),
    ("rust-functions", |context| {
        let tighten = context.options.contains("--tighten");
        rust_functions::run(&context.repository, tighten)
    }),
    ("debt", |context| {
        let tighten = context.options.contains("--tighten");
        debt::run(&context.repository, tighten)
    }),
    ("architecture", |context| {
        architecture::check(&context.repository)
    }),
    ("document-noise", documents),
    ("comments", |context| {
        let required = context.options.contains("--require-base");
        comments::check(&context.repository, context.base.as_deref(), required)
    }),
    ("scientific-claim", claim),
    ("mutation", |context| {
        let outcomes: PathBuf = context.options.value_from_str("--outcomes")?;
        let baseline = context.repository.root.join(mutation::BASELINE);
        mutation::check(&outcomes, &baseline, context.options.contains("--tighten"))
    }),
    ("licenses", |context| {
        let verify = context.options.contains("--check");
        licenses::run(&context.repository, verify)
    }),
    ("docs", |context| {
        let only_stage = context.options.contains("--stage");
        docs::run(&context.repository, only_stage)
    }),
    ("hook", |context| {
        let name: String = context.options.free_from_str()?;
        hooks::run(&context.repository, &name)
    }),
    ("install-hooks", |context| {
        hooks::install(&context.repository)
    }),
];

fn dispatch(command: &str, mut options: Arguments) -> Result<Option<Report>> {
    let Some((_, run)) = COMMANDS.iter().find(|(name, _)| *name == command) else {
        return Ok(None);
    };
    let root: Option<PathBuf> = options.opt_value_from_str("--root")?;
    let base = std::env::var("BASE_REF").ok();
    let mut context = Context {
        repository: Repository::new(root.as_deref().unwrap_or(Path::new(".")))?,
        options,
        base: base.filter(|base| !base.is_empty()),
    };
    let report = run(&mut context)?;
    let unknown = context.options.finish();
    if unknown.is_empty() {
        return Ok(Some(report));
    }
    Err(format!("unexpected arguments {unknown:?}").into())
}

fn quality(context: &mut Context) -> Result<Report> {
    let gate = QualityGate::new(&context.repository)?;
    if context.options.contains("--tighten") {
        return gate.tighten();
    }
    gate.check()
}

fn documents(context: &mut Context) -> Result<Report> {
    let required = context.options.contains("--require-base");
    let change = match &context.base {
        _ if context.options.contains("--staged") => Change::Staged,
        Some(base) => Change::Since(base),
        None if required => return Err("a base revision is required; set BASE_REF".into()),
        None => Change::None,
    };
    document_noise::check(&context.repository, &change)
}

fn claim(context: &mut Context) -> Result<Report> {
    let file: Option<PathBuf> = context.options.opt_value_from_str("--body-file")?;
    let body = match file {
        Some(file) => std::fs::read_to_string(file)?,
        None => std::env::var("PR_BODY").map_err(|_| "pass --body-file or set PR_BODY")?,
    };
    scientific_claim::check(&context.repository.root, &body)
}
