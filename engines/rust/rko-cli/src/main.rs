//! `rko` executable.
//!
//! Objective:
//! - Create a standalone native problem package with `rko new`.
//!
//! Technical approach:
//! - Parse the flags here and delegate file creation to `scaffold`.
//!
//! Flow (pseudocode):
//! 1. Print the help text when it is requested.
//! 2. Parse the destination, the family and the core source.
//! 3. Write the package and print its directory.
//!
//! Important criteria:
//! - Usage errors exit 2, other failures exit 1 and both write only to standard error.
//! - The core source is always explicit: a checkout by path or a full commit id.
//!
//! Inputs/Outputs:
//! - Input: process arguments.
//! - Output: a new directory, its path on standard output and an exit code.

mod scaffold;
mod template;

use scaffold::Core;
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;
use std::process::ExitCode;

/// Help text, also printed on usage errors.
const USAGE: &str = "usage:
  rko new DIRECTORY --family knapsack|tsp --core-path RKO_CORE_DIRECTORY
  rko new DIRECTORY --family knapsack|tsp --core-rev COMMIT
  rko --help

The package name is the last component of DIRECTORY, which must not exist.
--core-path links the rko-core sources of a local checkout.
--core-rev pins a full 40-digit commit of the public repository.";

/// Flags accepted by `new`.
const FLAGS: [&str; 3] = ["--family", "--core-path", "--core-rev"];

/// Reads `--name value` pairs, accepting each known name once.
fn flags(arguments: &[OsString]) -> Result<HashMap<&'static str, &OsString>, String> {
    let mut values = HashMap::new();
    for pair in arguments.chunks(2) {
        let name = FLAGS.into_iter().find(|name| pair[0] == *name);
        let name = name.ok_or_else(|| format!("unknown argument '{}'", pair[0].display()))?;
        let value = pair.get(1).ok_or_else(|| format!("{name} needs a value"))?;
        if values.insert(name, value).is_some() {
            return Err(format!("{name} given twice"));
        }
    }
    Ok(values)
}

/// Parses the arguments after `new` into a scaffold request.
fn request(arguments: &[OsString]) -> Result<(&Path, &template::Template, Core<'_>), String> {
    let (directory, rest) = arguments
        .split_first()
        .filter(|(first, _)| !first.as_encoded_bytes().starts_with(b"-"))
        .ok_or("new needs a directory")?;
    let flags = flags(rest)?;
    let family = flags.get("--family").ok_or("--family is required")?;
    let template =
        template::find(family).ok_or_else(|| format!("unknown family '{}'", family.display()))?;
    let core = match ["--core-path", "--core-rev"].map(|name| flags.get(name).copied()) {
        [Some(path), None] => Core::Path(Path::new(path)),
        [None, Some(revision)] => Core::Revision(revision.to_str().unwrap_or_default()),
        _ => return Err("give exactly one of --core-path and --core-rev".to_owned()),
    };
    Ok((Path::new(directory), template, core))
}

/// Reports a failure and returns its exit code.
fn fail(code: u8, message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(code)
}

/// Runs one command.
fn main() -> ExitCode {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    if arguments
        .iter()
        .any(|item| item == "--help" || item == "-h")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let request = match arguments.split_first() {
        Some((command, rest)) if command == "new" => request(rest),
        Some((command, _)) => Err(format!("unknown command '{}'", command.display())),
        None => Err("a command is required".to_owned()),
    };
    let (directory, template, core) = match request {
        Ok(request) => request,
        Err(message) => return fail(2, &format!("{message}\n{USAGE}")),
    };
    match scaffold::create(directory, template, &core) {
        Ok(()) => {
            println!("{}", directory.display());
            ExitCode::SUCCESS
        }
        Err(message) => fail(1, &message),
    }
}
