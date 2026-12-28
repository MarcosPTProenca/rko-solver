//! Embedded problem packages used as templates.
//!
//! Objective:
//! - Make every scaffolded package start from code that this repository builds and tests.
//!
//! Technical approach:
//! - The files of `examples/native-*` are compiled into the executable unchanged.
//!
//! Flow (pseudocode):
//! 1. Embed the files of each family.
//! 2. Find the template of a requested family.
//!
//! Important criteria:
//! - `tests/scaffold.rs` fails when an example has a file that is not listed here.
//!
//! Inputs/Outputs:
//! - Input: a family name.
//! - Output: the package name and the files of its template.

use std::ffi::OsStr;

/// One verified example package.
pub struct Template {
    /// Value of `--family`.
    family: &'static str,
    /// Package name used by the example.
    pub package: &'static str,
    /// Relative path and content of every file.
    pub files: &'static [(&'static str, &'static str)],
}

/// Embeds the listed files of one example directory.
macro_rules! embed {
    ($directory:literal, $($file:literal),+ $(,)?) => {
        &[$(($file, include_str!(concat!("../../../../examples/", $directory, "/", $file)))),+]
    };
}

/// Embeds the files common to every family and the given instances.
macro_rules! package {
    ($directory:literal, $($instance:literal),+) => {
        embed!(
            $directory,
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src/cli.rs",
            "src/decoder.rs",
            "src/input.rs",
            "src/instance.rs",
            "src/lib.rs",
            "src/main.rs",
            "src/objective.rs",
            "src/problem.rs",
            "src/report.rs",
            "src/solve.rs",
            "src/telemetry.rs",
            "src/verify.rs",
            "tests/cli.rs",
            "tests/library.rs",
            $($instance),+
        )
    };
}

/// Every available template.
static TEMPLATES: [Template; 2] = [
    Template {
        family: "knapsack",
        package: "rko-knapsack",
        files: package!(
            "native-knapsack",
            "instances/tiny.json",
            "instances/medium.json"
        ),
    },
    Template {
        family: "tsp",
        package: "rko-tsp",
        files: package!("native-tsp", "instances/tiny.tsp", "instances/grid36.tsp"),
    },
];

/// Finds the template of a family.
pub fn find(family: &OsStr) -> Option<&'static Template> {
    TEMPLATES.iter().find(|template| family == template.family)
}
