//! Embedded problem packages used as templates.
//!
//! Objective:
//! - Make every scaffolded package start from code that this repository builds and tests.
//!
//! Technical approach:
//! - The files of `examples/native-*` are compiled into the executable. The files that do not
//!   depend on the problem exist once, in `examples/native-knapsack`; the other examples
//!   refer to them by path.
//!
//! Flow (pseudocode):
//! 1. Embed the common files and the files of each family.
//! 2. Find the template of a requested family.
//!
//! Important criteria:
//! - `tests/scaffold.rs` fails when an example has a file that is not listed here.
//!
//! Inputs/Outputs:
//! - Input: a family name.
//! - Output: the package name and the files of its template.

use std::ffi::OsStr;

/// Relative path and content of one file.
pub type File = (&'static str, &'static str);

/// One verified example package.
pub struct Template {
    /// Value of `--family`.
    family: &'static str,
    /// Package name used by the example.
    pub package: &'static str,
    /// Files that define the problem.
    files: &'static [File],
}

impl Template {
    /// Every file of the package.
    pub fn files(&self) -> impl Iterator<Item = &File> {
        COMMON.iter().chain(self.files)
    }
}

/// Embeds files of one example directory.
macro_rules! embed {
    ($directory:literal, $($file:literal),+ $(,)?) => {
        &[$(($file, include_str!(concat!("../../../../examples/", $directory, "/", $file)))),+]
    };
}

/// Embeds the files that define the problem of one example and the given instances.
macro_rules! package {
    ($directory:literal, $($instance:literal),+) => {
        embed!(
            $directory,
            "Cargo.toml",
            "Cargo.lock",
            "src/decoder.rs",
            "src/instance.rs",
            "src/lib.rs",
            "src/objective.rs",
            "src/verify.rs",
            "tests/cli.rs",
            "tests/library.rs",
            $($instance),+
        )
    };
}

/// Files that do not depend on the problem.
static COMMON: &[File] = embed!(
    "native-knapsack",
    "build.rs",
    "src/cli.rs",
    "src/input.rs",
    "src/main.rs",
    "src/problem.rs",
    "src/report.rs",
    "src/solve.rs",
    "src/telemetry.rs",
);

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
