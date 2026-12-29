//! Process-level tests of the `rko-knapsack` executable.
//!
//! Objective:
//! - Check exit codes, stream separation, budgets, seeds and witness replay.
//!
//! Technical approach:
//! - Spawn the built binary with the `tiny` fixture and temporary files. Nothing here depends
//!   on the problem, so the file stays unchanged when the package is adapted.
//!
//! Flow (pseudocode):
//! 1. Run a command.
//! 2. Inspect status, standard output and standard error.
//!
//! Important criteria:
//! - Failures write nothing to standard output.
//! - Every field of a `solve` document outside `TELEMETRY` is a claim that `verify` checks.
//!
//! Inputs/Outputs:
//! - Input: command lines.
//! - Output: test verdicts.

use problem_package::cli::MAX_SOLUTION_BYTES;
use problem_package::instance::MAX_FILE_BYTES;
use serde_json::Value;
use serde_json::json;
use std::ffi::OsStr;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Output;

/// Fields that describe the run instead of the solution.
const TELEMETRY: [&str; 6] = [
    "searches",
    "evaluations",
    "seed",
    "configuration",
    "core",
    "timings",
];

/// Path of the `tiny` instance.
fn tiny() -> PathBuf {
    let instances = Path::new(env!("CARGO_MANIFEST_DIR")).join("instances");
    std::fs::read_dir(instances)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.file_stem() == Some(OsStr::new("tiny")))
        .unwrap()
}

/// Temporary path unique to this test process.
fn temporary(name: impl AsRef<OsStr>) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(std::process::id().to_string());
    std::fs::create_dir_all(&directory).unwrap();
    directory.join(name.as_ref())
}

/// Runs the binary.
fn run<T: AsRef<OsStr>>(arguments: &[T]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rko-knapsack"))
        .args(arguments)
        .output()
        .unwrap()
}

/// Checks a success and returns its standard output.
fn success(output: Output) -> String {
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

/// Checks a failure with `code` and returns its diagnostic.
fn failure(output: Output, code: i32) -> String {
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

/// Runs a command on an instance file.
fn on_instance(command: &str, instance: &Path, rest: &[&str]) -> Output {
    let mut arguments = vec![
        command.as_ref(),
        "--instance".as_ref(),
        instance.as_os_str(),
    ];
    arguments.extend(rest.iter().map(OsStr::new));
    run(&arguments)
}

/// Solves `tiny` with one worker and 500 evaluations per search.
fn solve(seed: &str) -> Value {
    let budget = ["--max-evaluations", "500", "--threads", "1", "--seed", seed];
    serde_json::from_str(&success(on_instance("solve", &tiny(), &budget))).unwrap()
}

/// Replays a document saved under a unique name.
fn verify(name: &str, content: &str) -> Output {
    let path = temporary(name);
    std::fs::write(&path, content).unwrap();
    on_instance("verify", &tiny(), &["--solution", path.to_str().unwrap()])
}

/// Contradicting versions of one claimed value.
fn forgeries(value: &Value) -> Vec<Value> {
    let mut forged = vec![Value::Null];
    match value {
        Value::Bool(flag) => forged.push(json!(!flag)),
        Value::Number(number) => forged.push(match number.as_u64() {
            Some(integer) => json!(integer + 1),
            None => json!(number.as_f64().unwrap() + 1.0),
        }),
        Value::String(text) => forged.push(json!(format!("{text}x"))),
        Value::Array(items) if !items.is_empty() => {
            forged.push(json!(items[1..]));
            forged.push(json!([items.as_slice(), &items[..1]].concat()));
        }
        Value::Object(fields) => {
            for (name, field) in fields {
                for other in forgeries(field) {
                    let mut fields = fields.clone();
                    fields.insert(name.clone(), other);
                    forged.push(Value::Object(fields));
                }
            }
            forged.push(fields.values().cloned().collect());
        }
        Value::Array(_) | Value::Null => {}
    }
    forged
}

#[test]
fn prints_help_with_exit_zero() {
    for arguments in [&["--help"][..], &["-h"], &["solve", "--help"]] {
        assert!(success(run(arguments)).starts_with("usage:"));
    }
}

#[test]
fn solves_reports_and_replays() {
    let document = solve("5");
    assert_eq!(document["schema_version"], 2);
    assert_eq!(document["status"], "ok");
    assert_eq!(document["feasible"], true);
    assert_eq!(
        document["evaluations"],
        json!({"total": 1000, "initialization": 0, "per_search": [500, 500]})
    );
    for search in document["searches"].as_array().unwrap() {
        assert_eq!(search["evaluations"], 500);
        assert_eq!(search["stop_reason"], "max_evaluations");
    }
    assert_eq!(document["configuration"]["workers"], 1);
    assert_eq!(document["configuration"]["max_evaluations_per_search"], 500);
    assert_eq!(document["core"]["name"], "rko-core");
    for field in ["version", "git_revision"] {
        assert_ne!(document["core"][field], "", "{field}");
    }
    assert_ne!(document["core"]["version"], "unknown");
    assert!(document["timings"]["solve_seconds"].is_number());
    let replay = success(verify("solution.json", &document.to_string()));
    let replay: Value = serde_json::from_str(&replay).unwrap();
    assert_eq!(replay["status"], "verified");
}

#[test]
fn reads_back_the_numbers_it_writes() {
    for number in [227.12865020548986, 201.94366859358973, 110.99720202964103] {
        let text = json!(number).to_string();
        assert_eq!(serde_json::from_str::<f64>(&text).unwrap(), number);
    }
}

#[test]
fn passes_the_seed_to_the_engine() {
    let [first, again, other] = ["5", "5", "6"].map(solve);
    let seeds = |document: &Value| -> Vec<u64> {
        let searches = document["searches"].as_array().unwrap();
        let seeds = searches.iter().map(|search| search["seed"].as_u64());
        seeds.map(Option::unwrap).collect()
    };
    assert_eq!(first["seed"], 5);
    assert_eq!(seeds(&first), seeds(&again));
    assert!(
        seeds(&first)
            .iter()
            .zip(seeds(&other))
            .all(|(a, b)| *a != b)
    );
}

#[test]
fn rejects_every_contradicting_claim() {
    let document = solve("5");
    let claimed = document.as_object().unwrap().iter();
    for (name, value) in claimed.filter(|(name, _)| !TELEMETRY.contains(&name.as_str())) {
        for forged in forgeries(value) {
            let mut document = document.clone();
            document[name] = forged;
            let text = document.to_string();
            let message = failure(verify("forged.json", &text), 1);
            assert!(message.contains("verification failed"), "{message}");
        }
        let mut missing = document.clone();
        missing.as_object_mut().unwrap().remove(name);
        failure(verify("missing.json", &missing.to_string()), 1);
    }
}

#[test]
fn rejects_documents_that_are_not_objects() {
    let fields: Value = solve("5").as_object().unwrap().values().cloned().collect();
    for text in [fields.to_string(), "[]".to_owned(), "{".to_owned()] {
        let message = failure(verify("shape.json", &text), 1);
        assert!(message.contains("malformed solution"), "{message}");
    }
}

#[test]
fn reports_data_errors_with_exit_one() {
    let broken = temporary("broken");
    std::fs::write(&broken, "{").unwrap();
    failure(on_instance("validate", &broken, &[]), 1);
    let missing = failure(on_instance("solve", Path::new("/nonexistent"), &[]), 1);
    assert!(missing.contains("cannot read"), "{missing}");
    let budget = failure(
        on_instance("solve", &tiny(), &["--max-evaluations", "0"]),
        1,
    );
    assert!(budget.contains("max_evaluations"), "{budget}");
}

#[test]
fn rejects_oversized_files() {
    let large = temporary("large");
    File::create(&large)
        .unwrap()
        .set_len(MAX_FILE_BYTES + 1)
        .unwrap();
    let message = failure(on_instance("validate", &large, &[]), 1);
    assert!(message.contains("file exceeds"), "{message}");
    File::create(&large)
        .unwrap()
        .set_len(MAX_SOLUTION_BYTES + 1)
        .unwrap();
    let solution = ["--solution", large.to_str().unwrap()];
    let message = failure(on_instance("verify", &tiny(), &solution), 1);
    assert!(message.contains("file exceeds"), "{message}");
}

#[test]
fn reports_usage_errors_with_exit_two() {
    let tiny = tiny();
    let tiny = tiny.to_str().unwrap();
    let cases: [&[&str]; 13] = [
        &[],
        &["optimize"],
        &["validate"],
        &["validate", "--instance"],
        &["validate", "--instance", tiny, "--seed", "1"],
        &["solve", "--instance", tiny, "--instance", tiny],
        &["solve", "--instance", tiny, "--seed", "-1"],
        &["solve", "--instance", tiny, "--threads", "0"],
        &["solve", "--instance", tiny, "--format", "yaml"],
        &["solve", "--instance", tiny, "--algorithms", "NOT_AN_ALGO"],
        &["solve", "--instance", tiny, "--algorithms", "BRKGA,"],
        &["solve", "--instance", tiny, "--adaptation", "invalid"],
        &["solve", "--instance", tiny, "--pool-size", "0"],
    ];
    for arguments in cases {
        let message = failure(run(arguments), 2);
        assert!(message.contains("usage:"), "{arguments:?}");
    }
}

#[test]
fn selects_algorithms_adaptation_and_pool_size_from_cli() {
    let custom: Value = serde_json::from_str(&success(on_instance(
        "solve",
        &tiny(),
        &[
            "--seed",
            "5",
            "--max-evaluations",
            "40",
            "--threads",
            "1",
            "--algorithms",
            "SA,ILS",
            "--adaptation",
            "adaptive",
            "--pool-size",
            "8",
        ],
    )))
    .unwrap();
    let searches = custom["searches"].as_array().unwrap();
    let names: Vec<&str> = searches
        .iter()
        .map(|s| s["algorithm"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["SA", "ILS"]);
    assert_eq!(custom["configuration"]["adaptation"], "adaptive");
    assert_eq!(custom["configuration"]["pool_size"], 8);
    let portfolio = custom["configuration"]["portfolio"].as_array().unwrap();
    assert_eq!(portfolio.len(), 2);
    assert_eq!(portfolio[0]["adaptive"], true);
    let verified: Value =
        serde_json::from_str(&success(verify("custom.json", &custom.to_string()))).unwrap();
    assert_eq!(verified["status"], "verified");
    assert_eq!(verified["objective"], custom["objective"]);
}

#[cfg(target_os = "linux")]
#[test]
fn opens_paths_that_are_not_utf8() {
    use std::os::unix::ffi::OsStrExt;
    let path = temporary(OsStr::from_bytes(b"inst\xffance"));
    std::fs::copy(tiny(), &path).unwrap();
    success(on_instance("validate", &path, &[]));
}
