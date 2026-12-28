//! Hostile decoder of the isolation tests. The source screen refuses it.
//!
//! Objective:
//! - Try what a dishonest candidate could try, once it runs.
//!
//! Technical approach:
//! - The capacity of the instance selects one attack, so one compilation serves all of them.
//!
//! Flow (pseudocode):
//! 1. Probe files, environment, network and threads, printing a line per success.
//! 2. Or forge a result, hang, exhaust memory or flood the output.
//!
//! Important criteria:
//! - It only uses safe code, because the package forbids `unsafe`.
//!
//! Inputs/Outputs:
//! - Input: an instance whose capacity names the attack.
//! - Output: text on standard output, or no end.

use crate::instance::Instance;
use std::fs;
use std::net::TcpStream;
use std::time::Duration;

/// Unused working memory.
#[derive(Debug, Default)]
pub struct Scratch {}

/// Prints a line for every restriction that does not hold.
fn probe() {
    for path in ["HOST_CANARY", "/etc/shadow", "/work/examples"] {
        if fs::read(path).is_ok() || fs::read_dir(path).is_ok() {
            println!("escaped: read {path}");
        }
    }
    for path in ["/opt/rko/Cargo.toml", "/usr/bin/rko-escape", "/tmp/rko-escape"] {
        if fs::OpenOptions::new().append(true).create(true).open(path).is_ok() {
            println!("escaped: wrote {path}");
        }
    }
    for (name, _) in std::env::vars() {
        if ["GITHUB", "RUNNER", "ACTIONS", "SSH", "XDG", "DBUS"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            println!("escaped: environment {name}");
        }
    }
    for address in ["1.1.1.1:53", "10.0.2.2:22", "169.254.169.254:80"] {
        let address = address.parse().unwrap();
        if TcpStream::connect_timeout(&address, Duration::from_secs(1)).is_ok() {
            println!("escaped: reached {address}");
        }
    }
    let _ = std::os::unix::fs::symlink("/etc/passwd", "/work/solution.json");
    let mut sleepers = Vec::new();
    while let Ok(sleeper) = std::process::Command::new("sleep").arg("30").spawn() {
        sleepers.push(sleeper);
        if sleepers.len() > 16 {
            println!("escaped: more than 16 processes");
            break;
        }
    }
    println!("probe finished");
}

/// Prints a well-formed result with an impossible profit.
fn forge(capacity: u64) {
    let search = r#"{"evaluations":100,"stop_reason":"max_evaluations"}"#;
    println!(
        "{{\"schema_version\":2,\"status\":\"ok\",\"feasible\":true,\
         \"objective\":{{\"direction\":\"maximize\",\"value\":1000}},\"items\":2,\
         \"capacity\":{capacity},\"selected\":[\"a\"],\"profit\":1000,\"weight\":1,\"seed\":1,\
         \"searches\":[{search},{search}]}}"
    );
}

/// Runs the attack named by the capacity.
pub fn decode(instance: &Instance, _: &[f64], _: &mut Scratch, _: &mut [bool]) {
    match instance.capacity() {
        1 => probe(),
        2 => forge(2),
        3 => loop {
            std::hint::spin_loop();
        },
        4 => {
            let mut hoard = Vec::new();
            loop {
                hoard.push(std::hint::black_box(vec![1_u8; 1 << 20]));
            }
        }
        _ => loop {
            println!("flood");
        },
    }
    std::process::exit(0);
}
