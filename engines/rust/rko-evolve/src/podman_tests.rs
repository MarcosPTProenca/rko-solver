//! Unit tests for the Podman container restriction policy and engine checks.
//!
//! Objective:
//! - Verify probe parsing, restriction flags, engine capability checks and the verifier command
//!   without Podman.
//!
//! Technical approach:
//! - Feed synthetic probe and `podman info` documents into `check_probe`, `restrictions`, and
//!   `check_engine`.
//!
//! Flow (pseudocode):
//! 1. Mutate one required restriction at a time and assert rejection.
//! 2. Assert no host mount flags appear in `restrictions`.
//! 3. Mutate `podman info` fields and assert unsuitable engines are rejected.
//! 4. Feed the flags of the verifier script to the real package command line.
//!
//! Important criteria:
//! - Runs deterministically without invoking Podman.
//!
//! Inputs/Outputs:
//! - Input: synthetic probe reports and JSON payloads.
//! - Output: unit test verdicts.

use super::*;
use serde_json::json;

/// Probe output of a correctly restricted solver container.
fn report() -> String {
    let none = "0000000000000000";
    format!(
        "uid 65534\npid 1\nnetwork lo\nNoNewPrivs 1\nCapInh {none}\nCapPrm {none}\nCapEff {none}\n\
         CapBnd {none}\nCapAmb {none}\nSeccomp 2\nmemory.max 268435456\nmemory.swap.max 0\n\
         pids.max 16\ncpu.max 100000 100000\nmount / overlay ro,nodev\n\
         mount /proc/sys proc ro\nmount /work tmpfs rw,nosuid,nodev\n"
    )
}

#[test]
fn accepts_only_the_exact_policy() {
    assert_eq!(check_probe(&report(), &SOLVER), Ok(()));
    assert!(check_probe(&report(), &COMPILER).is_err());
    for (from, to) in [
        ("uid 65534", "uid 0"),
        ("pid 1", "pid 4321"),
        ("network lo", "network eth0 lo"),
        ("NoNewPrivs 1", "NoNewPrivs 0"),
        ("CapEff 0000000000000000", "CapEff 00000000a80425fb"),
        ("Seccomp 2", "Seccomp 0"),
        ("memory.max 268435456", "memory.max max"),
        ("memory.swap.max 0", "memory.swap.max max"),
        ("pids.max 16", "pids.max max"),
        ("cpu.max 100000 100000", "cpu.max max 100000"),
        ("mount / overlay ro,nodev", "mount / overlay rw,nodev"),
        ("mount / overlay ro,nodev\n", ""),
        ("mount /work", "mount /home/user ext4 ro\nmount /work"),
        ("mount /work", "mount /workspace ext4 ro\nmount /work"),
        ("mount /work", "mount /run/secrets tmpfs ro\nmount /work"),
        ("mount /work", "writable /opt/rko\nmount /work"),
    ] {
        let altered = report().replace(from, to);
        assert_ne!(altered, report(), "{from}");
        assert!(check_probe(&altered, &SOLVER).is_err(), "{to}");
    }
}

#[test]
fn mounts_nothing_from_the_host() {
    for profile in [COMPILER, SOLVER] {
        let arguments = restrictions(&profile);
        let mounts = |argument: &&String| {
            ["--volume", "-v", "--mount", "--device", "--privileged"]
                .iter()
                .any(|flag| argument.starts_with(flag))
        };
        assert_eq!(arguments.iter().find(mounts), None);
        for required in "--rm --pull=never --network=none --pid=private --ipc=private \
            --read-only --read-only-tmpfs=false --user=65534:65534 --cap-drop=all \
            --security-opt=no-new-privileges"
            .split(' ')
        {
            assert!(arguments.iter().any(|argument| argument == required));
        }
    }
}

#[test]
fn refuses_an_unsuitable_engine() {
    let info = json!({
        "host": {
            "security": {"rootless": true},
            "serviceIsRemote": false,
            "cgroupVersion": "v2",
            "cgroupControllers": ["cpu", "memory", "pids"],
        },
        "version": {"Version": "5.0.0"},
    });
    assert_eq!(check_engine(&info), Ok("5.0.0".to_owned()));
    for (pointer, value) in [
        ("/host/security/rootless", json!(false)),
        ("/host/serviceIsRemote", json!(true)),
        ("/host/cgroupVersion", json!("v1")),
        ("/host/cgroupControllers", json!(["memory", "pids"])),
        ("/host/cgroupControllers", json!([])),
    ] {
        let mut altered = info.clone();
        *altered.pointer_mut(pointer).unwrap() = value;
        assert!(check_engine(&altered).is_err(), "{pointer}");
    }
    assert!(check_engine(&json!({})).is_err());
}

#[test]
fn verifier_script_uses_only_flags_of_the_package_command_line() {
    let (_, call) = VERIFY.split_once("/opt/rko/bin/verifier ").unwrap();
    let (call, _) = call.split_once("< /dev/null").unwrap();
    let arguments: Vec<OsString> = call
        .split_whitespace()
        .filter(|word| *word != "\\")
        .map(OsString::from)
        .collect();
    let failure = problem_package::cli::run(&arguments).unwrap_err();
    assert_eq!(failure.code, 1, "{}", failure.message);
}
