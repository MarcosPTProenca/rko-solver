//! Rootless Podman runner, the only runtime of generated code.
//!
//! Objective:
//! - Compile and execute a candidate where it can reach neither the host nor its verdict.
//!
//! Technical approach:
//! - The image, named by content id, holds the toolchain, the trusted sources and their
//!   dependencies. Containers mount nothing from the host: the candidate, the executable and
//!   the instance enter through standard input, and results leave through standard output.
//! - Every container is new, runs as `nobody` without network or capabilities, has a read-only
//!   root and one bounded in-memory work directory, and is removed afterwards.
//!
//! Flow (pseudocode):
//! 1. `qualify`: require rootless Podman with cgroup v2 and its controllers, resolve the image
//!    and compare the restrictions seen inside a container with the policy.
//! 2. `compile`: copy the trusted sources to the work directory, replace only `decoder.rs`,
//!    build offline and return the executable.
//! 3. `solve`: run the executable on one cell and return its document.
//!
//! Important criteria:
//! - Fail closed: a missing engine, image, controller or restriction is an error. Nothing in
//!   this crate executes a candidate in another way.
//! - The guard inside the container, the engine timeout and the host deadline are independent;
//!   the engine one also ends the container when this process dies.
//!
//! Inputs/Outputs:
//! - Input: an image id, decoder texts and jobs.
//! - Output: untrusted bytes, or a classified `RunError`.

use crate::process;
use crate::process::Bounds;
use crate::process::End;
use crate::process::Finished;
use crate::runner::Job;
use crate::runner::RunError;
use crate::runner::Runner;
use crate::runner::Runtime;
use crate::source::is_sha256;
use serde_json::Value;
use std::ffi::OsString;
use std::process::Command;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

/// Seconds that one container may take beyond its own guard, including its removal.
pub const GRACE_SECONDS: u64 = 40;
/// Largest accepted executable.
const MAX_BINARY: u64 = 32 * 1024 * 1024;
/// Largest accepted result document or administrative answer.
const MAX_DOCUMENT: u64 = 1024 * 1024;
/// Largest accepted standard error.
const MAX_DIAGNOSTICS: u64 = 256 * 1024;
/// Characters of a diagnostic that are kept.
const MAX_MESSAGE: usize = 2000;
/// Exit code of the scripts when their time guard expired.
const EXIT_DEADLINE: i32 = 64;
/// Label that names the containers of this program.
const LABEL: &str = "io.rko.evolve=candidate";
/// Host variables that the engine needs to find its own state.
const ENVIRONMENT: [&str; 4] = [
    "PATH",
    "HOME",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
];
/// Trees that the engine mounts by itself.
const MOUNT_TREES: [&str; 3] = ["/dev", "/proc", "/sys"];
/// Single mount points that the engine creates; any other one came from the host.
const MOUNT_POINTS: [&str; 7] = [
    "/work",
    "/etc/group",
    "/etc/hostname",
    "/etc/hosts",
    "/etc/passwd",
    "/etc/resolv.conf",
    "/run/.containerenv",
];

/// Prints the restrictions in force, one per line.
const PROBE: &str = r#"
echo "uid $(id -u)"
echo "pid $$"
echo "network $(echo $(ls /sys/class/net))"
while read -r key value; do
  case "$key" in NoNewPrivs:|Cap*:|Seccomp:) echo "${key%:} $value" ;; esac
done < /proc/self/status
for file in memory.max memory.swap.max pids.max cpu.max; do
  echo "$file $(cat "/sys/fs/cgroup/$file")"
done
for path in / /opt/rko /run /tmp /etc; do
  if (: > "$path/rko-probe") 2>/dev/null; then echo "writable $path"; fi
done
while read -r _ point kind options _; do echo "mount $point $kind $options"; done < /proc/self/mounts
"#;

/// Replaces the decoder and builds the package without a network.
const COMPILE: &str = r#"
set -eu
cp -R /opt/rko/. /work/
cd /work/examples/native-knapsack
cat > src/decoder.rs
timeout --kill-after=1 "$1" cargo build --release --locked --offline --quiet >&2 || {
  code=$?
  [ "$code" = 124 ] && exit 64
  exit 65
}
cat target/release/rko-knapsack
"#;

/// Splits the input into the executable and the instance, then solves one cell.
const SOLVE: &str = r#"
set -eu
head -c "$1" > /work/candidate
cat > /work/instance.json
chmod 500 /work/candidate
cd /work
timeout --kill-after=1 "$2" ./candidate solve --instance instance.json --seed "$3" \
  --max-evaluations "$4" --time-limit "$5" --threads 1 --format json < /dev/null || {
  code=$?
  [ "$code" = 124 ] && exit 64
  exit 65
}
"#;

/// Resources of one kind of container.
#[derive(Clone, Copy, Debug)]
struct Profile {
    /// Memory ceiling in bytes; swap adds nothing.
    memory: u64,
    /// Process and thread ceiling.
    pids: u32,
    /// Open file ceiling.
    files: u32,
    /// Size of the work directory, which also counts as memory.
    work: u64,
}

/// Limits of a compilation.
const COMPILER: Profile = Profile {
    memory: 2 << 30,
    pids: 128,
    files: 1024,
    work: 1 << 30,
};
/// Limits of a panel cell.
const SOLVER: Profile = Profile {
    memory: 256 << 20,
    pids: 16,
    files: 64,
    work: 48 << 20,
};

/// Work of one container.
struct Task<'a> {
    /// Resources.
    profile: Profile,
    /// Shell text run by the image.
    script: &'a str,
    /// Positional parameters of the script.
    arguments: Vec<String>,
    /// Standard input.
    input: Vec<u8>,
    /// Seconds after which the engine ends the container.
    seconds: u64,
    /// Largest accepted standard output.
    output: u64,
}

/// Keeps a bounded, printable part of an untrusted diagnostic.
pub(crate) fn printable(bytes: &[u8]) -> String {
    let kept = &bytes[..bytes.len().min(MAX_MESSAGE)];
    let text = kept.iter().map(|byte| match byte {
        b'\n' | b' '..=b'~' => char::from(*byte),
        _ => '?',
    });
    text.collect::<String>().trim().to_owned()
}

/// Arguments of `podman run` up to the image, without name or timeout.
fn restrictions(profile: &Profile) -> Vec<String> {
    let Profile {
        memory,
        pids,
        files,
        work,
    } = profile;
    let mut arguments: Vec<String> = [
        "run",
        "--rm",
        "--interactive",
        "--pull=never",
        "--network=none",
        "--no-hosts",
        "--pid=private",
        "--ipc=private",
        "--http-proxy=false",
        "--read-only",
        "--read-only-tmpfs=false",
        "--user=65534:65534",
        "--cap-drop=all",
        "--security-opt=no-new-privileges",
        "--cpus=1",
        "--ulimit=core=0:0",
        "--log-driver=none",
        "--workdir=/",
    ]
    .map(str::to_owned)
    .to_vec();
    arguments.extend([
        format!("--label={LABEL}"),
        format!("--memory={memory}"),
        format!("--memory-swap={memory}"),
        format!("--pids-limit={pids}"),
        format!("--ulimit=nofile={files}:{files}"),
        format!("--tmpfs=/work:rw,exec,nosuid,nodev,size={work},mode=1777"),
    ]);
    arguments
}

/// Whether the probe reports a mount that the engine does not create by itself.
fn is_foreign(point: &str) -> bool {
    let within = |tree: &&str| point == *tree || point.starts_with(&format!("{tree}/"));
    !MOUNT_POINTS.contains(&point) && !MOUNT_TREES.iter().any(within)
}

/// Checks one line of the probe that does not have a single expected value.
fn check_line(line: &str) -> Result<(), String> {
    let words: Vec<&str> = line.split(' ').collect();
    let refused = match words[..] {
        ["writable", ..] => true,
        ["mount", "/", _, options] => options.split(',').all(|option| option != "ro"),
        ["mount", point, ..] => is_foreign(point),
        _ => false,
    };
    if refused {
        Err(format!("container restriction is missing: {line}"))
    } else {
        Ok(())
    }
}

/// Compares the output of the probe with the policy.
fn check_probe(report: &str, profile: &Profile) -> Result<(), String> {
    let none = "0000000000000000";
    let expected = [
        "uid 65534".to_owned(),
        "pid 1".to_owned(),
        "network lo".to_owned(),
        "NoNewPrivs 1".to_owned(),
        "Seccomp 2".to_owned(),
        format!("CapInh {none}"),
        format!("CapPrm {none}"),
        format!("CapEff {none}"),
        format!("CapBnd {none}"),
        format!("CapAmb {none}"),
        format!("memory.max {}", profile.memory),
        "memory.swap.max 0".to_owned(),
        format!("pids.max {}", profile.pids),
        "cpu.max 100000 100000".to_owned(),
    ];
    let lines: Vec<&str> = report.lines().collect();
    if let Some(missing) = expected.iter().find(|line| !lines.contains(&line.as_str())) {
        return Err(format!("container restriction is missing: {missing}"));
    }
    if !lines.iter().any(|line| line.starts_with("mount / ")) {
        return Err("container restriction is missing: mount table".to_owned());
    }
    lines.into_iter().try_for_each(check_line)
}

/// Checks the description of the engine and returns its version.
fn check_engine(info: &Value) -> Result<String, String> {
    let host = &info["host"];
    let controllers: Vec<&str> = host["cgroupControllers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let required = [
        (host["security"]["rootless"] == true, "rootless mode"),
        (host["serviceIsRemote"] == false, "a local engine"),
        (host["cgroupVersion"] == "v2", "cgroup v2"),
        (controllers.contains(&"cpu"), "the cpu controller"),
        (controllers.contains(&"memory"), "the memory controller"),
        (controllers.contains(&"pids"), "the pids controller"),
    ];
    for (present, name) in required {
        if !present {
            return Err(format!("Podman does not provide {name}"));
        }
    }
    Ok(info["version"]["Version"]
        .as_str()
        .unwrap_or("unknown")
        .to_owned())
}

/// Checks the description of the image and returns the commit of its trusted sources.
fn check_image(inspected: &Value, image: &str) -> Result<String, String> {
    let entry = &inspected[0];
    let id = entry["Id"].as_str().unwrap_or_default();
    if id.trim_start_matches("sha256:") != image {
        return Err("Podman resolved another image than the pinned one".to_owned());
    }
    let revision = entry["Labels"]["org.opencontainers.image.revision"].as_str();
    revision
        .filter(|text| text.len() >= 40 && text.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .map(str::to_owned)
        .ok_or_else(|| "image does not name the full commit of its sources".to_owned())
}

/// Rootless Podman command line.
#[derive(Debug)]
pub struct Podman {
    /// Engine executable.
    program: OsString,
    /// Containers started so far, part of their names.
    started: u64,
}

impl Podman {
    /// Uses the given engine executable, which must be Podman.
    #[must_use]
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            started: 0,
        }
    }

    /// Engine command with a minimal environment.
    fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        command.env_clear().current_dir("/");
        for name in ENVIRONMENT {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
    }

    /// Runs an administrative command and returns its standard output.
    fn administer(&self, arguments: &[&str]) -> Result<Vec<u8>, String> {
        let bounds = Bounds {
            deadline: Duration::from_secs(20),
            output: MAX_DOCUMENT,
            diagnostics: MAX_DIAGNOSTICS,
        };
        let command = &mut self.command();
        let finished = process::run(command.args(arguments), Vec::new(), &bounds, || Ok(()))?;
        match finished.end {
            End::Exited(Some(0)) => Ok(finished.output),
            end => Err(format!(
                "podman {} failed ({end:?}): {}",
                arguments[0],
                printable(&finished.diagnostics)
            )),
        }
    }

    /// Runs an administrative command that answers with JSON.
    fn query(&self, arguments: &[&str]) -> Result<Value, String> {
        serde_json::from_slice(&self.administer(arguments)?)
            .map_err(|error| format!("podman {} answered: {error}", arguments[0]))
    }

    /// Name that no other container has.
    fn container_name(&mut self) -> String {
        self.started += 1;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let process = std::process::id();
        format!("rko-evolve-{process}-{}-{}", now.as_nanos(), self.started)
    }

    /// Runs one container and removes it.
    fn contain(&mut self, image: &str, task: Task) -> Result<Finished, String> {
        let name = self.container_name();
        let mut command = self.command();
        command
            .args(restrictions(&task.profile))
            .arg(format!("--name={name}"))
            .arg(format!("--timeout={}", task.seconds))
            .args([image, "sh", "-c", task.script, "sh"])
            .args(&task.arguments);
        let bounds = Bounds {
            deadline: Duration::from_secs(task.seconds + 5),
            output: task.output,
            diagnostics: MAX_DIAGNOSTICS,
        };
        process::run(&mut command, task.input, &bounds, || {
            self.administer(&["rm", "--force", "--ignore", "--time=1", &name])
                .map(|_| ())
        })
    }

    /// Runs one container on behalf of a candidate and requires a normal end with output.
    fn execute(&mut self, image: &str, task: Task) -> Result<Vec<u8>, RunError> {
        let finished = self
            .contain(image, task)
            .map_err(RunError::Infrastructure)?;
        if finished.end != End::Exited(Some(0)) {
            Err(classify(&finished))
        } else if finished.output.is_empty() {
            Err(RunError::Candidate("no or too much output".to_owned()))
        } else {
            Ok(finished.output)
        }
    }

    /// Compares the restrictions inside one kind of container with the policy.
    fn probe(&mut self, image: &str, profile: Profile) -> Result<(), String> {
        let task = Task {
            profile,
            script: PROBE,
            arguments: Vec::new(),
            input: Vec::new(),
            seconds: 20,
            output: MAX_DOCUMENT,
        };
        let finished = self.contain(image, task)?;
        if finished.end != End::Exited(Some(0)) {
            let detail = printable(&finished.diagnostics);
            return Err(format!(
                "container probe failed ({:?}): {detail}",
                finished.end
            ));
        }
        check_probe(&String::from_utf8_lossy(&finished.output), &profile)
    }
}

/// Attributes an abnormal end to the candidate or to the engine.
fn classify(finished: &Finished) -> RunError {
    let detail = printable(&finished.diagnostics);
    match finished.end {
        End::Exited(Some(EXIT_DEADLINE)) | End::Deadline => {
            RunError::Candidate("time limit exceeded".to_owned())
        }
        End::Flood => RunError::Candidate("output limit exceeded".to_owned()),
        End::Exited(Some(code @ 125..=127)) => {
            RunError::Infrastructure(format!("podman run failed with code {code}: {detail}"))
        }
        End::Exited(code) => RunError::Candidate(format!("failed with code {code:?}: {detail}")),
    }
}

impl Runner for Podman {
    /// Checks the engine, the image and the restrictions of both kinds of container.
    fn qualify(&mut self, image: &str) -> Result<Runtime, String> {
        if !is_sha256(image) {
            return Err("the image must be a full content id".to_owned());
        }
        let engine = check_engine(&self.query(&["info", "--format=json"])?)?;
        let revision = check_image(&self.query(&["image", "inspect", image])?, image)?;
        [COMPILER, SOLVER]
            .into_iter()
            .try_for_each(|profile| self.probe(image, profile))?;
        Ok(Runtime {
            image: image.to_owned(),
            revision,
            engine,
        })
    }

    /// Builds the package with the candidate decoder.
    fn compile(&mut self, image: &str, source: &str, seconds: u64) -> Result<Vec<u8>, RunError> {
        let task = Task {
            profile: COMPILER,
            script: COMPILE,
            arguments: vec![seconds.to_string()],
            input: source.as_bytes().to_vec(),
            seconds: seconds + 15,
            output: MAX_BINARY,
        };
        let binary = self.execute(image, task)?;
        if binary.starts_with(b"\x7fELF") {
            Ok(binary)
        } else {
            Err(RunError::Candidate("no executable was built".to_owned()))
        }
    }

    /// Runs the executable on one cell.
    fn solve(&mut self, image: &str, binary: &[u8], job: &Job) -> Result<Vec<u8>, RunError> {
        let guard = job.seconds + 5;
        let arguments = [
            binary.len() as u64,
            guard,
            job.seed,
            job.max_evaluations,
            job.seconds,
        ];
        let task = Task {
            profile: SOLVER,
            script: SOLVE,
            arguments: arguments.map(|value| value.to_string()).to_vec(),
            input: [binary, job.instance].concat(),
            seconds: guard + 10,
            output: MAX_DOCUMENT,
        };
        self.execute(image, task)
    }
}

#[cfg(test)]
mod tests {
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
}
