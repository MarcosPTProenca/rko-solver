//! Bounded execution of one container engine command.
//!
//! Objective:
//! - Never wait forever, buffer without limit or leave a child behind.
//!
//! Technical approach:
//! - One thread writes the input and one per stream reads at most its limit, while the caller
//!   polls the child against a deadline.
//!
//! Flow (pseudocode):
//! 1. Spawn the command with the three streams piped.
//! 2. Poll until the child exits, a stream passes its limit or the deadline expires.
//! 3. Kill the child when it did not exit by itself, and call `stop` to end its container.
//! 4. Collect the streams.
//!
//! Important criteria:
//! - A reader that passes its limit stops reading, so a flood costs a bounded amount of memory.
//! - Streams that stay open after the child ended are an error, not a wait.
//!
//! Inputs/Outputs:
//! - Input: a command, its input, `Bounds` and a function that ends the container.
//! - Output: `Finished`, or an I/O message.

use problem_package::input::read_bounded;
use std::io;
use std::io::Read;
use std::io::Write;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::mpsc;
use std::sync::mpsc::Receiver;
use std::thread;
use std::time::Duration;
use std::time::Instant;

/// Pause between two checks of the child.
const POLL: Duration = Duration::from_millis(10);
/// Time allowed for the streams to close after the child ended.
const DRAIN: Duration = Duration::from_secs(10);

/// Limits of one command.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    /// Wall time before the child is killed.
    pub deadline: Duration,
    /// Largest accepted standard output.
    pub output: u64,
    /// Largest accepted standard error.
    pub diagnostics: u64,
}

/// How a command ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// It exited; `None` when a signal ended it.
    Exited(Option<i32>),
    /// The deadline expired.
    Deadline,
    /// A stream passed its limit.
    Flood,
}

/// Finished command.
#[derive(Debug)]
pub struct Finished {
    /// How the command ended.
    pub end: End,
    /// Standard output, empty after a flood.
    pub output: Vec<u8>,
    /// Standard error, empty after a flood.
    pub diagnostics: Vec<u8>,
}

/// Reads one stream in its own thread.
fn collect(stream: impl Read + Send + 'static, limit: u64) -> Receiver<io::Result<Vec<u8>>> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || sender.send(read_bounded(stream, limit)));
    receiver
}

/// Reader of one stream and the result it may already have delivered.
struct Stream {
    /// Channel of the reader thread.
    receiver: Receiver<io::Result<Vec<u8>>>,
    /// Delivered result.
    result: Option<io::Result<Vec<u8>>>,
}

impl Stream {
    /// Starts reading an optional pipe; a missing pipe never delivers.
    fn open(pipe: Option<impl Read + Send + 'static>, limit: u64) -> Self {
        let receiver = pipe.map_or_else(|| mpsc::channel().1, |pipe| collect(pipe, limit));
        Self {
            receiver,
            result: None,
        }
    }

    /// Whether the reader stopped because of its limit or a failure.
    fn failed(&mut self) -> bool {
        if self.result.is_none() {
            self.result = self.receiver.try_recv().ok();
        }
        matches!(self.result, Some(Err(_)))
    }

    /// Waits a bounded time for the content.
    fn finish(self) -> Result<Vec<u8>, String> {
        let result = match self.result {
            Some(result) => Ok(result),
            None => self.receiver.recv_timeout(DRAIN),
        };
        result
            .map_err(|_| "a stream stayed open after the command ended".to_owned())?
            .or_else(|error| match error.kind() {
                io::ErrorKind::FileTooLarge => Ok(Vec::new()),
                _ => Err(format!("cannot read the command: {error}")),
            })
    }
}

/// Polls until the child ends or breaks a limit.
fn watch(child: &mut Child, streams: &mut [Stream; 2], deadline: Duration) -> io::Result<End> {
    let started = Instant::now();
    loop {
        if streams.iter_mut().any(|stream| stream.failed()) {
            return Ok(End::Flood);
        }
        if let Some(status) = child.try_wait()? {
            return Ok(End::Exited(status.code()));
        }
        if started.elapsed() >= deadline {
            return Ok(End::Deadline);
        }
        thread::sleep(POLL);
    }
}

/// Starts a command and feeds its input in another thread.
fn spawn(command: &mut Command, input: Vec<u8>) -> Result<Child, String> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot start the container engine: {error}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        thread::spawn(move || stdin.write_all(&input));
    }
    Ok(child)
}

/// Runs `command` within `bounds` and calls `stop` once it ended or was given up.
///
/// # Errors
///
/// Returns a message when the command cannot start, `stop` fails or the streams do not close.
pub fn run(
    command: &mut Command,
    input: Vec<u8>,
    bounds: &Bounds,
    stop: impl FnOnce() -> Result<(), String>,
) -> Result<Finished, String> {
    let mut child = spawn(command, input)?;
    let mut streams = [
        Stream::open(child.stdout.take(), bounds.output),
        Stream::open(child.stderr.take(), bounds.diagnostics),
    ];
    let end = watch(&mut child, &mut streams, bounds.deadline);
    if !matches!(end, Ok(End::Exited(_))) {
        let _ = child.kill();
        let _ = child.wait();
    }
    stop()?;
    let end = end.map_err(|error| format!("cannot observe the command: {error}"))?;
    let [output, diagnostics] = streams.map(Stream::finish);
    Ok(Finished {
        end,
        output: output?,
        diagnostics: diagnostics?,
    })
}
