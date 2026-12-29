"""Run a command as one arm of a paired comparison, with load and provenance records.

Objective:
- Measure any executable that reports its completed work as JSON, in particular a native RKO
  problem package, without linking or importing it.

Technical approach:
- `{seed}` in the argument list is replaced by the seed of the pair.
- Wall time is taken around the child process; host load is sampled while it runs, and the CPU
  time of the child is subtracted to estimate the CPUs used by everything else.
- Work is `evaluations.total` of the JSON document the child writes to standard output, the
  format of the `solve` command of a native package.

Flow (pseudocode):
1. Substitute the seed.
2. Run the child under the load sampler and read its resource usage.
3. Parse the work and stop reasons and return one run record.

Important criteria:
- A failing command or a document without a work count raises; it is never recorded as zero.
- Records hold no host name or user name.

Inputs/Outputs:
- Input: an argument list and a seed.
- Output: a run record for `summarize_pairs`, and provenance mappings for the report.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import time
from benchmarks.measurement.load import LoadSampler
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ArmError(RuntimeError):
    """Raised when a command fails or does not report its work."""


@dataclass(frozen=True, slots=True)
class CommandArm:
    """One arm of a comparison: a command line that reports its work.

    Attributes:
        argv (tuple[str, ...]): Executable and arguments; `{seed}` is replaced in each argument.
        interval (float): Seconds between load readings.
    """

    argv: tuple[str, ...]
    interval: float = 0.25

    def run(self, seed: int) -> dict[str, Any]:
        """Run the command once.

        Args:
            seed (int): Seed of the pair.

        Returns:
            dict[str, Any]: Elapsed and child CPU seconds, evaluations, stop reasons, one-minute
                load before and after, the sampled load and the estimated external CPUs.

        Raises:
            ArmError: If the command fails or its output has no `evaluations.total`.
        """
        command = [argument.replace("{seed}", str(seed)) for argument in self.argv]
        load_before = os.getloadavg()[0]
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with LoadSampler(self.interval) as sampler:
            start = time.perf_counter()
            done = subprocess.run(command, capture_output=True, text=True, check=False)
            elapsed = time.perf_counter() - start
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_seconds = (
            usage.ru_utime + usage.ru_stime - usage_before.ru_utime - usage_before.ru_stime
        )
        if done.returncode != 0:
            raise ArmError(f"command exited {done.returncode}: {done.stderr.strip()}")
        try:
            document = json.loads(done.stdout)
            evaluations = document["evaluations"]["total"]
        except (ValueError, KeyError, TypeError) as error:
            raise ArmError("command output has no evaluations.total") from error
        load = sampler.summary()
        busy = load["busy_mean"]
        return {
            "seed": seed,
            "elapsed": elapsed,
            "cpu_seconds": cpu_seconds,
            "evaluations": evaluations,
            "stop_reasons": [search["stop_reason"] for search in document.get("searches", [])],
            "load_before": load_before,
            "load_after": os.getloadavg()[0],
            "load": load,
            "external_cpus": None if busy is None else busy * load["cpus"] - cpu_seconds / elapsed,
        }

    def provenance(self) -> dict[str, Any]:
        """Identify the command and the executable it runs.

        Returns:
            dict[str, Any]: Argument list and SHA-256 of the executable.

        Raises:
            ArmError: If the executable cannot be found.
        """
        executable = shutil.which(self.argv[0])
        if executable is None:
            raise ArmError(f"executable not found: {self.argv[0]}")
        digest = hashlib.sha256(Path(executable).read_bytes()).hexdigest()
        return {"argv": list(self.argv), "executable_sha256": digest}


def host_provenance() -> dict[str, Any]:
    """Describe the measuring host and the source revision, without identifying the user.

    Returns:
        dict[str, Any]: Kernel, architecture, CPU counts, total memory, git commit and whether
            tracked files differ from it.
    """
    memory = Path("/proc/meminfo").read_text(encoding="ascii").split()
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": len(os.sched_getaffinity(0)),
        "memory_total_kib": int(memory[memory.index("MemTotal:") + 1]),
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }


def _git(*arguments: str) -> str | None:
    """Run a git query in the repository of this file.

    Args:
        *arguments (str): Git arguments.

    Returns:
        str | None: Stripped output, or None when git cannot answer.
    """
    done = subprocess.run(
        ["git", "-C", str(Path(__file__).parent), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else None
