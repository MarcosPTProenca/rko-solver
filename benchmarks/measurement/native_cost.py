"""End-to-end, process and start-up costs of the native problem packages (issue 105).

Objective:
- Record what a user pays for the native workflow: cold build, start-up, parse and validation,
  whole `solve` and `verify` invocations, evaluation throughput and peak memory.

Technical approach:
- Build each example package into an empty target directory, then launch the built executables
  as separate processes under GNU `time`, which reports the peak resident set of the child.
- Keep every observation as one JSON line with the host, revision, seed, budget and load.
- Probe the CPU busy share before each observation, while this script is idle, and label the
  row contaminated when other work is using the host.
- Make no comparison: the fixed and adaptive arms are recorded, not judged.

Flow (pseudocode):
1. Record the host, toolchain, source revision and settings.
2. Fetch dependencies, then time the cold release builds and sample their process trees.
3. Generate the large instance and time start-up, `validate`, `solve` and `verify` per seed.
4. Run fixed and adaptive `solve` in alternating order under the same wall-clock limit.
5. Probe the process tree of one `solve`, write the rows and print the medians.

Important criteria:
- Fixed-work runs are bounded by the evaluation limit; every row keeps each stop reason.
- The two-thread fixed-work witness of each seed is replayed by `verify`; a failed command
  aborts the measurement.
- Rows never contain the host name, user name or absolute paths.

Inputs/Outputs:
- Input: a repository checkout with Cargo, Git and GNU `time`, on Linux.
- Output: a JSON Lines file and a table of medians on standard output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from benchmarks.measurement.paired import busy_fraction
from benchmarks.measurement.paired import interleaved_order
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GNU_TIME = "/usr/bin/time"
PACKAGES = {"knapsack": "rko-knapsack", "tsp": "rko-tsp"}
LARGE_CITIES = 1000
LARGE_SEED = 105
ARMS = {"A": "fixed", "B": "adaptive"}
PROBE_SECONDS = 0.5
Row = dict[str, Any]


@dataclass(frozen=True)
class Settings:
    """Budgets and limits of one measurement.

    Attributes:
        seeds (int): Seeds per instance, starting at zero.
        builds (int): Cold builds per package.
        evaluations (int): Evaluation limit of each search in fixed-work runs.
        seconds (float): Wall-clock limit of the real-clock fixed and adaptive runs.
        jobs (int): Cargo build jobs.
        busy_limit (float): Busy share of the host above which a row is contaminated.
    """

    seeds: int = 10
    builds: int = 3
    evaluations: int = 20000
    seconds: float = 1.0
    jobs: int = 2
    busy_limit: float = 0.05


def large_instance(cities: int, seed: int) -> str:
    """Return a deterministic TSPLIB `EUC_2D` document with uniform random cities.

    Args:
        cities (int): Number of cities.
        seed (int): Seed of the coordinate generator.

    Returns:
        str: The instance document accepted by the TSP package.
    """
    rng = random.Random(seed)
    header = [
        f"NAME : uniform{cities}",
        "TYPE : TSP",
        f"DIMENSION : {cities}",
        "EDGE_WEIGHT_TYPE : EUC_2D",
        "NODE_COORD_SECTION",
    ]
    nodes = [
        f"{city} {rng.randrange(100000)} {rng.randrange(100000)}" for city in range(1, cities + 1)
    ]
    return "\n".join([*header, *nodes, "EOF", ""])


def tree_usage(root: int) -> tuple[int, int]:
    """Return the resident kibibytes and process count of the descendants of a process.

    Args:
        root (int): Process whose descendants are summed; the process itself is excluded.

    Returns:
        tuple[int, int]: Summed resident set in KiB and number of live descendants.
    """
    parents: dict[int, int] = {}
    resident: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        parents[int(entry.name)] = int(fields["PPid"])
        resident[int(entry.name)] = int(fields.get("VmRSS", "0 kB").split()[0])
    members = {root}
    grown = True
    while grown:
        children = {pid for pid, parent in parents.items() if parent in members} - members
        grown = bool(children)
        members |= children
    members.discard(root)
    return sum(resident[pid] for pid in members), len(members)


def medians(rows: list[Row]) -> list[tuple[str, int, float, float, float]]:
    """Summarize the wall seconds of the rows per phase, instance and variant.

    Args:
        rows (list[Row]): Measurement rows; rows without `wall_seconds` are skipped.

    Returns:
        list[tuple[str, int, float, float, float]]: Label, count, median, minimum and maximum.
    """
    groups: dict[str, list[float]] = {}
    for row in rows:
        if "wall_seconds" not in row:
            continue
        names = (row["phase"], row.get("instance", row.get("package")), row.get("variant"))
        groups.setdefault(" ".join(str(name) for name in names if name), []).append(
            row["wall_seconds"]
        )
    return [
        (label, len(values), statistics.median(values), min(values), max(values))
        for label, values in groups.items()
    ]


class NativeCost:
    """Run the measurement and collect its rows.

    Attributes:
        settings (Settings): Budgets and limits of the measurement.
        work (Path): Temporary directory holding targets, instances and solutions.
        rows (list[Row]): Observations in execution order.
    """

    def __init__(self, settings: Settings, work: Path) -> None:
        """Prepare an empty measurement.

        Args:
            settings (Settings): Budgets and limits of the measurement.
            work (Path): Existing empty scratch directory.
        """
        self.settings = settings
        self.work = work
        self.rows: list[Row] = []

    def run(self) -> list[Row]:
        """Measure every phase and return the rows.

        Returns:
            list[Row]: The host record followed by the observations.

        Raises:
            RuntimeError: If a measured command fails.
        """
        self.rows.append(self._host())
        self._build()
        instances = self._instances()
        for seed in range(self.settings.seeds):
            for name, (family, instance) in instances.items():
                self._invocations(seed, name, family, instance)
        for name, (family, instance) in instances.items():
            self._real_clock(name, family, instance)
            self._process_tree(name, family, instance)
        return self.rows

    def _host(self) -> Row:
        """Describe the host, toolchain, sources and settings without identifying the user.

        Returns:
            Row: The first record of the file.
        """
        cpu = Path("/proc/cpuinfo").read_text()
        memory = Path("/proc/meminfo").read_text()
        return {
            "phase": "host",
            "issue": 105,
            "revision": self._output(["git", "rev-parse", "HEAD"]),
            "dirty": bool(self._output(["git", "status", "--porcelain", "--untracked-files=no"])),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cpu": cpu.split("model name", 1)[1].split("\n", 1)[0].strip(" \t:"),
            "cpus": len(os.sched_getaffinity(0)),
            "memory_kib": int(memory.split("MemTotal:", 1)[1].split()[0]),
            "kernel": platform.release(),
            "rustc": self._output(["rustc", "-V"]),
            "cargo": self._output(["cargo", "-V"]),
            "settings": vars(self.settings),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def _output(self, command: list[str]) -> str:
        """Run a helper command in the repository and return its trimmed output.

        Args:
            command (list[str]): Program and arguments.

        Returns:
            str: Standard output without surrounding whitespace.
        """
        done = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    def _load(self) -> Row:
        """Probe the host while this script sleeps.

        Returns:
            Row: One-minute load, busy share of the probe and the contamination label.
        """
        before = Path("/proc/stat").read_text()
        time.sleep(PROBE_SECONDS)
        busy = busy_fraction(before, Path("/proc/stat").read_text())
        return {
            "load1": os.getloadavg()[0],
            "busy_before": round(busy, 4),
            "contaminated": busy > self.settings.busy_limit,
        }

    def _timed(
        self, command: list[str], environment: dict[str, str] | None = None, sample: bool = False
    ) -> tuple[Row, str]:
        """Launch one command under GNU time and measure launch to exit.

        Args:
            command (list[str]): Program and arguments.
            environment (dict[str, str] | None): Replacement environment, if any.
            sample (bool): Poll the process tree for its summed resident set.

        Returns:
            tuple[Row, str]: Load, wall seconds and memory facts; and standard output.

        Raises:
            RuntimeError: If the command exits with a failure status.
        """
        row = self._load()
        peak = self.work / "peak"
        output = self.work / "stdout"
        errors = self.work / "stderr"
        tree, processes = 0, 0
        with output.open("w") as stdout, errors.open("w") as stderr:
            started = time.perf_counter()
            child = subprocess.Popen(
                [GNU_TIME, "-f", "%M", "-o", str(peak), *command],
                stdout=stdout,
                stderr=stderr,
                env=environment,
                cwd=self.work,
            )
            while sample and child.poll() is None:
                resident, count = tree_usage(child.pid)
                tree, processes = max(tree, resident), max(processes, count)
                time.sleep(0.02)
            status = child.wait()
            row["wall_seconds"] = round(time.perf_counter() - started, 6)
        if status != 0:
            name = Path(command[0]).name
            raise RuntimeError(f"{name} failed with {status}: {errors.read_text()[-2000:]}")
        row["peak_rss_kib"] = int(peak.read_text().split()[-1])
        if sample:
            row["peak_tree_rss_kib"] = tree
            row["peak_tree_processes"] = processes
        return row, output.read_text()

    def _manifest(self, family: str) -> str:
        """Return the manifest path of an example package.

        Args:
            family (str): Problem family.

        Returns:
            str: Path of its `Cargo.toml`.
        """
        return str(ROOT / "examples" / f"native-{family}" / "Cargo.toml")

    def _binary(self, family: str) -> str:
        """Return the executable of the last cold build of a package.

        Args:
            family (str): Problem family.

        Returns:
            str: Path of the release executable.
        """
        last = self.work / f"target-{family}-{self.settings.builds - 1}"
        return str(last / "release" / PACKAGES[family])

    def _build(self) -> None:
        """Time cold release builds with dependencies already downloaded."""
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in ("RUSTC_WRAPPER", "RUSTFLAGS", "CARGO_TARGET_DIR")
        }
        environment["CARGO_BUILD_JOBS"] = str(self.settings.jobs)
        for family in PACKAGES:
            manifest = self._manifest(family)
            self._output(["cargo", "fetch", "--locked", "--manifest-path", manifest])
        for repeat in range(self.settings.builds):
            for family in PACKAGES:
                environment["CARGO_TARGET_DIR"] = str(self.work / f"target-{family}-{repeat}")
                row, _ = self._timed(
                    ["cargo", "build", "--release", "--locked", "--offline", "--manifest-path"]
                    + [self._manifest(family)],
                    environment,
                    sample=True,
                )
                self.rows.append({"phase": "cold_build", "package": family, **row})

    def _instances(self) -> dict[str, tuple[str, Path]]:
        """Copy the example instances and generate the large one.

        Returns:
            dict[str, tuple[str, Path]]: Instance name to family and file.
        """
        sources = {
            "knapsack-medium": ("knapsack", "medium.json"),
            "tsp-grid36": ("tsp", "grid36.tsp"),
        }
        instances: dict[str, tuple[str, Path]] = {}
        for name, (family, file) in sources.items():
            source = ROOT / "examples" / f"native-{family}" / "instances" / file
            instances[name] = (family, Path(shutil.copy(source, self.work / file)))
        large = self.work / f"uniform{LARGE_CITIES}.tsp"
        large.write_text(large_instance(LARGE_CITIES, LARGE_SEED))
        instances[f"tsp-uniform{LARGE_CITIES}"] = ("tsp", large)
        for name, (_, path) in instances.items():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.rows.append({"phase": "instance", "instance": name, "sha256": digest})
        return instances

    def _solve(
        self, family: str, instance: Path, extra: list[str], sample: bool = False
    ) -> tuple[Row, str]:
        """Run one `solve` and lift the telemetry the executable reports.

        Args:
            family (str): Problem family.
            instance (Path): Instance file.
            extra (list[str]): Seed, budget and thread flags.
            sample (bool): Poll the process tree.

        Returns:
            tuple[Row, str]: The measured row and the solve document.
        """
        command = [self._binary(family), "solve", "--instance", str(instance), *extra]
        row, text = self._timed(command, sample=sample)
        document = json.loads(text)
        row.update(document["timings"])
        row["evaluations"] = document["evaluations"]["total"]
        row["initialization_evaluations"] = document["evaluations"]["initialization"]
        row["searches"] = document["searches"]
        row["workers"] = document["configuration"]["workers"]
        row["objective"] = document["objective"]["value"]
        row["status"] = document["status"]
        row["core_revision"] = document["core"]["git_revision"]
        row["evaluations_per_second"] = round(row["evaluations"] / row["solve_seconds"], 1)
        return row, text

    def _invocations(self, seed: int, name: str, family: str, instance: Path) -> None:
        """Time start-up, `validate`, fixed-work `solve` and `verify` for one seed.

        Args:
            seed (int): Seed of the search streams.
            name (str): Instance name.
            family (str): Problem family.
            instance (Path): Instance file.
        """
        binary = self._binary(family)
        shared = {"instance": name, "seed": seed}
        row, _ = self._timed([binary, "--help"])
        self.rows.append({"phase": "startup", **shared, **row})
        row, _ = self._timed([binary, "validate", "--instance", str(instance)])
        self.rows.append({"phase": "validate", **shared, **row})
        for threads in (1, 2):
            flags = ["--seed", str(seed), "--threads", str(threads)]
            flags += ["--max-evaluations", str(self.settings.evaluations), "--time-limit", "600"]
            row, text = self._solve(family, instance, flags)
            variant = f"threads{threads}"
            self.rows.append(
                {"phase": "solve_fixed_work", **shared, "variant": variant, "flags": flags, **row}
            )
        solution = self.work / "solution.json"
        solution.write_text(text)
        command = [binary, "verify", "--instance", str(instance), "--solution", str(solution)]
        row, _ = self._timed(command)
        self.rows.append({"phase": "verify", **shared, **row})

    def _real_clock(self, name: str, family: str, instance: Path) -> None:
        """Record fixed and adaptive runs under one wall-clock limit in alternating order.

        Args:
            name (str): Instance name.
            family (str): Problem family.
            instance (Path): Instance file.
        """
        for arm, seed in interleaved_order(self.settings.seeds):
            flags = ["--seed", str(seed), "--threads", "2", "--adaptation", ARMS[arm]]
            flags += ["--time-limit", str(self.settings.seconds)]
            row, _ = self._solve(family, instance, flags)
            shared = {"instance": name, "seed": seed, "variant": ARMS[arm], "flags": flags}
            self.rows.append({"phase": "solve_real_clock", **shared, **row})

    def _process_tree(self, name: str, family: str, instance: Path) -> None:
        """Sample the process tree of one `solve`; its timing is not a throughput row.

        Args:
            name (str): Instance name.
            family (str): Problem family.
            instance (Path): Instance file.
        """
        flags = ["--seed", "0", "--threads", "2", "--time-limit", str(self.settings.seconds)]
        row, _ = self._solve(family, instance, flags, sample=True)
        self.rows.append({"phase": "process_tree", "instance": name, "flags": flags, **row})


def main() -> None:
    """Parse the budgets, measure, write the rows and print the medians.

    Raises:
        SystemExit: If GNU time is missing or the arguments are invalid.
    """
    defaults = Settings()
    parser = argparse.ArgumentParser(description="Measure native end-to-end costs.")
    parser.add_argument("--output", type=Path, required=True)
    for name, value in vars(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    arguments = vars(parser.parse_args())
    output: Path = arguments.pop("output")
    if not Path(GNU_TIME).exists():
        raise SystemExit(f"{GNU_TIME} (GNU time) is required")
    with tempfile.TemporaryDirectory(prefix="rko-native-cost-") as work:
        rows = NativeCost(Settings(**arguments), Path(work)).run()
    output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    measured = [row for row in rows if "contaminated" in row]
    dirty = sum(row["contaminated"] for row in measured)
    print(f"rows {len(measured)}, contaminated {dirty}")
    print("phase instance variant | n | median s | min s | max s")
    for label, count, median, low, high in medians(rows):
        print(f"{label} | {count} | {median:.4f} | {low:.4f} | {high:.4f}")


if __name__ == "__main__":
    main()
