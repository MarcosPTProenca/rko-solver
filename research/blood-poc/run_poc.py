"""Isolated runner for the Blood vs Rust PoC (#370).

Objective:
- Build pinned Rust and Blood release executables, verify deterministic correctness
  and cross-arm parity, run paired interleaved timings, and compute statistical summaries.

Technical approach:
- Copy sources into a temporary build area inside the container so `/src` stays read-only.
- Verify unit tests, cosine edge-case tolerances, TSP permutation/length witnesses,
  exact tie-breaking, and cross-arm checksum equality before starting any timed loop.
- Run paired interleaved rounds wrapped in `/usr/bin/time -v` with `/proc/stat` and
  `/proc/loadavg` readings, matching the `benchmarks/measurement/paired.py` methodology.

Flow (pseudocode):
1. Collect toolchain, OS, and CPU metadata.
2. Build `rust_baseline`, `rust_checked`, `rust_tuned`, and `blood_matched`.
3. Run unit tests and full cross-arm correctness/parity checks; abort on any failure.
4. Run warmup + paired interleaved timing across every workload in `protocol.json`.
5. Compute paired geometric-mean throughput ratios, 95% bootstrap CIs, sign-test p-values,
   and RSS ratios; emit `raw_measurements.json` and `summary.json`.

Important criteria:
- Any correctness, parity, equal-work, or hot-path allocation failure aborts immediately.
- All statistical comparisons use paired observations from the same interleaved round.

Inputs/Outputs:
- Input: `--src-dir`, `--fixtures-dir`, `--out-dir`.
- Output: `raw_measurements.json` and `summary.json` in `--out-dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

KERNEL_IDLE_FIELDS = (3, 4)
RESULT_RE = re.compile(r"RESULT elapsed_ns=(\d+) evals=(\d+) checksum=([^\s]+) heap_allocs=(\d+)")
TIME_USER_RE = re.compile(r"User time \(seconds\):\s*([0-9.]+)")
TIME_SYS_RE = re.compile(r"System time \(seconds\):\s*([0-9.]+)")
TIME_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def read_proc_stat() -> str:
    """Read `/proc/stat` text for CPU busy fraction calculation.

    Returns:
        str: Full contents of `/proc/stat`.
    """
    return Path("/proc/stat").read_text(encoding="utf-8")


def read_load1() -> float:
    """Read the current 1-minute load average from `/proc/loadavg`.

    Returns:
        float: One-minute load average.
    """
    text = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    return float(text.split()[0])


def busy_fraction(before: str, after: str) -> float:
    """Compute aggregate CPU busy fraction between two `/proc/stat` snapshots.

    Args:
        before (str): `/proc/stat` before execution.
        after (str): `/proc/stat` after execution.

    Returns:
        float: Busy fraction in `[0, 1]`, or NaN if counters did not advance.
    """
    first = [int(v) for v in before.splitlines()[0].split()[1:]]
    last = [int(v) for v in after.splitlines()[0].split()[1:]]
    delta = [b - a for a, b in zip(first, last, strict=True)]
    total = sum(delta)
    if total <= 0:
        return math.nan
    idle = sum(delta[idx] for idx in KERNEL_IDLE_FIELDS)
    return (total - idle) / total


def sign_test_p(wins: int, losses: int) -> float:
    """Return the exact two-sided binomial sign-test p-value.

    Args:
        wins (int): Pairs where the candidate arm beat the reference arm.
        losses (int): Pairs where the reference arm beat the candidate arm.

    Returns:
        float: Two-sided exact sign-test p-value capped at 1.0.
    """
    trials = wins + losses
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, k) for k in range(min(wins, losses) + 1)) / (2**trials)
    return min(1.0, 2.0 * tail)


def bootstrap_ratio_ci(
    ratios: list[float],
    rng: random.Random,
    samples: int = 5000,
) -> tuple[float, float, float]:
    """Compute geometric mean and 95% bootstrap interval over paired ratios.

    Args:
        ratios (list[float]): Positive paired ratios.
        rng (random.Random): Deterministic random generator.
        samples (int): Number of bootstrap resamples.

    Returns:
        tuple[float, float, float]: Geometric mean, 2.5th percentile, 97.5th percentile.
    """
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    means = [statistics.fmean(logs[rng.randrange(n)] for _ in range(n)) for _ in range(samples)]
    means.sort()
    center = math.exp(statistics.fmean(logs))
    return center, math.exp(means[int(0.025 * samples)]), math.exp(means[int(0.975 * samples)])


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one subprocess and raise on non-zero exit.

    Args:
        cmd (list[str]): Command argv.
        cwd (Path | None): Optional working directory.
        env (dict[str, str] | None): Optional environment overrides.

    Returns:
        subprocess.CompletedProcess[str]: Completed process output.

    Raises:
        RuntimeError: If the command exits with a non-zero return code.
    """
    merged = dict(os.environ)
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, cwd=cwd, env=merged, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def collect_environment() -> dict[str, Any]:
    """Collect compiler, OS, and hardware metadata inside the container.

    Returns:
        dict[str, Any]: Environment metadata dictionary.
    """
    rustc = run_cmd(["rustc", "--version"]).stdout.strip()
    cargo = run_cmd(["cargo", "--version"]).stdout.strip()
    clang = run_cmd(["clang", "--version"]).stdout.splitlines()[0].strip()
    blood = run_cmd(["blood", "--version"]).stdout.strip()
    cpu_model = "unknown"
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "rustc": rustc,
        "cargo": cargo,
        "clang": clang,
        "blood": blood,
    }


def build_arms(
    src_dir: Path, build_dir: Path
) -> tuple[dict[str, tuple[Path, str]], dict[str, Any]]:
    """Build all Rust and Blood release executables and record build metrics.

    Args:
        src_dir (Path): Read-only directory containing `rust/` and `blood/`.
        build_dir (Path): Writable temporary build directory.

    Returns:
        tuple[dict[str, tuple[Path, str]], dict[str, Any]]: Mapping of arm name to
            `(binary_path, variant_arg)` and build telemetry dictionary.
    """
    rust_src = build_dir / "rust"
    blood_src = build_dir / "blood"
    shutil.copytree(src_dir / "rust", rust_src)
    shutil.copytree(src_dir / "blood", blood_src)
    t0 = time.perf_counter()
    run_cmd(
        ["cargo", "build", "--release", "--target-dir", str(build_dir / "target_base")],
        cwd=rust_src,
        env={"RUSTFLAGS": "-C target-cpu=x86-64-v3"},
    )
    rust_base_build_s = time.perf_counter() - t0
    rust_base_bin = build_dir / "target_base" / "release" / "rko-blood-poc-rust"
    t1 = time.perf_counter()
    run_cmd(
        ["cargo", "build", "--release", "--target-dir", str(build_dir / "target_checked")],
        cwd=rust_src,
        env={"RUSTFLAGS": "-C target-cpu=x86-64-v3 -C overflow-checks=yes"},
    )
    rust_checked_build_s = time.perf_counter() - t1
    rust_checked_bin = build_dir / "target_checked" / "release" / "rko-blood-poc-rust"
    t2 = time.perf_counter()
    run_cmd(["blood", "check"], cwd=blood_src)
    blood_check_s = time.perf_counter() - t2
    blood_bin = build_dir / "rko-blood-poc-blood"
    t3 = time.perf_counter()
    run_cmd(
        ["blood", "build", "--release", "--opt", "3", "--lto", "full", "-o", str(blood_bin)],
        cwd=blood_src,
        env={"BLOOD_CPU": "x86-64-v3"},
    )
    blood_build_s = time.perf_counter() - t3
    run_cmd(
        ["cargo", "test", "--release", "--target-dir", str(build_dir / "target_base")], cwd=rust_src
    )
    run_cmd(["blood", "test", "--release"], cwd=blood_src)
    arms = {
        "rust_baseline": (rust_base_bin, "baseline"),
        "rust_checked": (rust_checked_bin, "baseline"),
        "blood_matched": (blood_bin, "matched"),
        "rust_tuned": (rust_base_bin, "tuned"),
    }
    build_info = {
        "rust_baseline_build_s": round(rust_base_build_s, 3),
        "rust_checked_build_s": round(rust_checked_build_s, 3),
        "blood_check_s": round(blood_check_s, 3),
        "blood_release_build_s": round(blood_build_s, 3),
        "rust_baseline_bytes": rust_base_bin.stat().st_size,
        "rust_checked_bytes": rust_checked_bin.stat().st_size,
        "blood_matched_bytes": blood_bin.stat().st_size,
    }
    return arms, build_info


def independent_tour_length(coords: list[list[float]], tour: list[int]) -> int:
    """Independently verify a TSP tour permutation and recompute its closed EUC_2D length.

    Args:
        coords (list[list[float]]): City `(x, y)` coordinates indexed `0..n-1`.
        tour (list[int]): Claimed permutation of city indices.

    Returns:
        int: Recomputed exact TSPLIB EUC_2D closed tour length.

    Raises:
        ValueError: If `tour` is not a valid permutation of `0..n-1`.
    """
    n = len(coords)
    if len(tour) != n or sorted(tour) != list(range(n)):
        raise ValueError(f"Invalid TSP permutation of length {len(tour)} for n={n}")
    total = 0
    prev = tour[-1]
    for city in tour:
        dx = coords[prev][0] - coords[city][0]
        dy = coords[prev][1] - coords[city][1]
        total += int(math.sqrt(dx * dx + dy * dy) + 0.5)
        prev = city
    return total


def verify_all_arms(
    arms: dict[str, tuple[Path, str]],
    fixtures_dir: Path,
    manifest: dict[str, Any],
    max_abs_err: float,
) -> dict[str, Any]:
    """Verify cosine edge cases and TSP decoding/objective parity across all arms.

    Args:
        arms (dict[str, tuple[Path, str]]): Arm binary and variant mapping.
        fixtures_dir (Path): Shared fixtures directory.
        manifest (dict[str, Any]): Loaded `manifest.json`.
        max_abs_err (float): Maximum allowed absolute error for cosine similarity.

    Returns:
        dict[str, Any]: Structured verification summary.

    Raises:
        ValueError: If any correctness or cross-arm parity check fails.
    """
    expected_edge = json.loads(
        (fixtures_dir / "cosine_edge_expected.json").read_text(encoding="utf-8")
    )
    edge_bin = fixtures_dir / "cosine_edge.bin"
    cosine_max_err = 0.0
    for arm_name, (binary, variant) in arms.items():
        proc = run_cmd([str(binary), "verify_cosine_edge", str(edge_bin), "1", variant])
        values = [float(line.strip()) for line in proc.stdout.strip().splitlines()]
        if len(values) != len(expected_edge):
            raise ValueError(
                f"{arm_name}: expected {len(expected_edge)} edge values, got {len(values)}"
            )
        for idx, (got, exp) in enumerate(zip(values, expected_edge, strict=True)):
            err = abs(got - exp)
            cosine_max_err = max(cosine_max_err, err)
            if not math.isfinite(got) or err > max_abs_err:
                raise ValueError(f"{arm_name} edge[{idx}]: got {got}, expected {exp} (err={err})")
    tsp_checks: dict[str, Any] = {}
    for item in manifest["tsp"]:
        bin_path = fixtures_dir / item["bin"]
        coords_meta = json.loads((fixtures_dir / item["coords"]).read_text(encoding="utf-8"))
        coords = coords_meta["coords"]
        n = len(coords)
        reference_output: str | None = None
        for arm_name, (binary, variant) in arms.items():
            proc = run_cmd([str(binary), "verify_tsp", str(bin_path), "1", variant])
            text = proc.stdout.strip()
            if reference_output is None:
                reference_output = text
                lines = text.splitlines()
                for idx, line in enumerate(lines[:-1]):
                    len_str, tour_str = line.split(" ", 1)
                    claimed_len = int(len_str)
                    tour = [int(v) for v in tour_str.split(",")]
                    recomputed = independent_tour_length(coords, tour)
                    if claimed_len != recomputed:
                        raise ValueError(
                            f"{item['name']} key_set {idx}: "
                            f"claimed {claimed_len}, recomputed {recomputed}"
                        )
                    if idx == 0 and tour != list(range(n)):
                        raise ValueError(f"{item['name']}: equal-key tie-breaking failed")
                    if idx == 1 and tour != list(range(n - 1, -1, -1)):
                        raise ValueError(f"{item['name']}: reverse-key decoding failed")
            elif text != reference_output:
                raise ValueError(f"TSP parity mismatch on {item['name']} for arm {arm_name}")
        tsp_checks[item["name"]] = {"cities": n, "key_sets": item["key_sets"], "parity": "exact"}
    return {
        "cosine_edge_pairs": len(expected_edge),
        "cosine_edge_max_abs_err": cosine_max_err,
        "tsp_instances": tsp_checks,
        "unit_tests": "passed",
    }


def run_timed_once(
    binary: Path,
    mode: str,
    fixture: Path,
    repeats: int,
    variant: str,
) -> dict[str, Any]:
    """Execute one timed invocation wrapped in `/usr/bin/time -v` with host load readings.

    Args:
        binary (Path): Native executable path.
        mode (str): Benchmark mode (`bench_cosine`, `bench_tsp_decode`, `bench_tsp_eval`).
        fixture (Path): Shared binary fixture path.
        repeats (int): Number of repetitions inside the binary.
        variant (str): Arm variant argument.

    Returns:
        dict[str, Any]: Parsed timing, CPU, RSS, checksum, allocation, and load metrics.

    Raises:
        RuntimeError: If output parsing fails or hot-path allocations are non-zero.
    """
    load_before = read_load1()
    stat_before = read_proc_stat()
    wall_start = time.perf_counter()
    proc = run_cmd(["/usr/bin/time", "-v", str(binary), mode, str(fixture), str(repeats), variant])
    wall_s = time.perf_counter() - wall_start
    stat_after = read_proc_stat()
    load_after = read_load1()
    match = RESULT_RE.search(proc.stdout)
    if not match:
        raise RuntimeError(f"Missing RESULT line from {binary}: {proc.stdout}")
    elapsed_ns = int(match.group(1))
    evals = int(match.group(2))
    checksum = match.group(3)
    heap_allocs = int(match.group(4))
    if heap_allocs != 0:
        raise RuntimeError(f"Hot-path heap_allocs={heap_allocs} for {binary} {mode}")
    user_m = TIME_USER_RE.search(proc.stderr)
    sys_m = TIME_SYS_RE.search(proc.stderr)
    rss_m = TIME_RSS_RE.search(proc.stderr)
    elapsed_s = elapsed_ns / 1e9
    return {
        "elapsed_ns": elapsed_ns,
        "elapsed_s": elapsed_s,
        "wall_s": wall_s,
        "user_s": float(user_m.group(1)) if user_m else math.nan,
        "sys_s": float(sys_m.group(1)) if sys_m else math.nan,
        "peak_rss_kb": int(rss_m.group(1)) if rss_m else 0,
        "evals": evals,
        "throughput_ops_s": evals / elapsed_s if elapsed_s > 0 else math.nan,
        "checksum": checksum,
        "heap_allocs": heap_allocs,
        "load_before": load_before,
        "load_after": load_after,
        "cpu_busy": busy_fraction(stat_before, stat_after),
    }


def compare_pair(
    rounds: list[dict[str, dict[str, Any]]],
    candidate: str,
    reference: str,
    rng: random.Random,
    samples: int,
) -> dict[str, Any]:
    """Compute paired throughput ratio, 95% CI, sign-test p-value, and RSS ratio.

    Args:
        rounds (list[dict[str, dict[str, Any]]]): Paired round records keyed by arm name.
        candidate (str): Candidate arm (ratio > 1.0 means candidate is faster).
        reference (str): Reference arm.
        rng (random.Random): Deterministic bootstrap RNG.
        samples (int): Bootstrap sample count.

    Returns:
        dict[str, Any]: Paired comparison summary.
    """
    speed_ratios = [r[reference]["elapsed_ns"] / r[candidate]["elapsed_ns"] for r in rounds]
    gmean, lo, hi = bootstrap_ratio_ci(speed_ratios, rng, samples=samples)
    wins = sum(1 for r in rounds if r[candidate]["elapsed_ns"] < r[reference]["elapsed_ns"])
    losses = sum(1 for r in rounds if r[candidate]["elapsed_ns"] > r[reference]["elapsed_ns"])
    rss_cand = statistics.median(r[candidate]["peak_rss_kb"] for r in rounds)
    rss_ref = statistics.median(r[reference]["peak_rss_kb"] for r in rounds)
    return {
        "candidate": candidate,
        "reference": reference,
        "pairs": len(rounds),
        "throughput_ratio_gmean": gmean,
        "ci95": [lo, hi],
        "covers_1": lo <= 1.0 <= hi,
        "wins": wins,
        "losses": losses,
        "sign_p": sign_test_p(wins, losses),
        "equal_work": all(r[candidate]["evals"] == r[reference]["evals"] for r in rounds),
        "rss_median_kb_candidate": rss_cand,
        "rss_median_kb_reference": rss_ref,
        "rss_ratio": rss_cand / rss_ref if rss_ref > 0 else math.nan,
    }


def check_round_parity(mode: str, round_data: dict[str, dict[str, Any]]) -> None:
    """Verify equal work and checksum parity across all arms in one round.

    Args:
        mode (str): Benchmark mode.
        round_data (dict[str, dict[str, Any]]): Arm outputs for one round.

    Raises:
        ValueError: If evaluation counts or checksums diverge beyond tolerance.
    """
    eval_set = {arm["evals"] for arm in round_data.values()}
    if len(eval_set) != 1:
        raise ValueError(f"Unequal work in {mode}: {eval_set}")
    if mode == "bench_cosine":
        ref = float(round_data["rust_baseline"]["checksum"])
        for name, arm in round_data.items():
            val = float(arm["checksum"])
            rel = abs(val - ref) / max(1.0, abs(ref))
            if rel > 1e-11:
                raise ValueError(f"Cosine checksum drift for {name}: {val} vs {ref} (rel={rel})")
    else:
        ref_str = round_data["rust_baseline"]["checksum"]
        for name, arm in round_data.items():
            if arm["checksum"] != ref_str:
                raise ValueError(
                    f"TSP checksum mismatch for {name}: {arm['checksum']} vs {ref_str}"
                )


def build_workload_jobs(
    protocol: dict[str, Any],
    fixtures_dir: Path,
) -> list[dict[str, Any]]:
    """Expand `protocol.json` into the ordered list of benchmark jobs.

    Args:
        protocol (dict[str, Any]): Loaded `protocol.json`.
        fixtures_dir (Path): Shared fixtures directory.

    Returns:
        list[dict[str, Any]]: Ordered list of workload job specifications.
    """
    jobs: list[dict[str, Any]] = []
    for item in protocol["workloads"]["cosine"]:
        jobs.append(
            {
                "id": f"cosine:{item['name']}",
                "mode": "bench_cosine",
                "fixture": fixtures_dir / f"cosine_{item['name']}.bin",
                "repeats": int(item["repeats"]),
            }
        )
    for item in protocol["workloads"]["tsp"]:
        for suffix, mode in (("decode", "bench_tsp_decode"), ("eval", "bench_tsp_eval")):
            jobs.append(
                {
                    "id": f"tsp_{suffix}:{item['name']}",
                    "mode": mode,
                    "fixture": fixtures_dir / f"tsp_{item['name']}.bin",
                    "repeats": int(item["repeats"]),
                }
            )
    return jobs


def summarize_workload(
    rounds: list[dict[str, dict[str, Any]]],
    arm_names: list[str],
    rng: random.Random,
    samples: int,
) -> dict[str, Any]:
    """Produce per-arm dispersion metrics and pairwise comparisons for one workload.

    Args:
        rounds (list[dict[str, dict[str, Any]]]): Paired round records.
        arm_names (list[str]): Ordered arm names.
        rng (random.Random): Deterministic bootstrap RNG.
        samples (int): Bootstrap sample count.

    Returns:
        dict[str, Any]: Workload summary dictionary.
    """
    per_arm: dict[str, Any] = {}
    for arm in arm_names:
        ops = [r[arm]["throughput_ops_s"] for r in rounds]
        ms = [r[arm]["elapsed_ns"] / 1e6 for r in rounds]
        rss = [r[arm]["peak_rss_kb"] for r in rounds]
        per_arm[arm] = {
            "median_ms": statistics.median(ms),
            "stdev_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0,
            "median_ops_s": statistics.median(ops),
            "median_rss_kb": statistics.median(rss),
            "max_rss_kb": max(rss),
        }
    loads = [
        v
        for r in rounds
        for arm in arm_names
        for v in (r[arm]["load_before"], r[arm]["load_after"])
    ]
    comparisons = {
        "blood_vs_rust_baseline": compare_pair(
            rounds, "blood_matched", "rust_baseline", rng, samples
        ),
        "blood_vs_rust_checked": compare_pair(
            rounds, "blood_matched", "rust_checked", rng, samples
        ),
        "blood_vs_rust_tuned": compare_pair(rounds, "blood_matched", "rust_tuned", rng, samples),
        "rust_tuned_vs_baseline": compare_pair(rounds, "rust_tuned", "rust_baseline", rng, samples),
    }
    return {
        "per_arm": per_arm,
        "load1_median": statistics.median(loads),
        "load1_max": max(loads),
        "comparisons": comparisons,
    }


def main() -> int:
    """Run build, verification, paired benchmarks, and summary emission.

    Returns:
        int: Zero on success.
    """
    parser = argparse.ArgumentParser(description="Run isolated Blood vs Rust PoC benchmark.")
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.src_dir / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    env_info = collect_environment()
    build_dir = Path("/tmp/rko-blood-poc-build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    arms, build_info = build_arms(args.src_dir, build_dir)
    verification = verify_all_arms(
        arms,
        args.fixtures_dir,
        manifest,
        float(protocol["numeric_tolerances"]["cosine_max_abs_err"]),
    )
    schedule = protocol["measurement_schedule"]
    pairs = int(schedule["pairs_per_workload"])
    warmups = int(schedule["warmup_runs_per_arm"])
    samples = int(schedule["bootstrap_samples"])
    rng = random.Random(int(schedule["bootstrap_seed"]))
    arm_names = list(arms.keys())
    jobs = build_workload_jobs(protocol, args.fixtures_dir)
    raw_workloads: dict[str, Any] = {}
    summary_workloads: dict[str, Any] = {}
    for job in jobs:
        warm_records: dict[str, list[dict[str, Any]]] = {name: [] for name in arm_names}
        for _ in range(warmups):
            for name in arm_names:
                binary, variant = arms[name]
                warm_records[name].append(
                    run_timed_once(binary, job["mode"], job["fixture"], job["repeats"], variant)
                )
        rounds: list[dict[str, dict[str, Any]]] = []
        for idx in range(pairs):
            order = arm_names if idx % 2 == 0 else list(reversed(arm_names))
            round_data: dict[str, dict[str, Any]] = {}
            for name in order:
                binary, variant = arms[name]
                round_data[name] = run_timed_once(
                    binary, job["mode"], job["fixture"], job["repeats"], variant
                )
            check_round_parity(job["mode"], round_data)
            rounds.append(round_data)
        raw_workloads[job["id"]] = {
            "mode": job["mode"],
            "repeats": job["repeats"],
            "warmup": warm_records,
            "rounds": rounds,
        }
        summary_workloads[job["id"]] = summarize_workload(rounds, arm_names, rng, samples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_payload = {
        "environment": env_info,
        "build": build_info,
        "verification": verification,
        "protocol": protocol,
        "workloads": raw_workloads,
    }
    summary_payload = {
        "environment": env_info,
        "build": build_info,
        "verification": verification,
        "workloads": summary_workloads,
    }
    (args.out_dir / "raw_measurements.json").write_text(
        json.dumps(raw_payload, indent=2), encoding="utf-8"
    )
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
