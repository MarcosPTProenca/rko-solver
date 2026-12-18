"""Count Python function entries and interpreter-lock calls around compiled native searches.

Objective:
- Show that a compiled math model and a compiled decoder program run a whole search without
  executing Python functions or taking the interpreter lock per evaluation.

Technical approach:
- Enable `sys.monitoring` PY_START events only around `_native.run`, so every Python function entry
  during the native call is counted by name.
- Optionally read counters from `native_probe/lock_probe.c`, linked into a launcher that exports the
  four interpreter-lock transition symbols, and report `PyEval_SaveThread`/`PyEval_RestoreThread`
  and `PyGILState_Ensure`/`PyGILState_Release` counts for the same window.
- A positive control runs the same search with Python decode and score callbacks. It must show
  entries and lock acquisitions, which proves the counters can observe what they claim to rule out.

Flow (pseudocode):
1. Build the control, math-model and decoder-program searches for each worker count.
2. Run each search once unmonitored to warm imports and thread pools.
3. Run it again with monitoring around `_native.run` and collect the counters.
4. Emit one JSON row per path and worker count, then fail on any violated expectation.

Important criteria:
- Compiled paths must report no Python entries and, with the lock probe, one save/restore pair
  and zero ensure/release calls. The control must report entries equal to its evaluations.
- The monitor sees Python functions and lock transitions only. It does not measure heap use or time.

Inputs/Outputs:
- Input: `--workers` worker counts, `--evaluations` per search and optional `--lock-probe`.
- Output: JSON rows on stdout and exit status 1 when an expectation fails.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from collections import Counter
from collections.abc import Callable
from examples.math_model_ir import build_facility_location_model
from examples.programmable_decoder import build_tsp_local_swap_program
from functools import partial
from rko_solver import RKO
from rko_solver import _native
from rko_solver.modeling import compile_problem
from types import CodeType
from typing import Any
from unittest.mock import patch

LOCK_NAMES = ("save_thread", "restore_thread", "gil_ensure", "gil_release")
TOOL_ID = 4


def control_decode(keys: list[float]) -> list[float]:
    """Return the candidate unchanged for the Python positive control.

    Args:
        keys (list[float]): Random keys selected by the native search.

    Returns:
        list[float]: The same keys.
    """
    return keys


def control_score(values: list[float]) -> float:
    """Score the positive control by the sum of its coordinates.

    Args:
        values (list[float]): Decoded candidate.

    Returns:
        float: Sum of the coordinates.
    """
    return sum(values)


class HotPathProbe:
    """Measure Python entries and interpreter-lock calls during one native search.

    Responsibilities:
    - Wrap `_native.run` so monitoring and lock counting cover only the native call.
    - Check the positive-control and compiled-path expectations.

    Attributes:
        lock_probe (ctypes.PyDLL | None): Handle to the lock counters, or None when disabled.
    """

    def __init__(self, lock_probe: bool) -> None:
        """Bind the lock counters when requested.

        Args:
            lock_probe (bool): Whether to read interpreter-lock counters from the launcher.

        Raises:
            OSError: If the lock counters were requested but the launcher does not export them.
        """
        self.lock_probe: ctypes.PyDLL | None = None
        if lock_probe:
            self.lock_probe = ctypes.PyDLL(None)
            self.lock_probe.rko_lock_count.argtypes = [ctypes.c_size_t]
            self.lock_probe.rko_lock_count.restype = ctypes.c_ulong

    def measure(self, path: str, workers: int, solve: Callable[[], object]) -> dict[str, Any]:
        """Run `solve` twice and return the counters of the second, monitored run.

        Args:
            path (str): Label of the search path.
            workers (int): Expected worker count.
            solve (Callable[[], object]): Configured public solver invocation.

        Returns:
            dict[str, Any]: Row with evaluations, Python entries and lock calls.

        Raises:
            RuntimeError: If the native entry point is not called exactly once or the worker
                count differs.
        """
        counts: Counter[str] = Counter()
        results: list[dict[str, Any]] = []
        lock_calls: dict[str, int] = {}
        native_run = _native.run
        lock = self.lock_probe
        monitor = sys.monitoring

        def record(code: CodeType, offset: int) -> None:
            """Count one Python function entry.

            Args:
                code (CodeType): Code object being entered.
                offset (int): Instruction offset reported by the interpreter.
            """
            counts[code.co_name] += 1

        def measured_run(*args: object, **kwargs: object) -> dict[str, Any]:
            """Enable monitoring and lock counting around the native entry point.

            Args:
                args (object): Positional arguments forwarded to the native search.
                kwargs (object): Keyword arguments forwarded to the native search.

            Returns:
                dict[str, Any]: Native search result.
            """
            if lock is not None:
                lock.rko_lock_begin()
            monitor.set_events(TOOL_ID, monitor.events.PY_START)
            try:
                result = native_run(*args, **kwargs)
            finally:
                monitor.set_events(TOOL_ID, 0)
                if lock is not None:
                    lock.rko_lock_end()
            if lock is not None:
                for index, name in enumerate(LOCK_NAMES):
                    lock_calls[name] = lock.rko_lock_count(index)
            results.append(result)
            return result

        solve()
        monitor.use_tool_id(TOOL_ID, "rko-native-hot-path-probe")
        monitor.register_callback(TOOL_ID, monitor.events.PY_START, record)
        try:
            with patch.object(_native, "run", measured_run):
                solve()
        finally:
            monitor.free_tool_id(TOOL_ID)
        if len(results) != 1 or results[0]["workers"] != workers:
            raise RuntimeError(f"{path}: expected one native run with {workers} workers")
        evaluations = sum(report["evaluations"] for report in results[0]["reports"])
        return {
            "path": path,
            "workers": workers,
            "evaluations": evaluations,
            "python_entries": dict(counts),
            "lock_calls": lock_calls,
        }

    def violations(self, row: dict[str, Any]) -> list[str]:
        """List expectations that one measured row violates.

        Args:
            row (dict[str, Any]): Row produced by `measure`.

        Returns:
            list[str]: Human-readable violations, empty when the row is as expected.
        """
        if row["path"] == "positive_control":
            return self.control_violations(row)
        entries, locks, found = row["python_entries"], row["lock_calls"], []
        if entries:
            found.append(f"Python functions ran during native search: {entries}")
        expected = {"save_thread": 1, "restore_thread": 1, "gil_ensure": 0, "gil_release": 0}
        if self.lock_probe is not None and locks != expected:
            found.append(f"interpreter-lock calls differ from {expected}: {locks}")
        return found

    def control_violations(self, row: dict[str, Any]) -> list[str]:
        """List expectations that the Python positive control violates.

        Args:
            row (dict[str, Any]): Positive-control row produced by `measure`.

        Returns:
            list[str]: Human-readable violations, empty when the control was observed.
        """
        found, locks = [], row["lock_calls"]
        if row["python_entries"].get("control_decode", 0) != row["evaluations"]:
            found.append("control did not enter the decoder once per evaluation")
        if self.lock_probe is not None and not (
            locks["gil_ensure"] > 0 and locks["gil_ensure"] == locks["gil_release"]
        ):
            found.append("control did not acquire and release the interpreter lock")
        return found


def run_probe(workers: list[int], evaluations: int, lock_probe: bool) -> int:
    """Measure the control and both compiled paths for every worker count.

    Args:
        workers (list[int]): Worker counts to measure.
        evaluations (int): Evaluation cap per search.
        lock_probe (bool): Whether to read interpreter-lock counters.

    Returns:
        int: Number of violated expectations.

    Raises:
        RuntimeError: If a search does not call the native entry point exactly once.
    """
    probe = HotPathProbe(lock_probe)
    compiled = {
        "math_model": compile_problem(build_facility_location_model()),
        "decoder_program": compile_problem(build_tsp_local_swap_program()),
    }
    failures = 0
    for count in workers:
        algorithms = ["SA"] if count == 1 else ["SA", "ILS"]
        options: dict[str, Any] = {
            "engine": "rust",
            "algorithms": algorithms,
            "n_jobs": count,
            "random_state": 17,
            "max_evaluations": evaluations,
        }
        searches: dict[str, Callable[[], object]] = {
            "positive_control": partial(
                lambda opts: RKO(control_decode, control_score, 5, **opts).solve(10), options
            )
        }
        for name, problem in compiled.items():
            searches[name] = partial(lambda p, opts: RKO(p, **opts).solve(10), problem, options)
        for path, solve in searches.items():
            row = probe.measure(path, count, solve)
            row["violations"] = probe.violations(row)
            failures += len(row["violations"])
            print(json.dumps(row), flush=True)
    return failures


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the probe and return the process exit status.

    Args:
        argv (list[str] | None): Command-line arguments, or None to read `sys.argv`.

    Returns:
        int: 0 when every expectation holds, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--evaluations", type=int, default=512)
    parser.add_argument("--lock-probe", action="store_true")
    args = parser.parse_args(argv)
    return 1 if run_probe(args.workers, args.evaluations, args.lock_probe) else 0


if __name__ == "__main__":
    raise SystemExit(main())
