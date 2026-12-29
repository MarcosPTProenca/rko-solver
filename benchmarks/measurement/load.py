"""Fine-grained host load sampling from `/proc/stat` while a run is in progress.

Objective:
- Show load spikes shorter than the one-minute load average can show, aggregate and per CPU.

Technical approach:
- A background thread reads `/proc/stat` at a fixed interval between the start and the end of the
  measured block; each pair of consecutive readings is one window.
- The mean comes from the first and last reading, the peaks from the individual windows.

Flow (pseudocode):
1. Read once on entry and start the thread.
2. Read every interval until the block ends, then read once more.
3. Summarize the windows.

Important criteria:
- Windows with too few jiffies are quantization noise and do not enter the peaks.
- The busy share includes the measured process itself; callers subtract its CPU time.

Inputs/Outputs:
- Input: a reader of `/proc/stat` text and the sampling interval in seconds.
- Output: a JSON-compatible mapping of busy shares.
"""

from __future__ import annotations

import math
import threading
from benchmarks.measurement.paired import busy_fraction
from collections.abc import Callable
from pathlib import Path
from typing import Any

MIN_WINDOW_JIFFIES_PER_CPU = 10


def read_proc_stat() -> str:
    """Read the kernel CPU counters.

    Returns:
        str: Full text of `/proc/stat`.
    """
    return Path("/proc/stat").read_text(encoding="ascii")


def cpu_counters(text: str) -> dict[str, list[int]]:
    """Parse the aggregate and per-CPU counter lines of `/proc/stat`.

    Args:
        text (str): Full text of `/proc/stat`.

    Returns:
        dict[str, list[int]]: Counters keyed by "cpu" (aggregate), "cpu0", "cpu1" and so on.
    """
    lines = (line.split() for line in text.splitlines())
    return {
        fields[0]: [int(value) for value in fields[1:]]
        for fields in lines
        if fields and fields[0].startswith("cpu")
    }


def summarize_load(samples: list[str]) -> dict[str, Any]:
    """Summarize consecutive `/proc/stat` readings.

    Args:
        samples (list[str]): At least two readings in time order.

    Returns:
        dict[str, Any]: CPU count, window count, mean and peak aggregate busy share, and the mean
            and peak busy share of every CPU. A share that cannot be computed is None.

    Raises:
        ValueError: If fewer than two readings are given.
    """
    if len(samples) < 2:
        raise ValueError("need at least two /proc/stat readings")
    cpus = [name for name in cpu_counters(samples[0]) if name != "cpu"]
    minimum = MIN_WINDOW_JIFFIES_PER_CPU * max(1, len(cpus))
    windows = [
        (before, after)
        for before, after in zip(samples, samples[1:], strict=False)
        if sum(cpu_counters(after)["cpu"]) - sum(cpu_counters(before)["cpu"]) >= minimum
    ] or [(samples[0], samples[-1])]
    per_cpu = {
        name: {
            "mean": _share(samples[0], samples[-1], name),
            "peak": _peak([_share(before, after, name) for before, after in windows]),
        }
        for name in cpus
    }
    return {
        "cpus": len(cpus),
        "windows": len(windows),
        "busy_mean": _share(samples[0], samples[-1], "cpu"),
        "busy_peak": _peak([_share(before, after, "cpu") for before, after in windows]),
        "per_cpu": per_cpu,
    }


def _share(before: str, after: str, name: str) -> float | None:
    """Return the busy share of one counter line between two readings.

    Args:
        before (str): Earlier reading.
        after (str): Later reading.
        name (str): Counter line, "cpu" or "cpuN".

    Returns:
        float | None: Busy share, or None when the counters did not advance.
    """
    lines = [
        "cpu " + " ".join(str(value) for value in cpu_counters(text)[name])
        for text in (before, after)
    ]
    share = busy_fraction(*lines)
    return None if math.isnan(share) else share


def _peak(shares: list[float | None]) -> float | None:
    """Return the largest known share.

    Args:
        shares (list[float | None]): Busy shares of the windows.

    Returns:
        float | None: Maximum, or None when no share is known.
    """
    return max((share for share in shares if share is not None), default=None)


class LoadSampler:
    """Context manager that samples host load while its block runs.

    Attributes:
        interval (float): Seconds between readings.
        samples (list[str]): Readings taken, in time order.
    """

    def __init__(self, interval: float = 0.25, reader: Callable[[], str] = read_proc_stat) -> None:
        """Set the sampling interval and the counter reader.

        Args:
            interval (float): Seconds between readings.
            reader (Callable[[], str]): Returns the text of `/proc/stat`.
        """
        self.interval = interval
        self.samples: list[str] = []
        self._reader = reader
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> LoadSampler:
        """Take the first reading and start sampling.

        Returns:
            LoadSampler: This sampler.
        """
        self.samples.append(self._reader())
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop sampling and take the last reading.

        Args:
            *_ (object): Exception information, not handled.
        """
        self._done.set()
        self._thread.join()
        self.samples.append(self._reader())

    def summary(self) -> dict[str, Any]:
        """Summarize the readings taken.

        Returns:
            dict[str, Any]: See `summarize_load`.
        """
        return summarize_load(self.samples)

    def _sample(self) -> None:
        """Read the counters every interval until the block ends."""
        while not self._done.wait(self.interval):
            self.samples.append(self._reader())
