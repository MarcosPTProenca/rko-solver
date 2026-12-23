"""Typed public view of the opt-in elite-pool improvement credit.

Objective:
- Convert the native per-worker credit snapshot into immutable Python records whose
  worker names are the stable `NAME#K` identities of the search reports.

Technical approach:
- Map each native worker index to the identity supplied by the run configuration, which is
  the same order used for the search reports, and freeze the rows and trajectory events.
- Copy values without recomputation, so shares, gains and drop counters match the engine.

Flow (pseudocode):
1. Read the initial and final incumbents, the per-worker rows and the trajectory tuples.
2. Replace every worker index with its `NAME#K` identity.
3. Return frozen dataclasses; the record is bookkeeping and carries no causal claim.

Important criteria:
- `final_best` is the best cost published to the elite pool. The result cost can be lower
  when a search improved locally without publishing that point, so the two are not equal.
- Shares are fractions of `initial_best - final_best`, and zero when there was no improvement.
- Elapsed times are seconds since the portfolio run started, after the initial pool.

Inputs/Outputs:
- Input: native credit mapping and the ordered worker identities of the run.
- Output: `PoolCredit`, or None when the option was disabled.
"""

from __future__ import annotations

from .orchestration.types import RunConfig
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PoolCreditWorker:
    """Credit accumulated by one search of the portfolio.

    Responsibilities:
    - Report how many publications the search made and how much incumbent gain it produced.

    Attributes:
        worker (str): Stable instance identity, `NAME#K` for every search.
        algorithm (str): Canonical algorithm name of the search.
        admitted (int): Candidates of this search admitted into the elite pool.
        best_updates (int): Strict improvements of the run incumbent produced by this search.
        gain (float): Sum of incumbent decreases produced by this search.
        share (float): `gain` divided by `initial_best - final_best`; zero without improvement.
    """

    worker: str
    algorithm: str
    admitted: int
    best_updates: int
    gain: float
    share: float


@dataclass(frozen=True)
class PoolCreditEvent:
    """One strict improvement of the run incumbent, in the order the pool recorded it.

    Responsibilities:
    - Describe who improved the incumbent, when, and from which cost to which cost.

    Attributes:
        worker (str): Stable identity of the search that published the improvement.
        evaluations (int): Completed evaluations of that search when it published.
        elapsed_seconds (float): Seconds since the portfolio run started when it published.
        prior_best (float): Incumbent cost before the improvement.
        new_best (float): Incumbent cost after the improvement.
    """

    worker: str
    evaluations: int
    elapsed_seconds: float
    prior_best: float
    new_best: float


@dataclass(frozen=True)
class PoolCredit:
    """Immutable elite-pool improvement credit of one completed run.

    Responsibilities:
    - Expose per-search credit rows and the bounded improvement trajectory without
      recomputing engine values.

    Attributes:
        initial_best (float | None): Incumbent of the initial pool, or of the first publication
            when the pool started empty; None when nothing was published.
        final_best (float | None): Best cost published to the elite pool; see the module notes.
        workers (tuple[PoolCreditWorker, ...]): One row per search in portfolio order.
        trajectory (tuple[PoolCreditEvent, ...]): Strict improvements, at most 4096 events.
        trajectory_dropped (int): Improvements omitted from `trajectory` by the cap.
    """

    initial_best: float | None
    final_best: float | None
    workers: tuple[PoolCreditWorker, ...]
    trajectory: tuple[PoolCreditEvent, ...]
    trajectory_dropped: int

    @classmethod
    def from_native(cls, native: Mapping[str, Any], identities: Sequence[str]) -> PoolCredit:
        """Build the public record from the native credit dictionary.

        Args:
            native (Mapping[str, Any]): Credit dictionary returned by the Rust engine.
            identities (Sequence[str]): `NAME#K` identity of each search, in spec order.

        Returns:
            PoolCredit: Frozen record with worker indices replaced by identities.

        Raises:
            KeyError: If a required native field is missing.
            IndexError: If a native worker index has no identity.
        """
        workers = tuple(
            PoolCreditWorker(
                worker=identities[int(row["worker"])],
                algorithm=str(row["algorithm"]),
                admitted=int(row["admitted"]),
                best_updates=int(row["best_updates"]),
                gain=float(row["gain"]),
                share=float(row["share"]),
            )
            for row in native["workers"]
        )
        trajectory = tuple(
            PoolCreditEvent(
                worker=identities[int(index)],
                evaluations=int(evaluations),
                elapsed_seconds=float(elapsed),
                prior_best=float(prior),
                new_best=float(new),
            )
            for index, evaluations, elapsed, prior, new in native["trajectory"]
        )
        return cls(
            initial_best=_optional_float(native["initial_best"]),
            final_best=_optional_float(native["final_best"]),
            workers=workers,
            trajectory=trajectory,
            trajectory_dropped=int(native["trajectory_dropped"]),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible snapshot of the record.

        Returns:
            dict[str, object]: Plain dictionaries and lists with the same values and order.
        """
        return {
            "initial_best": self.initial_best,
            "final_best": self.final_best,
            "trajectory_dropped": self.trajectory_dropped,
            "workers": [
                {
                    "worker": row.worker,
                    "algorithm": row.algorithm,
                    "admitted": row.admitted,
                    "best_updates": row.best_updates,
                    "gain": row.gain,
                    "share": row.share,
                }
                for row in self.workers
            ],
            "trajectory": [
                {
                    "worker": event.worker,
                    "evaluations": event.evaluations,
                    "elapsed_seconds": event.elapsed_seconds,
                    "prior_best": event.prior_best,
                    "new_best": event.new_best,
                }
                for event in self.trajectory
            ],
        }

    @classmethod
    def optional(cls, native: Mapping[str, Any] | None, config: RunConfig) -> PoolCredit | None:
        """Convert the native credit when the option was enabled.

        Args:
            native (Mapping[str, Any] | None): Native credit dictionary, or None when disabled.
            config (RunConfig): Run configuration whose `NAME#K` identities name the searches.

        Returns:
            PoolCredit | None: The frozen record, or None when `native` is None.

        Raises:
            KeyError: If a required native field is missing.
            IndexError: If a native worker index has no identity.
        """
        if native is None:
            return None
        identities = [identity for _, identity in config.worker_identities()]
        return cls.from_native(native, identities)


def _optional_float(value: float | None) -> float | None:
    """Convert a native optional number, keeping None.

    Args:
        value (float | None): Native float or None.

    Returns:
        float | None: The float value, or None when the engine reported none.
    """
    return None if value is None else float(value)
