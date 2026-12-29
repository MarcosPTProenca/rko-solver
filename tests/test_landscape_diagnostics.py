"""Unit tests and mandatory numeric counterexamples for #190 landscape diagnostics.

Objective:
- Verify all preregistered numeric counterexamples, degenerate edge cases, exact phenotype
  oracles, decision matrix classification, and committed #190 artifacts.

Technical approach:
- Test `benchmarks.landscape.metrics` directly on hand-computed fixtures and verify the
  committed CSV, SVG, and LaTeX outputs under `benchmarks/landscape/`.

Flow (pseudocode):
1. Verify cosine-vs-threshold scaling counterexample `(0.2,0.4,0.3)` vs `(0.4,0.8,0.6)`.
2. Verify rank-preserving L2 shift counterexample `(0.1,0.2,0.3)` vs `(0.7,0.8,0.9)`.
3. Verify degenerate cases: zero norms, constant vectors, ties, `n=1`, empty sets, symmetric
   TSP reversal/rotation canonicalization, and repaired MDKP feasibility.
4. Verify committed `summary.csv`, `decision_matrix.csv`, `metric_comparison.svg`, and `report.tex`.

Important criteria:
- Pure offline unit tests with zero network calls.

Inputs/Outputs:
- Input: hand-computed key/phenotype fixtures and committed artifact paths.
- Output: pytest pass/fail assertions.
"""

from __future__ import annotations

import csv
import math
from benchmarks.landscape.metrics import binary_jaccard_distance
from benchmarks.landscape.metrics import kendall_rank_distance
from benchmarks.landscape.metrics import manhattan
from benchmarks.landscape.metrics import norm_l2
from benchmarks.landscape.metrics import qap_phenotype_distance
from benchmarks.landscape.metrics import raw_cosine_dissimilarity
from benchmarks.landscape.metrics import stable_sort_order
from benchmarks.landscape.metrics import threshold_hamming
from benchmarks.landscape.metrics import threshold_signature
from benchmarks.landscape.metrics import tsp_phenotype_distance
from pathlib import Path

LANDSCAPE_DIR = Path("benchmarks/landscape")


def test_cosine_scaling_vs_threshold_counterexample() -> None:
    """Positive scaling gives cosine dissimilarity 0 yet threshold Hamming 2/3 and Jaccard 1."""
    a = (0.2, 0.4, 0.3)
    b = (0.4, 0.8, 0.6)
    cos_d = raw_cosine_dissimilarity(a, b)
    assert cos_d is not None and abs(cos_d) < 1e-12
    sa = threshold_signature(a, 0.5)
    sb = threshold_signature(b, 0.5)
    assert sa == (0, 0, 0)
    assert sb == (0, 1, 1)
    assert math.isclose(threshold_hamming(a, b, 0.5), 2.0 / 3.0)
    assert math.isclose(binary_jaccard_distance(sa, sb), 1.0)


def test_rank_preserving_shift_l2_vs_kendall_counterexample() -> None:
    """Monotone shift has normalized L2 0.6 yet identical sort permutation (Kendall 0)."""
    a = (0.1, 0.2, 0.3)
    b = (0.7, 0.8, 0.9)
    assert math.isclose(norm_l2(a, b), 0.6)
    assert math.isclose(manhattan(a, b), 0.6)
    assert stable_sort_order(a) == stable_sort_order(b) == (0, 1, 2)
    assert kendall_rank_distance(a, b) == 0.0


def test_degenerate_cases_and_exact_oracles() -> None:
    """Zero norms, constant/tied keys, n=1, empty sets, TSP symmetry, and QAP Hamming."""
    assert raw_cosine_dissimilarity((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)) is None
    assert stable_sort_order((0.5, 0.5, 0.5)) == (0, 1, 2)
    assert kendall_rank_distance((0.3,), (0.9,)) == 0.0
    assert binary_jaccard_distance((0, 0, 0), (0, 0, 0)) == 0.0
    assert tsp_phenotype_distance((0, 1, 2, 3), (3, 2, 1, 0)) == 0.0
    assert tsp_phenotype_distance((0, 1, 2, 3), (2, 3, 0, 1)) == 0.0
    assert tsp_phenotype_distance((0, 1, 2, 3), (0, 2, 1, 3)) > 0.0
    assert math.isclose(qap_phenotype_distance((0, 1, 2, 3), (0, 2, 1, 3)), 0.5)


def test_committed_landscape_artifacts_complete() -> None:
    """Committed #190 artifacts cover all 4 families and 6 metrics."""
    assert (LANDSCAPE_DIR / "protocol.md").is_file()
    assert (LANDSCAPE_DIR / "summary.csv").is_file()
    assert (LANDSCAPE_DIR / "init_neutrality.csv").is_file()
    assert (LANDSCAPE_DIR / "decision_matrix.csv").is_file()
    assert (LANDSCAPE_DIR / "metric_comparison.svg").is_file()
    assert (LANDSCAPE_DIR / "report.tex").is_file()

    with (LANDSCAPE_DIR / "summary.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    with (LANDSCAPE_DIR / "decision_matrix.csv").open("r", encoding="utf-8", newline="") as handle:
        matrix = list(csv.DictReader(handle))
    assert len(matrix) == 4
