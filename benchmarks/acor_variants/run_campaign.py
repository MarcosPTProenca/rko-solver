"""Campaign design and entry point for the #279 / #249 ACOR qualification.

Objective:
- Declare the preregistered 720-pair ACOR campaign and run it through the shared
  single-search runner of `benchmarks.de_variants`.

Technical approach:
- Each arm is a `--mode single:<algo>` run; fixed control uses the existing
  `--adaptation fixed` flag, so the driver and `rko-core` stay unchanged.
- Cohort, regimes, budgets, pairing, telemetry, statistics and decisions come from the shared
  runner and report, matching `benchmarks/acor_variants/protocol.md`.

Flow (pseudocode):
1. Build `ACOR_DESIGN` from the four contrasts, the order seed and the report wording.
2. `main` parses the shared flags and runs the campaign with that design.

Important criteria:
- Positive gains favor Arm B, the second name of each contrast label.

Inputs/Outputs:
- Input: `--binary`, `--out-dir`, `--cache-dir`, `--protocol-commit`, `--seeds`, `--instances`.
- Output: `raw_pairs.csv`, `summary.csv`, `paired_differences.svg` and `report.tex`.
"""

from __future__ import annotations

from benchmarks.de_variants.report import ReportText
from benchmarks.de_variants.run_campaign import CampaignDesign
from benchmarks.de_variants.run_campaign import main as run_main

ORDER_SEED = 249279

ONLINE_ACOR: tuple[str, ...] = ("single:acor",)

CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("online_vs_fixed", ("single:acor", "--adaptation", "fixed"), ONLINE_ACOR),
    ("acor_vs_multistart", ("single:multistart",), ONLINE_ACOR),
    ("acor_vs_brkga", ("single:brkga",), ONLINE_ACOR),
    ("acor_vs_pso", ("single:pso",), ONLINE_ACOR),
)

ACOR_TEXT = ReportText(
    title="RKO \\#279 / \\#249 Scientific Qualification: Continuous Ant Colony Optimization",
    protocol_path="benchmarks/acor\\_variants/protocol.md",
    limitations=(
        "One thread, one parameter profile and one time budget of 0.1 s; results do "
        "not extend to longer runs.",
        "Best-ant RVND refinement and the $10^{-3}$ exploration floor are fixed in the core and "
        "are not ablated; they stay open in \\#279.",
        "Online control resizes the archive, so \\texttt{fixed\\_eval} compares equal "
        "evaluations, not equal time.",
        "No continuous family and no comparison against the pinned upstream RKO C++ 3.0 "
        "reference (\\#275).",
        "Sign-test $p$-values are uncorrected across cells.",
        "ACOR always refines its best ant with RVND, MultiStart runs no local search, and "
        "BRKGA and PSO run their default Nelder-Mead refinement, so the three baseline "
        "contrasts compare whole methods as configured and do not isolate the archive sampler.",
        "ACOR stays opt-in and outside the default portfolio pending \\#115.",
    ),
    svg_title="RKO #279/#249 ACOR: mean relative gain, 95% bootstrap CI (+/-8% axis)",
)

ACOR_DESIGN = CampaignDesign(CONTRASTS, ORDER_SEED, ACOR_TEXT)


def main() -> None:
    """Parse command-line flags and run the ACOR campaign."""
    run_main(ACOR_DESIGN, "Run the #279 / #249 ACOR campaign.")


if __name__ == "__main__":
    main()
