"""Weight-sensitivity of the aggregate-score ranking.

Recomputes every candidate's aggregate under a grid of scoring weights, using
the same normalization as src/medchem_agent/scoring.py (DOCK_BEST=-11,
DOCK_WORST=-4, SA mapped [1,10] -> [1,0]), then checks how often the winning
method per target changes relative to the default weights
(docking 0.35 / qed 0.25 / sa 0.20 / admet 0.20).

This is the direct answer to "is the reported advantage an artifact of one
particular choice of weights": if the ranking is stable across a wide grid,
the advantage does not depend on the specific weights chosen.

Pure local JSON + numpy; no benchmark run, no docking, no LLM.

Usage:
  python scripts/analyze_weight_sensitivity.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    ROOT / "results" / "benchmark_v2.json",
    ROOT / "results" / "benchmark_v2_new.json",
    ROOT / "results" / "benchmark_v2_s345.json",
]
OUT = ROOT / "results" / "weight_sensitivity.txt"

METHODS = ["agent", "random", "greedy", "llm_blind", "ga", "gated_ga"]
TARGETS = ["EGFR", "CDK2", "ABL1", "BRAF", "VEGFR2", "SRC"]
DOCK_BEST, DOCK_WORST = -11.0, -4.0
DEFAULT_WEIGHTS = (0.35, 0.25, 0.20, 0.20)  # docking, qed, sa, admet


def norm_dock(affinity):
    if affinity is None:
        return 0.0
    v = (affinity - DOCK_WORST) / (DOCK_BEST - DOCK_WORST)
    return max(0.0, min(1.0, v))


def norm_sa(sa):
    if sa is None:
        return 0.0
    return max(0.0, min(1.0, (10.0 - sa) / 9.0))


def load_raw():
    """[target][seed][method] -> list of (dock_norm, qed, sa_norm, admet_norm)."""
    raw = defaultdict(lambda: defaultdict(dict))
    for p in INPUTS:
        d = json.load(open(p))
        for tgt, seeds in d.get("raw", {}).items():
            for seed, meths in seeds.items():
                for meth, cands in meths.items():
                    raw[tgt][seed][meth] = [
                        (
                            norm_dock(c.get("affinity")),
                            c.get("qed") or 0.0,
                            norm_sa(c.get("sa")),
                            (c.get("admet_pass") or 0) / (c.get("admet_total") or 1),
                        )
                        for c in cands
                    ]
    return raw


def best_aggregate(components, weights):
    """Best aggregate over a method's candidates under one weight vector."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    arr = np.asarray(components, dtype=float)
    if arr.size == 0:
        return None
    return float((arr @ w).max())


def weight_grid(step=0.05):
    """All 4-component weight vectors on the full simplex, each >= 0.05.

    This spans the entire plausible range (e.g. docking down to 0.05 or up to
    0.80) and therefore includes degenerate corners far from any reasonable
    choice, such as an SA-dominated score with almost no weight on docking or
    drug-likeness. It answers "how extreme a reweighting is needed to flip the
    winner", not "is the specific default choice reasonable".
    """
    grid = []
    for wd in np.arange(0.05, 0.85, step):
        for wq in np.arange(0.05, 0.85 - wd, step):
            for ws in np.arange(0.05, 0.85 - wd - wq, step):
                wa = 1.0 - wd - wq - ws
                if wa >= 0.05 - 1e-9:
                    grid.append((round(wd, 2), round(wq, 2), round(ws, 2), round(wa, 2)))
    return grid


def weight_grid_local(span=0.15, step=0.05):
    """4-component weight vectors within +/-span of the default weights.

    E.g. docking in [0.20, 0.50], qed in [0.10, 0.40], sa/admet in
    [0.05, 0.35] (default +/- 0.15, clipped at 0.05), exact sum = 1. This is
    the practically relevant band: it answers whether a reasonable, defensible
    choice near the default weights changes the conclusion.
    """
    wd0, wq0, ws0, wa0 = DEFAULT_WEIGHTS
    bounds = {
        "wd": (max(0.05, wd0 - span), wd0 + span),
        "wq": (max(0.05, wq0 - span), wq0 + span),
        "ws": (max(0.05, ws0 - span), ws0 + span),
        "wa": (max(0.05, wa0 - span), wa0 + span),
    }
    grid = []
    for wd in np.arange(bounds["wd"][0], bounds["wd"][1] + 1e-9, step):
        for wq in np.arange(bounds["wq"][0], bounds["wq"][1] + 1e-9, step):
            for ws in np.arange(bounds["ws"][0], bounds["ws"][1] + 1e-9, step):
                wa = round(1.0 - wd - wq - ws, 2)
                if bounds["wa"][0] - 1e-9 <= wa <= bounds["wa"][1] + 1e-9:
                    grid.append((round(wd, 2), round(wq, 2), round(ws, 2), wa))
    return grid


def winners_at(raw, weights):
    """Winning method per target (mean over seeds) under one weight vector."""
    out = {}
    for tgt in TARGETS:
        best_m, best_v = None, None
        for meth in METHODS:
            vals = [
                best_aggregate(raw[tgt][s][meth], weights)
                for s in raw[tgt]
                if meth in raw[tgt][s]
            ]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            if best_v is None or mean > best_v:
                best_v, best_m = mean, meth
        out[tgt] = best_m
    return out


def stability_section(title, grid, raw, default_winners, note):
    n = len(grid)
    flip_counts = defaultdict(int)
    winner_counts = defaultdict(lambda: defaultdict(int))
    for w in grid:
        winners = winners_at(raw, w)
        for tgt, meth in winners.items():
            winner_counts[tgt][meth] += 1
            if meth != default_winners[tgt]:
                flip_counts[tgt] += 1

    lines = [title, note, f"Grid size: {n} weight vectors.", ""]
    lines.append("Winner stability (fraction of grid points matching the "
                 "default-weight winner):")
    for tgt in TARGETS:
        stable = n - flip_counts[tgt]
        lines.append(f"  {tgt}: {stable}/{n} ({100 * stable / n:.1f}%) stable; "
                     f"default winner = {default_winners[tgt]}")
    lines.append("")
    lines.append("Full winner distribution across the grid:")
    for tgt in TARGETS:
        parts = ", ".join(
            f"{m} {winner_counts[tgt][m]}" for m in METHODS if winner_counts[tgt][m]
        )
        lines.append(f"  {tgt}: {parts}")
    lines.append("")
    return lines


def main():
    raw = load_raw()
    default_winners = winners_at(raw, DEFAULT_WEIGHTS)

    lines = [
        "Weight sensitivity of the aggregate-score ranking",
        "Recomputed from raw per-candidate (docking/QED/SA/ADMET) components;",
        "normalization identical to src/medchem_agent/scoring.py.",
        f"Default weights (docking/qed/sa/admet): {DEFAULT_WEIGHTS}.",
        "",
        "Default-weight winner per target:",
    ]
    for tgt in TARGETS:
        lines.append(f"  {tgt}: {default_winners[tgt]}")
    lines.append("")

    lines += stability_section(
        "=== Local sensitivity: weights within +/-0.15 of the default, "
        "each clipped at 0.05, sum = 1 ===",
        weight_grid_local(), raw, default_winners,
        "This is the practically relevant band: does a reasonable, "
        "defensible alternative weighting near the one we chose change "
        "the conclusion.",
    )
    lines += stability_section(
        "=== Global sensitivity: full simplex, every component >= 0.05 "
        "(step 0.05) ===",
        weight_grid(), raw, default_winners,
        "This spans the entire plausible range including degenerate corners "
        "(e.g. an SA-dominated score with almost no weight on docking or "
        "drug-likeness); it shows how extreme a reweighting is needed to "
        "flip the winner, not whether the default choice is reasonable.",
    )

    report = "\n".join(lines) + "\n"
    print(report, end="")
    OUT.write_text(report)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
