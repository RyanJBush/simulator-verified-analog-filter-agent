"""Evaluation-only oracle: analytic score of every grid design, plus ngspice confirmations.

Nothing here is passed to either competitor. Continuous closed-form metrics use the ideal
transfer function; the five lowest-V designs per case (ties broken by largest robustness
margin, then grid order) are confirmed with ngspice through the normal scorer.
"""
import math

import numpy as np

from filter_design.core import GRIDS, PART_NAMES
from filter_design.simulator import measure

from .case_c import attenuation_bound

CONFIRMATIONS = 5
UNITS = {"k": 1e3, "n": 1e-9}


def values(grid):
    return np.array([float(token[:-1]) * UNITS[token[-1]] for token in grid])


def grid_metrics(spec):
    """Closed-form fc, A, P, V and robustness margin for all 48*48*24*24 designs."""
    r1, r2, c1, c2 = np.ix_(*(values(grid) for grid in GRIDS))
    tau = np.sqrt(r1 * r2 * c1 * c2)
    f0 = 1 / (2 * np.pi * tau)
    q = tau / (c2 * (r1 + r2))
    a = q**-2 - 2
    fc = f0 * np.sqrt((-a + np.sqrt(a * a + 4)) / 2)
    x = spec.fs_hz / f0
    attenuation = 10 * np.log10((1 - x * x)**2 + (x / q)**2)
    vp = np.maximum(-a / 2, 0.0)
    peak = -10 * np.log10(1 - vp * vp)
    error = np.abs(fc / spec.fc_target_hz - 1)
    violation = (np.maximum(0, error - spec.fc_tol_frac) / spec.fc_tol_frac
                 + np.maximum(0, spec.a_min_db - attenuation) / 3
                 + np.maximum(0, peak - spec.peak_max_db))
    margin = np.minimum(np.minimum((spec.fc_tol_frac - error) / spec.fc_tol_frac,
                                   (attenuation - spec.a_min_db) / 3), spec.peak_max_db - peak)
    return dict(fc=fc, A=attenuation, P=peak, V=violation, margin=margin)


def run_oracle(case, spec, label, simulate=measure):
    m = grid_metrics(spec)
    flat = {k: v.ravel() for k, v in m.items()}
    passing = flat["V"] == 0
    order = np.lexsort((np.arange(flat["V"].size), -flat["margin"], flat["V"]))[:CONFIRMATIONS]
    shape = tuple(len(grid) for grid in GRIDS)
    confirmations = []
    for flat_index in order:
        index = np.unravel_index(flat_index, shape)
        parts = tuple(grid[i] for grid, i in zip(GRIDS, index))
        analytic = dict(fc_hz=float(flat["fc"][flat_index]), A=float(flat["A"][flat_index]),
                        P=float(flat["P"][flat_index]), V=float(flat["V"][flat_index]),
                        margin=float(flat["margin"][flat_index]))
        try:
            measured = simulate(spec, parts)
        except Exception as exc:  # recorded, never raised: the oracle is evaluation-only
            measured = dict(error=f"{type(exc).__name__}: {exc}")
        confirmations.append(dict(parts=parts, analytic=analytic, ngspice=measured))
    confirmed = sum(1 for c in confirmations if c["ngspice"].get("passed"))
    count = int(passing.sum())
    if label == "PROVABLY_INFEASIBLE":
        derived = label
    elif count and confirmed:
        derived = "FEASIBLE"
    elif not count and not confirmed:
        derived = "GRID_INFEASIBLE"
    else:
        derived = "INCONSISTENT"
    report = dict(case=case, declared_label=label, derived_label=derived, grid_size=int(passing.size),
                  analytic_pass_count=count, analytic_pass_fraction=count / passing.size,
                  confirmations_passed=confirmed, confirmations=confirmations,
                  min_V=float(flat["V"].min()))
    if case == "c":
        report["case_c_bound_db"] = attenuation_bound(spec)
        within = (np.abs(flat["fc"] / spec.fc_target_hz - 1) <= spec.fc_tol_frac) & (flat["P"] <= spec.peak_max_db)
        report["max_A_within_cutoff_and_peaking"] = float(flat["A"][within].max()) if within.any() else None
    return report


def random_search_pass_probability(count, size, calls=30):
    """Chance that 30 distinct uniformly random grid designs include a pass (reference only)."""
    if count == 0:
        return 0.0
    return 1 - math.prod((size - count - i) / (size - i) for i in range(calls))
