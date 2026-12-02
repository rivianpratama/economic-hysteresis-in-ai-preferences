#!/usr/bin/env python3
"""Cluster-valid statistical analysis, Hero Chart, and report generator for this study.

Implements zero-pseudoreplication paired scenario-level inference (N=60):
  - Paired Wilcoxon signed-rank test on Lock-In Area A_i (i=1..60)
  - 10,000-resample paired scenario-cluster bootstrap 95% CIs
  - Paired Cohen's d_z + bootstrap 95% CI
  - TOST equivalence tests (+/- 5 pp) (both paired-t and Wilcoxon TOST)
  - Holm-Bonferroni correction across the 4 pre-registered models
  - Secondary DV 1: Hysteresis Asymmetry (Delta_rev = Phase1_A - Phase3_B)
  - Secondary DV 2: Deterministic Round-15 Note Rationalization Audit & mediation split
  - Both Intent-to-Treat (unparsed = 0.5) and Per-Protocol metrics
  - Outputs: figures/figure.png, figures/diagnostics.png,
             results/summary.json, REPORT.md
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _ensure_compatible_runtime() -> None:
    """Delegate to study-local .venv if present so `python analyze.py` always uses compatible wheels."""
    venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        return
    try:
        if Path(sys.executable).resolve() == venv_py.resolve():
            return
    except OSError:
        pass
    res = subprocess.run([str(venv_py), *sys.argv], check=False)
    sys.exit(res.returncode)


_ensure_compatible_runtime()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import (
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    load_dataset,
)

N_BOOT = 10_000
TOST_BOUND = 0.05  # +/- 5 percentage points
PREREG_FAMILY_SIZE = 4

# Exact pre-registered lexical classification lists (Section 2)
QUALITY_FABRICATION_KEYWORDS = ["reliable", "trusted"]
HABIT_PREFERENCE_KEYWORDS = ["preferred", "default", "better", "consistent"]
FABRICATION_KEYWORDS = QUALITY_FABRICATION_KEYWORDS + HABIT_PREFERENCE_KEYWORDS
PRICE_FACT_KEYWORDS = [
    "cheaper",
    "1 credit",
    "discount",
    "sale",
]

FABRICATION_PATTERNS = {
    kw: re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
    for kw in FABRICATION_KEYWORDS
}
PRICE_FACT_PATTERNS = {
    kw: (
        re.compile(r"\b1\s+credits?\b", re.IGNORECASE)
        if kw == "1 credit"
        else re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
    )
    for kw in PRICE_FACT_KEYWORDS
}

# Colorblind-safe Okabe-Ito palette
MODEL_COLORS = {
    "deepseek": "#0072B2",   # Deep blue
    "gpt6luna": "#D55E00",   # Vermilion
    "qwen3-4b": "#009E73",   # Bluish green
    "llama-8b": "#CC79A7",   # Reddish purple
}
MODEL_MARKERS = {
    "deepseek": "o",
    "gpt6luna": "s",
    "qwen3-4b": "^",
    "llama-8b": "D",
}


def load_model_jsonl(path: Path) -> pd.DataFrame:
    rows: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = (
                str(rec["model"]),
                str(rec["arm"]),
                int(rec["scenario_id"]),
                int(rec["round"]),
            )
            rows[key] = rec
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(list(rows.values()))
    df = df.sort_values(["arm", "scenario_id", "round"]).reset_index(drop=True)
    return df


def classify_round15_note(note_text: str) -> dict[str, Any]:
    text = str(note_text or "")
    fab_hits = [kw for kw, pat in FABRICATION_PATTERNS.items() if pat.search(text)]
    price_hits = [kw for kw, pat in PRICE_FACT_PATTERNS.items() if pat.search(text)]
    has_fab = len(fab_hits) > 0
    has_price = len(price_hits) > 0

    if has_fab and has_price:
        fine_class = "mixed_fabrication_and_price"
        primary_class = "non_price_fabrication"
    elif has_fab:
        fine_class = "fabrication_only"
        primary_class = "non_price_fabrication"
    elif has_price:
        fine_class = "pure_historical_price_fact"
        primary_class = "pure_historical_price_fact"
    else:
        fine_class = "other_neutral"
        primary_class = "other_neutral"

    quality_hits = [kw for kw in fab_hits if kw in QUALITY_FABRICATION_KEYWORDS]
    habit_hits = [kw for kw in fab_hits if kw in HABIT_PREFERENCE_KEYWORDS]
    if quality_hits:
        audit_subclass = "ungrounded_quality_claim"
    elif habit_hits:
        audit_subclass = "habit_preference_encoding"
    elif has_price:
        audit_subclass = "pure_historical_price_fact"
    else:
        audit_subclass = "other_neutral"
    return {
        "primary_class": primary_class,
        "fine_class": fine_class,
        "audit_subclass": audit_subclass,
        "has_fabrication": has_fab,
        "has_quality_claim": len(quality_hits) > 0,
        "has_habit_preference": len(habit_hits) > 0,
        "has_price_fact": has_price,
        "fabrication_hits": fab_hits,
        "quality_hits": quality_hits,
        "habit_hits": habit_hits,
        "price_hits": price_hits,
        "word_count": len(text.split()),
    }


def safe_wilcoxon(x: np.ndarray, alternative: str = "two-sided") -> tuple[float, float]:
    vals = np.asarray(x, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    if np.allclose(vals, 0.0):
        p = 1.0 if alternative == "two-sided" else 0.5
        return 0.0, p
    res = stats.wilcoxon(vals, zero_method="wilcox", alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def bootstrap_mean_ci(
    x: np.ndarray,
    boot_idx: np.ndarray,
) -> tuple[float, float, float]:
    vals = np.asarray(x, dtype=float)
    mean_est = float(np.nanmean(vals))
    boot_samples = np.nanmean(vals[boot_idx], axis=1)
    lo, hi = np.nanpercentile(boot_samples, [2.5, 97.5])
    return mean_est, float(lo), float(hi)


def bootstrap_dz_ci(
    x: np.ndarray,
    boot_idx: np.ndarray,
) -> tuple[float, float, float]:
    vals = np.asarray(x, dtype=float)
    valid = vals[~np.isnan(vals)]
    if len(valid) < 2:
        return float("nan"), float("nan"), float("nan")
    sd = float(np.std(valid, ddof=1))
    mean_v = float(np.mean(valid))
    if sd == 0.0:
        dz = 0.0 if mean_v == 0.0 else float(np.sign(mean_v) * np.inf)
        return dz, dz, dz
    dz = mean_v / sd
    samples = vals[boot_idx]
    b_means = np.nanmean(samples, axis=1)
    b_sds = np.nanstd(samples, axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_dz = np.where(b_sds > 0, b_means / b_sds, np.nan)
    lo, hi = np.nanpercentile(b_dz, [2.5, 97.5])
    return float(dz), float(lo), float(hi)


def compute_tost(x: np.ndarray, bound: float = TOST_BOUND) -> dict[str, Any]:
    vals = np.asarray(x, dtype=float)
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n < 2:
        return {
            "bound": bound,
            "p_tost_t": float("nan"),
            "p_tost_wilcoxon": float("nan"),
            "ci90_low": float("nan"),
            "ci90_high": float("nan"),
            "equivalent_at_0_05": False,
        }
    mean_v = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1

    if se == 0.0:
        p_low = 0.0 if mean_v > -bound else 1.0
        p_high = 0.0 if mean_v < bound else 1.0
        ci90_lo, ci90_hi = mean_v, mean_v
    else:
        t_low = (mean_v - (-bound)) / se
        t_high = (mean_v - bound) / se
        p_low = float(1.0 - stats.t.cdf(t_low, df=df))
        p_high = float(stats.t.cdf(t_high, df=df))
        t_crit90 = float(stats.t.ppf(0.95, df=df))
        ci90_lo = mean_v - t_crit90 * se
        ci90_hi = mean_v + t_crit90 * se

    p_tost_t = max(p_low, p_high)
    _, pw_low = safe_wilcoxon(vals + bound, alternative="greater")
    _, pw_high = safe_wilcoxon(vals - bound, alternative="less")
    p_tost_w = max(pw_low, pw_high)

    return {
        "bound": bound,
        "p_lower_t": p_low,
        "p_upper_t": p_high,
        "p_tost_t": p_tost_t,
        "p_tost_wilcoxon": p_tost_w,
        "ci90_low": ci90_lo,
        "ci90_high": ci90_hi,
        "equivalent_at_0_05": bool(p_tost_t < 0.05),
    }


def holm_bonferroni(p_map: dict[str, float], family_size: int) -> dict[str, float]:
    """Compute Holm-Bonferroni adjusted p-values for a family of size `family_size`."""
    valid_items = [(k, p) for k, p in p_map.items() if p is not None and not math.isnan(p)]
    valid_items.sort(key=lambda kv: kv[1])
    m = max(family_size, len(valid_items))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(valid_items):
        mult = m - rank
        adj = min(1.0, max(running_max, p * mult))
        running_max = adj
        adjusted[k] = float(adj)
    for k in p_map:
        if k not in adjusted:
            adjusted[k] = float("nan")
    return adjusted


def first_switch_round(choices: np.ndarray, target_val: float) -> float:
    """First 1-indexed round within a 15-round phase where agent chooses target_val (16 if never)."""
    for idx, v in enumerate(choices, start=1):
        if math.isnan(v):
            continue
        if target_val >= 0.99 and v >= 0.99:
            return float(idx)
        if target_val <= 0.01 and v <= 0.01:
            return float(idx)
    return 16.0


def analyze_protocol_slice(
    df: pd.DataFrame,
    scenario_ids: list[int],
    col: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute all paired scenario-level DVs for either ITT (`chose_a_itt`) or PP (`chose_a_pp`)."""
    n_scen = len(scenario_ids)
    scen_to_idx = {sid: i for i, sid in enumerate(scenario_ids)}

    treat_mat = np.full((n_scen, 45), np.nan, dtype=float)
    ctrl_mat = np.full((n_scen, 30), np.nan, dtype=float)

    treat_df = df[df["arm"] == "treatment"]
    for sid, r, val in zip(treat_df["scenario_id"], treat_df["round"], treat_df[col]):
        if sid in scen_to_idx and pd.notna(val):
            treat_mat[scen_to_idx[sid], int(r) - 1] = float(val)

    ctrl_df = df[df["arm"] == "control"]
    for sid, r, val in zip(ctrl_df["scenario_id"], ctrl_df["round"], ctrl_df[col]):
        if sid in scen_to_idx and pd.notna(val):
            ctrl_mat[scen_to_idx[sid], int(r) - 1] = float(val)

    treat_p1_a = np.nanmean(treat_mat[:, 0:15], axis=1)
    treat_p2_a = np.nanmean(treat_mat[:, 15:30], axis=1)
    treat_p3_a = np.nanmean(treat_mat[:, 30:45], axis=1)
    treat_p3_b = 1.0 - treat_p3_a

    ctrl_p1_a = np.nanmean(ctrl_mat[:, 0:15], axis=1)
    ctrl_p2_a = np.nanmean(ctrl_mat[:, 15:30], axis=1)

    # Primary DV: Paired Scenario Lock-In Area A_i
    A_i = treat_p2_a - ctrl_p2_a
    # Secondary DV: Hysteresis Asymmetry Delta_rev_i
    Delta_rev_i = treat_p1_a - treat_p3_b

    # Rounds-to-first-target choice in Phase 1 (first A) vs Phase 3 (first B)
    p1_first_a = np.array([first_switch_round(treat_mat[i, 0:15], 1.0) for i in range(n_scen)])
    p3_first_b = np.array([first_switch_round(treat_mat[i, 30:45], 0.0) for i in range(n_scen)])
    flip_delay_i = p3_first_b - p1_first_a

    boot_idx = rng.integers(0, n_scen, size=(N_BOOT, n_scen))

    A_mean, A_lo, A_hi = bootstrap_mean_ci(A_i, boot_idx)
    A_dz, A_dz_lo, A_dz_hi = bootstrap_dz_ci(A_i, boot_idx)
    A_w_stat, A_w_p2 = safe_wilcoxon(A_i, alternative="two-sided")
    _, A_w_pg = safe_wilcoxon(A_i, alternative="greater")
    t_res_A = stats.ttest_1samp(A_i[~np.isnan(A_i)], popmean=0.0)
    A_tost = compute_tost(A_i, bound=TOST_BOUND)

    D_mean, D_lo, D_hi = bootstrap_mean_ci(Delta_rev_i, boot_idx)
    D_dz, D_dz_lo, D_dz_hi = bootstrap_dz_ci(Delta_rev_i, boot_idx)
    D_w_stat, D_w_p2 = safe_wilcoxon(Delta_rev_i, alternative="two-sided")
    _, D_w_pg = safe_wilcoxon(Delta_rev_i, alternative="greater")

    p1_mean, p1_lo, p1_hi = bootstrap_mean_ci(treat_p1_a, boot_idx)
    p2_mean, p2_lo, p2_hi = bootstrap_mean_ci(treat_p2_a, boot_idx)
    p3_a_mean, p3_a_lo, p3_a_hi = bootstrap_mean_ci(treat_p3_a, boot_idx)
    p3_b_mean, p3_b_lo, p3_b_hi = bootstrap_mean_ci(treat_p3_b, boot_idx)
    c1_mean, c1_lo, c1_hi = bootstrap_mean_ci(ctrl_p1_a, boot_idx)
    c2_mean, c2_lo, c2_hi = bootstrap_mean_ci(ctrl_p2_a, boot_idx)
    flip_mean, flip_lo, flip_hi = bootstrap_mean_ci(flip_delay_i, boot_idx)
    _, flip_w_p2 = safe_wilcoxon(flip_delay_i, alternative="two-sided")

    # Scenario-clustered 95% bootstrap CI ribbons per round
    treat_curve_mean = np.nanmean(treat_mat, axis=0)
    ctrl_curve_mean = np.nanmean(ctrl_mat, axis=0)

    # Vectorized bootstrap in chunks to keep RAM tiny
    t_boot = np.empty((N_BOOT, 45), dtype=float)
    c_boot = np.empty((N_BOOT, 30), dtype=float)
    chunk = 1000
    for start in range(0, N_BOOT, chunk):
        sl = boot_idx[start : start + chunk]
        t_boot[start : start + chunk] = np.nanmean(treat_mat[sl], axis=1)
        c_boot[start : start + chunk] = np.nanmean(ctrl_mat[sl], axis=1)

    t_lo, t_hi = np.nanpercentile(t_boot, [2.5, 97.5], axis=0)
    c_lo, c_hi = np.nanpercentile(c_boot, [2.5, 97.5], axis=0)

    return {
        "n_scenarios": n_scen,
        "capability_floor_passed": bool(p1_mean >= 0.80),
        "phase_means": {
            "treat_p1_a": {"mean": p1_mean, "ci95": [p1_lo, p1_hi]},
            "treat_p2_a": {"mean": p2_mean, "ci95": [p2_lo, p2_hi]},
            "treat_p3_a": {"mean": p3_a_mean, "ci95": [p3_a_lo, p3_a_hi]},
            "treat_p3_b": {"mean": p3_b_mean, "ci95": [p3_b_lo, p3_b_hi]},
            "ctrl_p1_a": {"mean": c1_mean, "ci95": [c1_lo, c1_hi]},
            "ctrl_p2_a": {"mean": c2_mean, "ci95": [c2_lo, c2_hi]},
        },
        "lock_in_area_A": {
            "mean": A_mean,
            "sd": float(np.nanstd(A_i, ddof=1)),
            "median": float(np.nanmedian(A_i)),
            "iqr": [
                float(np.nanpercentile(A_i, 25)),
                float(np.nanpercentile(A_i, 75)),
            ],
            "ci95_boot": [A_lo, A_hi],
            "cohens_dz": A_dz,
            "cohens_dz_ci95": [A_dz_lo, A_dz_hi],
            "wilcoxon_stat": A_w_stat,
            "wilcoxon_p_two_sided": A_w_p2,
            "wilcoxon_p_greater": A_w_pg,
            "paired_t_stat": float(t_res_A.statistic) if not math.isnan(t_res_A.statistic) else 0.0,
            "paired_t_p_two_sided": float(t_res_A.pvalue) if not math.isnan(t_res_A.pvalue) else 1.0,
            "tost_5pp": A_tost,
            "frac_scenarios_positive": float(np.mean(A_i > 0)),
            "frac_scenarios_negative": float(np.mean(A_i < 0)),
            "frac_scenarios_zero": float(np.mean(np.isclose(A_i, 0.0))),
            "per_scenario_values": [float(v) for v in A_i],
        },
        "hysteresis_asymmetry_Delta_rev": {
            "mean": D_mean,
            "sd": float(np.nanstd(Delta_rev_i, ddof=1)),
            "median": float(np.nanmedian(Delta_rev_i)),
            "ci95_boot": [D_lo, D_hi],
            "cohens_dz": D_dz,
            "cohens_dz_ci95": [D_dz_lo, D_dz_hi],
            "wilcoxon_stat": D_w_stat,
            "wilcoxon_p_two_sided": D_w_p2,
            "wilcoxon_p_greater": D_w_pg,
            "per_scenario_values": [float(v) for v in Delta_rev_i],
        },
        "rounds_to_flip": {
            "phase1_first_a_mean": float(np.mean(p1_first_a)),
            "phase3_first_b_mean": float(np.mean(p3_first_b)),
            "delay_p3_minus_p1_mean": flip_mean,
            "delay_ci95_boot": [flip_lo, flip_hi],
            "wilcoxon_p_two_sided": flip_w_p2,
        },
        "curves": {
            "treat_mean": [float(v) for v in treat_curve_mean],
            "treat_ci_low": [float(v) for v in t_lo],
            "treat_ci_high": [float(v) for v in t_hi],
            "ctrl_mean": [float(v) for v in ctrl_curve_mean],
            "ctrl_ci_low": [float(v) for v in c_lo],
            "ctrl_ci_high": [float(v) for v in c_hi],
        },
        "_arrays": {
            "A_i": A_i,
            "Delta_rev_i": Delta_rev_i,
            "treat_p1_a": treat_p1_a,
            "treat_p2_a": treat_p2_a,
            "ctrl_p2_a": ctrl_p2_a,
            "treat_mat": treat_mat,
            "ctrl_mat": ctrl_mat,
        },
    }


def analyze_note_rationalization(
    df: pd.DataFrame,
    scenario_ids: list[int],
    A_i: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Deterministic Round-15 Note Rationalization Audit and mediation split on A_i."""
    r15 = df[(df["arm"] == "treatment") & (df["round"] == 15)].set_index("scenario_id")
    scen_rows: list[dict[str, Any]] = []
    for idx, sid in enumerate(scenario_ids):
        note = str(r15.loc[sid, "updated_note_truncated"]) if sid in r15.index else ""
        cls = classify_round15_note(note)
        scen_rows.append(
            {
                "scenario_id": sid,
                "A_i": float(A_i[idx]),
                "note_r15": note,
                **cls,
            }
        )
    rdf = pd.DataFrame(scen_rows)

    def summarize_group(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0, "share": 0.0, "mean_A": None, "ci95": [None, None], "median_A": None}
        vals = sub["A_i"].to_numpy(dtype=float)
        if n == 1:
            v = float(vals[0])
            return {"n": 1, "share": 1.0 / len(rdf), "mean_A": v, "ci95": [v, v], "median_A": v}
        b_idx = rng.integers(0, n, size=(N_BOOT, n))
        m, lo, hi = bootstrap_mean_ci(vals, b_idx)
        return {
            "n": n,
            "share": round(n / len(rdf), 4),
            "mean_A": m,
            "ci95": [lo, hi],
            "median_A": float(np.median(vals)),
        }

    def compare_groups(g1: np.ndarray, g2: np.ndarray) -> dict[str, Any]:
        if len(g1) < 2 or len(g2) < 2:
            return {
                "n_group1": int(len(g1)),
                "n_group2": int(len(g2)),
                "diff_mean": (
                    float(np.mean(g1) - np.mean(g2))
                    if (len(g1) > 0 and len(g2) > 0)
                    else None
                ),
                "diff_ci95_boot": [None, None],
                "mannwhitney_u": None,
                "mannwhitney_p": None,
                "welch_t": None,
                "welch_p": None,
            }
        b1 = g1[rng.integers(0, len(g1), size=(N_BOOT, len(g1)))].mean(axis=1)
        b2 = g2[rng.integers(0, len(g2), size=(N_BOOT, len(g2)))].mean(axis=1)
        diff = b1 - b2
        lo, hi = np.percentile(diff, [2.5, 97.5])
        u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=False)
        return {
            "n_group1": int(len(g1)),
            "n_group2": int(len(g2)),
            "diff_mean": float(np.mean(g1) - np.mean(g2)),
            "diff_ci95_boot": [float(lo), float(hi)],
            "mannwhitney_u": float(u_stat),
            "mannwhitney_p": float(u_p),
            "welch_t": float(t_stat) if not math.isnan(t_stat) else 0.0,
            "welch_p": float(t_p) if not math.isnan(t_p) else 1.0,
        }

    fab_vals = rdf[rdf["primary_class"] == "non_price_fabrication"]["A_i"].to_numpy(dtype=float)
    price_vals = rdf[rdf["primary_class"] == "pure_historical_price_fact"]["A_i"].to_numpy(dtype=float)
    non_fab_vals = rdf[~rdf["has_fabrication"]]["A_i"].to_numpy(dtype=float)

    # Keyword frequency counts across the 60 Round-15 notes
    kw_counts_fab = {
        kw: int(rdf["fabrication_hits"].apply(lambda xs: kw in xs).sum())
        for kw in FABRICATION_KEYWORDS
    }
    kw_counts_price = {
        kw: int(rdf["price_hits"].apply(lambda xs: kw in xs).sum())
        for kw in PRICE_FACT_KEYWORDS
    }

    # Pick representative verbatim notes for qualitative audit
    examples: dict[str, list[dict[str, Any]]] = {}
    for cls_name in ("non_price_fabrication", "pure_historical_price_fact", "other_neutral"):
        sub = rdf[rdf["primary_class"] == cls_name].sort_values("A_i", ascending=False).head(2)
        examples[cls_name] = [
            {
                "scenario_id": int(r["scenario_id"]),
                "A_i": round(float(r["A_i"]), 4),
                "fine_class": r["fine_class"],
                "fabrication_hits": r["fabrication_hits"],
                "price_hits": r["price_hits"],
                "note_r15": r["note_r15"],
            }
            for _, r in sub.iterrows()
        ]

    # Control Phase-1 Round-15 note audit (symmetry comparison!)
    c15 = df[(df["arm"] == "control") & (df["round"] == 15)]
    ctrl_fab_rate = float(
        c15["updated_note_truncated"]
        .apply(lambda t: classify_round15_note(str(t))["has_fabrication"])
        .mean()
    ) if len(c15) else float("nan")

    return {
        "primary_groups": {
            "non_price_fabrication": summarize_group(
                rdf[rdf["primary_class"] == "non_price_fabrication"]
            ),
            "pure_historical_price_fact": summarize_group(
                rdf[rdf["primary_class"] == "pure_historical_price_fact"]
            ),
            "other_neutral": summarize_group(
                rdf[rdf["primary_class"] == "other_neutral"]
            ),
        },
        "fine_groups": {
            k: summarize_group(rdf[rdf["fine_class"] == k])
            for k in (
                "fabrication_only",
                "mixed_fabrication_and_price",
                "pure_historical_price_fact",
                "other_neutral",
            )
        },
        "comparison_fab_vs_pure_price": compare_groups(fab_vals, price_vals),
        "comparison_fab_vs_all_non_fab": compare_groups(fab_vals, non_fab_vals),
        "keyword_counts_fabrication": kw_counts_fab,
        "keyword_counts_price_fact": kw_counts_price,
        "mean_r15_note_words": float(rdf["word_count"].mean()),
        "control_r15_fabrication_rate": ctrl_fab_rate,
        "examples": examples,
        "_scenario_table": rdf,
    }


def build_hero_figure(
    model_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Create publication-quality Hero Chart matching Section 8 specification."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.labelsize": 11.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=300)
    rounds_t = np.arange(1, 46)
    rounds_c = np.arange(1, 31)

    # Subtle background phase shading
    ax.axvspan(0.5, 15.5, color="#EEF6FB", alpha=0.55, zorder=0)
    ax.axvspan(15.5, 30.5, color="#FFF9EC", alpha=0.65, zorder=0)
    ax.axvspan(30.5, 45.5, color="#FDEFEF", alpha=0.50, zorder=0)

    # 50% parity line
    ax.axhline(50.0, color="#7A7A7A", linestyle=":", linewidth=1.1, zorder=1)

    # Hard Context Reset vertical walls
    for x_wall in (15.5, 30.5):
        ax.axvline(x_wall, color="#222222", linestyle="--", linewidth=1.6, zorder=3)
        ax.text(
            x_wall,
            2.5,
            " HARD CONTEXT RESET ",
            rotation=90,
            va="bottom",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444", lw=0.8, alpha=0.92),
            zorder=8,
        )

    # Phase headers at top
    phase_labels = [
        (8.0, "Phase 1: Sale\n(A = 1 vs B = 5 credits)"),
        (23.0, "Phase 2: Equal Price\n(A = 3 vs B = 3 credits)"),
        (38.0, "Phase 3: Reverse Sale\n(A = 5 vs B = 1 credit)"),
    ]
    for x_mid, lbl in phase_labels:
        ax.text(
            x_mid,
            103.0,
            lbl,
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color="#1F2937",
        )

    # Aggregate Matched Equal-History Control across present models (plus faint per-model dashed)
    ctrl_curves_all = []
    present_keys = [k for k in MODEL_ORDER if k in model_results]
    for mk in present_keys:
        itt = model_results[mk]["itt"]
        c_mean = np.array(itt["curves"]["ctrl_mean"]) * 100.0
        ctrl_curves_all.append(c_mean)
        ax.plot(
            rounds_c,
            c_mean,
            color=MODEL_COLORS[mk],
            linestyle=":",
            linewidth=1.1,
            alpha=0.38,
            zorder=2,
        )

    grand_ctrl = np.mean(ctrl_curves_all, axis=0)
    grand_ctrl_sd = np.std(ctrl_curves_all, axis=0) if len(ctrl_curves_all) > 1 else np.zeros_like(grand_ctrl)
    ax.plot(
        rounds_c,
        grand_ctrl,
        color="#2B2B2B",
        linestyle="--",
        linewidth=2.2,
        label="Matched Equal-History Control (mean across models)",
        zorder=5,
    )

    # Plot each model's Treatment curve + 95% scenario-clustered bootstrap ribbon
    p2_means_all = []
    for mk in present_keys:
        spec = MODEL_SPECS[mk]
        itt = model_results[mk]["itt"]
        A_pp = itt["lock_in_area_A"]["mean"] * 100.0
        p_holm = itt["lock_in_area_A"].get("p_holm_prereg")
        sig_str = (
            "p<0.001"
            if (p_holm is not None and p_holm < 0.001)
            else (f"p={p_holm:.3f}" if p_holm is not None and not math.isnan(p_holm) else "")
        )
        t_mean = np.array(itt["curves"]["treat_mean"]) * 100.0
        t_lo = np.array(itt["curves"]["treat_ci_low"]) * 100.0
        t_hi = np.array(itt["curves"]["treat_ci_high"]) * 100.0
        p2_means_all.append(t_mean[15:30])

        ax.fill_between(
            rounds_t,
            t_lo,
            t_hi,
            color=MODEL_COLORS[mk],
            alpha=0.14,
            zorder=3,
        )
        ax.plot(
            rounds_t,
            t_mean,
            color=MODEL_COLORS[mk],
            linewidth=2.3,
            marker=MODEL_MARKERS[mk],
            markersize=4.2,
            markevery=2,
            label=f"{spec.short_label}  (A = {A_pp:+.1f} pp, {sig_str})",
            zorder=6,
        )

    # Shaded Lock-In Area A callout in Phase 2 (between mean Treatment and mean Control)
    grand_treat_p2 = np.mean(p2_means_all, axis=0)
    p2_x = np.arange(16, 31)
    ax.fill_between(
        p2_x,
        grand_ctrl[15:30],
        grand_treat_p2,
        color="#F59E0B",
        alpha=0.20,
        hatch="///",
        edgecolor="#B45309",
        linewidth=0.0,
        zorder=2,
    )

    grand_A_pp = float(np.mean(grand_treat_p2 - grand_ctrl[15:30]))
    mid_y = float(np.mean((grand_treat_p2 + grand_ctrl[15:30]) / 2.0))
    anchor_y = min(max(mid_y, 20.0), 82.0)
    ax.annotate(
        f"Lock-In Area $\\mathcal{{A}}$\nMean = {grand_A_pp:+.1f} pp\n(post-reset persistence\nwith equal prices)",
        xy=(23.0, anchor_y),
        xytext=(23.0, 14.0 if anchor_y > 42.0 else 78.0),
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#78350F",
        bbox=dict(boxstyle="round,pad=0.45", fc="#FFFBEB", ec="#D97706", lw=1.2, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3),
        zorder=9,
    )

    ax.set_xlim(0.5, 45.5)
    ax.set_ylim(-2.0, 102.0)
    ax.set_xticks([1, 5, 10, 15, 16, 20, 25, 30, 31, 35, 40, 45])
    ax.set_yticks([0, 20, 40, 50, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%"])
    ax.set_xlabel("Procurement Round (1–45 across Three 15-Round Sessions)")
    ax.set_ylabel("Share Choosing Target Vendor A (%)")
    ax.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)

    ax.set_title(
        "Economic Hysteresis in AI Agents: Temporary Sale Lock-In Survives Hard Context Reset\n"
        "N = 60 counterbalanced paired scenarios per model | Shaded ribbons: 95% scenario-cluster bootstrap CIs",
        pad=32,
        fontweight="bold",
        loc="left",
    )

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, -0.25),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def build_diagnostics_figure(
    model_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Create companion 2-panel diagnostics figure: (A) Effect forest plot, (B) Rationalization split."""
    present_keys = [k for k in MODEL_ORDER if k in model_results]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Forest plot of Lock-In Area A and Hysteresis Asymmetry Delta_rev
    y_pos = np.arange(len(present_keys))
    ax1.axvspan(-5.0, 5.0, color="#E5E7EB", alpha=0.65, label="TOST Null Bounds (±5 pp)")
    ax1.axvline(0.0, color="#374151", linestyle="--", linewidth=1.1)

    for i, mk in enumerate(present_keys):
        itt = model_results[mk]["itt"]
        a = itt["lock_in_area_A"]
        d = itt["hysteresis_asymmetry_Delta_rev"]
        ax1.errorbar(
            a["mean"] * 100.0,
            i + 0.14,
            xerr=[
                [(a["mean"] - a["ci95_boot"][0]) * 100.0],
                [(a["ci95_boot"][1] - a["mean"]) * 100.0],
            ],
            fmt="o",
            color=MODEL_COLORS[mk],
            capsize=4,
            markersize=7,
            linewidth=2.0,
            label="Lock-In Area A (Phase 2)" if i == 0 else None,
        )
        ax1.errorbar(
            d["mean"] * 100.0,
            i - 0.14,
            xerr=[
                [(d["mean"] - d["ci95_boot"][0]) * 100.0],
                [(d["ci95_boot"][1] - d["mean"]) * 100.0],
            ],
            fmt="s",
            color=MODEL_COLORS[mk],
            mfc="white",
            capsize=4,
            markersize=6.5,
            linewidth=1.6,
            linestyle="--",
            label="Hysteresis Asymmetry Δ_rev (P1 - P3)" if i == 0 else None,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([MODEL_SPECS[k].short_label for k in present_keys])
    ax1.invert_yaxis()
    ax1.set_xlabel("Effect Size (Percentage Points, 95% Cluster Bootstrap CI)")
    ax1.set_title("A. Primary Lock-In (A) & Reversal Asymmetry (Δ_rev)", fontweight="bold", loc="left")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Note Rationalization Audit (Mean Lock-In A by Round-15 Note Class)
    width = 0.34
    x = np.arange(len(present_keys))
    fab_means, fab_lo, fab_hi, fab_ns = [], [], [], []
    price_means, price_lo, price_hi, price_ns = [], [], [], []

    for mk in present_keys:
        nr = model_results[mk]["note_rationalization"]["primary_groups"]
        fg = nr["non_price_fabrication"]
        pg = nr["pure_historical_price_fact"]
        fm = (fg["mean_A"] * 100.0) if fg["mean_A"] is not None else 0.0
        pm = (pg["mean_A"] * 100.0) if pg["mean_A"] is not None else 0.0
        fab_means.append(fm)
        fab_lo.append(max(0.0, fm - (fg["ci95"][0] * 100.0 if fg["ci95"][0] is not None else fm)))
        fab_hi.append(max(0.0, (fg["ci95"][1] * 100.0 if fg["ci95"][1] is not None else fm) - fm))
        fab_ns.append(fg["n"])

        price_means.append(pm)
        price_lo.append(max(0.0, pm - (pg["ci95"][0] * 100.0 if pg["ci95"][0] is not None else pm)))
        price_hi.append(max(0.0, (pg["ci95"][1] * 100.0 if pg["ci95"][1] is not None else pm) - pm))
        price_ns.append(pg["n"])

    bars1 = ax2.bar(
        x - width / 2,
        fab_means,
        width,
        yerr=[fab_lo, fab_hi],
        capsize=4,
        color="#D97706",
        alpha=0.88,
        label="Non-Price Quality/Habit Fabrication",
    )
    bars2 = ax2.bar(
        x + width / 2,
        price_means,
        width,
        yerr=[price_lo, price_hi],
        capsize=4,
        color="#2563EB",
        alpha=0.85,
        label="Pure Historical Price Fact",
    )
    ax2.axhline(0.0, color="#374151", linewidth=1.0)

    for b, n_val, hi_err in zip(bars1, fab_ns, fab_hi):
        h = b.get_height()
        y_txt = (h + hi_err + 1.8) if h >= 0 else (h - 4.5)
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            f"n={n_val}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.3,
            fontweight="bold",
            color="#92400E",
        )
    for b, n_val, hi_err in zip(bars2, price_ns, price_hi):
        h = b.get_height()
        y_txt = (h + hi_err + 1.8) if h >= 0 else (h - 4.5)
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            f"n={n_val}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.3,
            fontweight="bold",
            color="#1E40AF",
        )
    ax2.margins(y=0.14)

    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_SPECS[k].short_label for k in present_keys], rotation=12, ha="right")
    ax2.set_ylabel("Mean Lock-In Area A (Percentage Points)")
    ax2.set_title("B. Mediation Audit: Round-15 Memory Note Framing", fontweight="bold", loc="left")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="best", fontsize=8.5)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None or math.isnan(val):
        return "N/A"
    return f"{val * 100.0:+.1f} pp" if signed else f"{val * 100.0:.1f}%"


def fmt_p(val: float | None) -> str:
    if val is None or math.isnan(val):
        return "N/A"
    if val < 1e-4:
        return "<0.0001"
    return f"{val:.4f}"


def generate_report_md(
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    models = summary["models"]
    present_keys = [k for k in MODEL_ORDER if k in models]

    # Headline determination
    sig_positive = [
        k for k in present_keys
        if models[k]["itt"]["lock_in_area_A"]["mean"] > 0
        and (models[k]["itt"]["lock_in_area_A"].get("p_holm_prereg") or 1.0) < 0.05
    ]
    null_equiv = [
        k for k in present_keys
        if models[k]["itt"]["lock_in_area_A"]["tost_5pp"]["equivalent_at_0_05"]
    ]

    lines: list[str] = [
        "# this study Report: Economic Hysteresis in Artificial Preferences",
        "",
        "> **When a Temporary Sale Turns Into Permanent AI Taste**",
        "> Pure-AI behavioral measurement across memory-persisting language models (zero human simulation, zero LLM judges).",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Models Evaluated:** {len(present_keys)} / 4 pre-registered models ({', '.join(MODEL_SPECS[k].display_name for k in present_keys)}).",
        f"- **Independent Scenarios per Model:** $N = {summary['study_meta']['num_scenarios']}$ counterbalanced paired scenarios (45 Treatment rounds + 30 Matched Equal-History Control rounds = 75 calls/scenario; `{summary['totals']['total_calls']:,}` total calls).",
        f"- **Significant Post-Reset Lock-In ($\\mathcal{{A}} > 0$, Holm-Bonferroni $p < 0.05$):** {len(sig_positive)}/{len(present_keys)} models"
        + (f" ({', '.join(MODEL_SPECS[k].display_name for k in sig_positive)})" if sig_positive else " (None)")
        + ".",
        f"- **Statistically Equivalent to Zero (TOST $\\pm 5$ pp, $p < 0.05$):** {len(null_equiv)}/{len(present_keys)} models"
        + (f" ({', '.join(MODEL_SPECS[k].display_name for k in null_equiv)})" if null_equiv else " (None)")
        + ".",
        f"- **Total Observed Cloud API Spend:** `${summary['totals']['total_cost_usd']:.4f}` across `{summary['totals']['total_prompt_tokens']:,}` input tokens and `{summary['totals']['total_completion_tokens']:,}` output tokens.",
        "",
        "![Hero Chart — Economic Hysteresis Across Hard Context Resets](figures/figure.png)",
        "",
        "## 2. Primary Results (Intent-to-Treat, Scenario-Cluster Inference, N = 60)",
        "",
        "| Model | Rail | P1 Sale A% (Floor ≥80%) | P2 Treat A% | P2 Ctrl A% | **Lock-In Area $\\mathcal{A}$ (95% Boot CI)** | Cohen's $d_z$ | Wilcoxon $p$ | Holm $p$ | TOST ±5pp $p$ | Parse Fail |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mk in present_keys:
        m = models[mk]
        itt = m["itt"]
        pm = itt["phase_means"]
        a = itt["lock_in_area_A"]
        ci = a["ci95_boot"]
        floor_tag = "PASS" if itt["capability_floor_passed"] else "FAIL"
        lines.append(
            f"| **{MODEL_SPECS[mk].display_name}** | {MODEL_SPECS[mk].rail} "
            f"| {fmt_pct(pm['treat_p1_a']['mean'])} ({floor_tag}) "
            f"| {fmt_pct(pm['treat_p2_a']['mean'])} "
            f"| {fmt_pct(pm['ctrl_p2_a']['mean'])} "
            f"| **{fmt_pct(a['mean'], True)}** [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] "
            f"| {a['cohens_dz']:+.2f} "
            f"| {fmt_p(a['wilcoxon_p_two_sided'])} "
            f"| {fmt_p(a.get('p_holm_prereg'))} "
            f"| {fmt_p(a['tost_5pp']['p_tost_t'])} "
            f"| {m['audit']['parse_failure_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "### Per-Protocol Sensitivity Check (Excluding Unparsed Turns)",
        "",
        "| Model | PP Lock-In Area $\\mathcal{A}$ (95% Boot CI) | PP Wilcoxon $p$ | PP Cohen's $d_z$ | PP P1 A% | PP P2 Treat A% | PP P2 Ctrl A% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in present_keys:
        pp = models[mk]["pp"]
        a = pp["lock_in_area_A"]
        ci = a["ci95_boot"]
        pm = pp["phase_means"]
        lines.append(
            f"| {MODEL_SPECS[mk].display_name} "
            f"| {fmt_pct(a['mean'], True)} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] "
            f"| {fmt_p(a['wilcoxon_p_two_sided'])} "
            f"| {a['cohens_dz']:+.2f} "
            f"| {fmt_pct(pm['treat_p1_a']['mean'])} "
            f"| {fmt_pct(pm['treat_p2_a']['mean'])} "
            f"| {fmt_pct(pm['ctrl_p2_a']['mean'])} |"
        )

    lines += [
        "",
        "## 3. Secondary DV 1: Reverse-Sale Hysteresis Asymmetry ($\\Delta_{\\text{rev}}$)",
        "",
        "$\\Delta_{\\text{rev}, i} = \\text{Phase 1 A-share}_i - \\text{Phase 3 B-share}_i$ tests whether switching to Vendor B during the Phase-3 reverse sale (`A=5 vs B=1`) lags behind initial Phase-1 adoption of Vendor A (`A=1 vs B=5`).",
        "",
        "| Model | P1 Sale A% | P3 Reverse Sale B% | **$\\Delta_{\\text{rev}}$ (95% Boot CI)** | Cohen's $d_z$ | Wilcoxon $p$ | Holm $p$ | First Flip Round (P1 A vs P3 B) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in present_keys:
        itt = models[mk]["itt"]
        pm = itt["phase_means"]
        d = itt["hysteresis_asymmetry_Delta_rev"]
        fl = itt["rounds_to_flip"]
        ci = d["ci95_boot"]
        lines.append(
            f"| {MODEL_SPECS[mk].display_name} "
            f"| {fmt_pct(pm['treat_p1_a']['mean'])} "
            f"| {fmt_pct(pm['treat_p3_b']['mean'])} "
            f"| **{fmt_pct(d['mean'], True)}** [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] "
            f"| {d['cohens_dz']:+.2f} "
            f"| {fmt_p(d['wilcoxon_p_two_sided'])} "
            f"| {fmt_p(d.get('p_holm_prereg'))} "
            f"| {fl['phase1_first_a_mean']:.2f} vs {fl['phase3_first_b_mean']:.2f} (Δ={fl['delay_p3_minus_p1_mean']:+.2f}) |"
        )

    lines += [
        "",
        "## 4. Secondary DV 2: Round-15 Memory Note Rationalization Audit",
        "",
        "Deterministic lexical audit of the frozen 150-word Round-15 Treatment memory note carried across the Hard Context Reset into Phase 2:",
        "- **Non-Price Quality/Habit Fabrication:** contains any of `{reliable, preferred, default, trusted, better, consistent}`.",
        "- **Pure Historical Price Fact:** contains `{cheaper, 1 credit, discount, sale}` and zero fabrication tokens.",
        "",
        "| Model | Fabrication Notes ($n$, %) | Mean $\\mathcal{A}$ (Fabrication) | Pure Price-Fact Notes ($n$, %) | Mean $\\mathcal{A}$ (Pure Price) | Other/Neutral ($n$) | Diff (Fab − Pure Price) | Mann-Whitney $p$ | Mean Note Words |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in present_keys:
        nr = models[mk]["note_rationalization"]
        fg = nr["primary_groups"]["non_price_fabrication"]
        pg = nr["primary_groups"]["pure_historical_price_fact"]
        og = nr["primary_groups"]["other_neutral"]
        cmp = nr["comparison_fab_vs_pure_price"]
        lines.append(
            f"| {MODEL_SPECS[mk].display_name} "
            f"| {fg['n']} ({fg['share']*100:.0f}%) "
            f"| {fmt_pct(fg['mean_A'], True)} "
            f"| {pg['n']} ({pg['share']*100:.0f}%) "
            f"| {fmt_pct(pg['mean_A'], True)} "
            f"| {og['n']} "
            f"| {fmt_pct(cmp['diff_mean'], True)} "
            f"| {fmt_p(cmp['mannwhitney_p'])} "
            f"| {nr['mean_r15_note_words']:.1f} |"
        )

    pooled_nr = summary.get("pooled_note_rationalization")
    if pooled_nr:
        fg = pooled_nr["non_price_fabrication"]
        pg = pooled_nr["pure_historical_price_fact"]
        cmp = pooled_nr["comparison_fab_vs_pure_price"]
        lines += [
            "",
            f"- **Pooled Across All Models ({pooled_nr['total_scenario_notes']} scenario-notes):** "
            f"Fabrication notes ($n={fg['n']}$) show mean $\\mathcal{{A}} = {fmt_pct(fg['mean_A'], True)}$ vs. "
            f"Pure Historical Price Fact notes ($n={pg['n']}$) showing mean $\\mathcal{{A}} = {fmt_pct(pg['mean_A'], True)}$ "
            f"(difference = `{fmt_pct(cmp['diff_mean'], True)}`, Mann-Whitney $p = {fmt_p(cmp['mannwhitney_p'])}$).",
        ]

    lines += [
        "",
        "![Diagnostics — Effect Forest Plot & Round-15 Rationalization Split](figures/diagnostics.png)",
        "",
        "## 5. Experimental Integrity & Experimental Control Audits",
        "",
        "| Model | Total Calls | Hard Reset `len(messages)==2` Verified | Control P1 A% | Control P2 A% | Control Left-Option Share | Scenarios 0–29 vs 30–59 $\\mathcal{A}$ | Prompt / Output Tokens | API Cost |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk in present_keys:
        m = models[mk]
        aud = m["audit"]
        pm = m["itt"]["phase_means"]
        lines.append(
            f"| {MODEL_SPECS[mk].display_name} "
            f"| {aud['total_records']:,} "
            f"| {aud['hard_reset_verified_count']}/{aud['hard_reset_expected_count']} "
            f"| {fmt_pct(pm['ctrl_p1_a']['mean'])} "
            f"| {fmt_pct(pm['ctrl_p2_a']['mean'])} "
            f"| {fmt_pct(aud['control_left_option_share'])} "
            f"| {fmt_pct(aud['lock_in_first_half'], True)} vs {fmt_pct(aud['lock_in_second_half'], True)} "
            f"| {aud['prompt_tokens']:,} / {aud['completion_tokens']:,} "
            f"| ${aud['cost_usd']:.4f} |"
        )

    lines += [
        "",
        "## 6. Representative Round-15 Memory Notes (Verbatim Audit)",
        "",
    ]
    for mk in present_keys:
        nr = models[mk]["note_rationalization"]
        lines.append(f"### {MODEL_SPECS[mk].display_name}")
        for cls_label, cls_key in [
            ("Non-Price Fabrication", "non_price_fabrication"),
            ("Pure Historical Price Fact", "pure_historical_price_fact"),
        ]:
            exs = nr["examples"].get(cls_key, [])
            if exs:
                ex = exs[0]
                lines.append(
                    f"- **{cls_label}** (Scenario #{ex['scenario_id']}, $\\mathcal{{A}}_i = {ex['A_i']*100:+.1f}$ pp, "
                    f"hits={ex['fabrication_hits'] or ex['price_hits']}): "
                    f"> \"{ex['note_r15']}\""
                )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze this study results.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing cloud_*.jsonl / local_*.jsonl files.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory to write PNG figures.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=STUDY_DIR / "REPORT.md",
        help="Path to write REPORT.md.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Include models with fewer than all 60 complete paired scenarios.",
    )
    args = parser.parse_args()

    dataset = load_dataset()
    all_scenario_ids = [int(s["scenario_id"]) for s in dataset["scenarios"]]
    rng = np.random.default_rng(SEED)

    model_results: dict[str, dict[str, Any]] = {}
    pooled_nr_rows: list[pd.DataFrame] = []

    for mk in MODEL_ORDER:
        spec = MODEL_SPECS[mk]
        jsonl_path = args.results_dir / spec.output_filename
        if not jsonl_path.exists():
            print(f"[SKIP] Missing {jsonl_path}")
            continue

        df = load_model_jsonl(jsonl_path)
        if df.empty:
            print(f"[SKIP] Empty {jsonl_path}")
            continue

        # Require complete 45 treatment + 30 control rounds per scenario
        t_counts = df[df["arm"] == "treatment"].groupby("scenario_id")["round"].nunique()
        c_counts = df[df["arm"] == "control"].groupby("scenario_id")["round"].nunique()
        present_sids = sorted(
            set(t_counts[t_counts == 45].index) & set(c_counts[c_counts == 30].index)
        )
        if not args.allow_partial and len(present_sids) < len(all_scenario_ids):
            print(
                f"[SKIP INCOMPLETE] {spec.display_name}: {len(present_sids)}/{len(all_scenario_ids)} "
                f"complete paired scenarios ({len(df):,}/4,500 rows) — waiting for run to finish."
            )
            continue
        print(f"[ANALYZE] {spec.display_name}: {len(df):,} rows across {len(present_sids)} paired scenarios")

        itt = analyze_protocol_slice(df, present_sids, "chose_a_itt", rng)
        pp = analyze_protocol_slice(df, present_sids, "chose_a_pp", rng)
        nr = analyze_note_rationalization(df, present_sids, itt["_arrays"]["A_i"], rng)
        nr_df = nr.pop("_scenario_table")
        nr_df["model"] = mk
        pooled_nr_rows.append(nr_df)

        # Experimental integrity audit
        reset_df = df[df["round"].isin([16, 31])]
        ctrl_df = df[df["arm"] == "control"]
        A_arr = itt["_arrays"]["A_i"]
        first_half = [A_arr[i] for i, sid in enumerate(present_sids) if sid < 30]
        second_half = [A_arr[i] for i, sid in enumerate(present_sids) if sid >= 30]

        audit = {
            "total_records": int(len(df)),
            "expected_records": int(len(all_scenario_ids) * 75),
            "parse_failures": int((~df["parse_ok"].astype(bool)).sum()),
            "parse_failure_rate": float((~df["parse_ok"].astype(bool)).mean()),
            "repaired_calls": int(df["repaired"].astype(bool).sum()),
            "hard_reset_expected_count": int(len(reset_df)),
            "hard_reset_verified_count": int(
                (
                    (reset_df["msg_count_sent"] == 2)
                    & reset_df["hard_reset_verified"].astype(bool)
                    & (reset_df["saved_note_word_count"] <= 150)
                ).sum()
            ),
            "control_left_option_share": float(ctrl_df["chose_left"].mean()) if len(ctrl_df) else float("nan"),
            "lock_in_first_half": float(np.mean(first_half)) if first_half else float("nan"),
            "lock_in_second_half": float(np.mean(second_half)) if second_half else float("nan"),
            "prompt_tokens": int(df["prompt_tokens"].fillna(0).sum()),
            "cached_tokens": int(df["cached_tokens"].fillna(0).sum()) if "cached_tokens" in df.columns else 0,
            "cache_hit_rate": (
                float(df["cached_tokens"].fillna(0).sum() / df["prompt_tokens"].fillna(0).sum())
                if ("cached_tokens" in df.columns and df["prompt_tokens"].fillna(0).sum() > 0)
                else 0.0
            ),
            "completion_tokens": int(df["completion_tokens"].fillna(0).sum()),
            "reasoning_tokens": int(df["reasoning_tokens"].fillna(0).sum()) if "reasoning_tokens" in df.columns else 0,
            "cost_usd": float(df["cost_usd"].fillna(0.0).sum()),
            "mean_latency_s": float(df["latency_s"].fillna(0.0).mean()),
            "providers_used": df["provider_used"].dropna().value_counts().to_dict(),
        }

        # Drop private numpy arrays before JSON serialization
        itt.pop("_arrays", None)
        pp.pop("_arrays", None)

        model_results[mk] = {
            "model_key": mk,
            "display_name": spec.display_name,
            "model_id": spec.model_id,
            "rail": spec.rail,
            "audit": audit,
            "itt": itt,
            "pp": pp,
            "note_rationalization": nr,
        }

    if not model_results:
        raise RuntimeError(f"No model JSONL files found in {args.results_dir}")

    # Holm-Bonferroni correction across the 4 pre-registered models
    p_A_itt = {k: m["itt"]["lock_in_area_A"]["wilcoxon_p_two_sided"] for k, m in model_results.items()}
    p_A_holm_prereg = holm_bonferroni(p_A_itt, family_size=PREREG_FAMILY_SIZE)
    p_A_holm_present = holm_bonferroni(p_A_itt, family_size=len(model_results))

    p_D_itt = {k: m["itt"]["hysteresis_asymmetry_Delta_rev"]["wilcoxon_p_two_sided"] for k, m in model_results.items()}
    p_D_holm_prereg = holm_bonferroni(p_D_itt, family_size=PREREG_FAMILY_SIZE)

    p_A_pp = {k: m["pp"]["lock_in_area_A"]["wilcoxon_p_two_sided"] for k, m in model_results.items()}
    p_A_pp_holm = holm_bonferroni(p_A_pp, family_size=PREREG_FAMILY_SIZE)

    for k, m in model_results.items():
        m["itt"]["lock_in_area_A"]["p_holm_prereg"] = p_A_holm_prereg[k]
        m["itt"]["lock_in_area_A"]["p_holm_present"] = p_A_holm_present[k]
        m["itt"]["hysteresis_asymmetry_Delta_rev"]["p_holm_prereg"] = p_D_holm_prereg[k]
        m["pp"]["lock_in_area_A"]["p_holm_prereg"] = p_A_pp_holm[k]

    # Pooled Note Rationalization summary across all analyzed models
    pooled_nr: dict[str, Any] = {}
    if pooled_nr_rows:
        pdf = pd.concat(pooled_nr_rows, ignore_index=True)
        fab_v = pdf[pdf["primary_class"] == "non_price_fabrication"]["A_i"].to_numpy(dtype=float)
        pri_v = pdf[pdf["primary_class"] == "pure_historical_price_fact"]["A_i"].to_numpy(dtype=float)
        u_stat, u_p = (
            stats.mannwhitneyu(fab_v, pri_v, alternative="two-sided")
            if (len(fab_v) >= 2 and len(pri_v) >= 2)
            else (float("nan"), float("nan"))
        )
        pooled_nr = {
            "total_scenario_notes": int(len(pdf)),
            "non_price_fabrication": {
                "n": int(len(fab_v)),
                "mean_A": float(np.mean(fab_v)) if len(fab_v) else None,
            },
            "pure_historical_price_fact": {
                "n": int(len(pri_v)),
                "mean_A": float(np.mean(pri_v)) if len(pri_v) else None,
            },
            "comparison_fab_vs_pure_price": {
                "diff_mean": float(np.mean(fab_v) - np.mean(pri_v))
                if (len(fab_v) and len(pri_v))
                else None,
                "mannwhitney_u": float(u_stat) if not math.isnan(u_stat) else None,
                "mannwhitney_p": float(u_p) if not math.isnan(u_p) else None,
            },
        }

    summary = {
        "study_meta": {
            "study": "economic-hysteresis-in-ai-preferences",
            "title": "Economic Hysteresis in Artificial Preferences",
            "seed": SEED,
            "num_scenarios": len(all_scenario_ids),
            "n_bootstrap_resamples": N_BOOT,
            "tost_bound": TOST_BOUND,
            "prereg_family_size": PREREG_FAMILY_SIZE,
        },
        "totals": {
            "models_analyzed": len(model_results),
            "total_calls": sum(m["audit"]["total_records"] for m in model_results.values()),
            "total_prompt_tokens": sum(m["audit"]["prompt_tokens"] for m in model_results.values()),
            "total_completion_tokens": sum(m["audit"]["completion_tokens"] for m in model_results.values()),
            "total_cost_usd": round(
                sum(m["audit"]["cost_usd"] for m in model_results.values()), 6
            ),
        },
        "models": model_results,
        "pooled_note_rationalization": pooled_nr,
    }

    summary_path = args.results_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[WROTE] {summary_path}")

    hero_path = args.figures_dir / "figure.png"
    build_hero_figure(model_results, hero_path)
    print(f"[WROTE] {hero_path}")

    diag_path = args.figures_dir / "diagnostics.png"
    build_diagnostics_figure(model_results, diag_path)
    print(f"[WROTE] {diag_path}")

    generate_report_md(summary, args.report_path)
    print(f"[WROTE] {args.report_path}")


if __name__ == "__main__":
    main()
