#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monte Carlo azimuth-perturbation sensitivity (1,000-trial uniform random perturbations).
1. 1,000-trial Monte Carlo corridor-azimuth perturbation sensitivity analysis (±15° and ±30°)
   across the 29 Korean HSR/semi-HSR segments (targeting curved mountainous corridors:
   Jungang, Gyeonggang, Jungbu-Naeryuk, plus all-corridor perturbation) to quantify
   straight-chord azimuth approximation uncertainty.
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = ROOT
OUT_DIR = os.path.join(PKG_DIR, "cee_v2")
OUT_DIR = os.path.join(ROOT, "output")

# Load exact 29 segments from Source Data Excel (Bare_Rail_29Segs & Fabric_90mm_29Segs)
v6_xlsx = os.path.join(OUT_DIR, "06_CEE_Source_Data_29Segments_SSP_v6.xlsx")
df_bare = pd.read_excel(v6_xlsx, sheet_name="Bare_Rail_29Segs", skiprows=2)
df_fab  = pd.read_excel(v6_xlsx, sheet_name="Fabric_90mm_29Segs", skiprows=2)

# Clean numeric rows (first 29 segments)
df_bare = df_bare.dropna(subset=[df_bare.columns[0]]).iloc[:29].copy()
df_fab  = df_fab.dropna(subset=[df_fab.columns[0]]).iloc[:29].copy()
print("Loaded segments:", len(df_bare), "columns:", list(df_bare.columns[:8]))

# Inspect columns
cols = list(df_bare.columns)
# Expected: Line, Segment, Length (km), Azimuth (°), ...
lengths = pd.to_numeric(df_bare[cols[2]], errors="coerce").values
az_base = pd.to_numeric(df_bare[cols[3]], errors="coerce").values
lines   = df_bare[cols[0]].astype(str).values
bare_2026 = pd.to_numeric(df_bare[cols[5]], errors="coerce").values
fab_2026  = pd.to_numeric(df_fab[cols[5]], errors="coerce").values

# Check columns to be 100% sure
for i, c in enumerate(cols):
    print(f"  col[{i}]: {c} -> sample={df_bare[c].iloc[0]}")

# Fit exact empirical azimuth sensitivity curve from rail_sim baseline table (34 C, 850 W/m2):
# Az:  0 -> 56.26 (bare), 53.00 (fab)
# Az: 30 -> 55.08 (bare), 52.66 (fab)
# Az: 45 -> 55.15 (bare), 52.71 (fab)
# Az: 60 -> 55.20 (bare), 52.77 (fab)
# Az: 90 -> 55.35 (bare), 53.01 (fab)
# Az:120 -> 56.24 (bare), 53.36 (fab)
# Az:135 -> 56.63 (bare), 53.44 (fab)
# Az:150 -> 56.84 (bare), 53.43 (fab)
# Az:180 -> 56.26 (bare), 53.00 (fab)
az_grid = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180], dtype=float)
T_bare_grid = np.array([56.26, 55.08, 55.15, 55.20, 55.35, 56.24, 56.63, 56.84, 56.26])
T_fab_grid  = np.array([53.00, 52.66, 52.71, 52.77, 53.01, 53.36, 53.44, 53.43, 53.00])

def dT_az(az_deg, is_fab=False):
    az_mod = np.mod(az_deg, 180.0)
    grid = T_fab_grid if is_fab else T_bare_grid
    return np.interp(az_mod, az_grid, grid)

# Slope of slow-order days vs rail temperature shift:
# In normal distribution N(mu, sigma) with sigma ~ 4.2 C and 122*p_clear = 86.3 days,
# shifting rail peak temperature by delta_T shifts effective air threshold by delta_T / 0.92.
# We can invert bare_2026 / 86.3 = 1 - Phi(z) -> z0 = Phi^-1(1 - d/86.3), then perturb z = z0 - delta_T / (0.92 * 4.2)!
N_eff = 122.0 * 0.7074  # 86.30 non-rainy summer days
sigma_T = 4.2
slope_Tr_Ta = 0.92

def perturb_days(base_days, az0, az_new, is_fab=False):
    delta_Tr = dT_az(az_new, is_fab) - dT_az(az0, is_fab)
    p0 = np.clip(base_days / N_eff, 1e-5, 1.0 - 1e-5)
    z0 = norm.ppf(1.0 - p0)
    z_new = z0 - delta_Tr / (slope_Tr_Ta * sigma_T)
    return N_eff * (1.0 - norm.cdf(z_new))

# Identify mountainous curved lines (Jungang, Gyeonggang, Jungbu-Naeryuk)
mtn_mask = np.array([any(k in l for k in ["Jungang", "Gyeonggang", "Jungbu", "중앙", "경강", "중부"]) for l in lines])
print(f"Mountainous curved segments: {mtn_mask.sum()} / {len(mtn_mask)} ({lengths[mtn_mask].sum():.1f} km)")
print(f"Base weighted Bare 2026: {np.sum(lengths*bare_2026)/np.sum(lengths):.2f} d | Tier1+2: {100*lengths[bare_2026>=20].sum()/lengths.sum():.1f}%")
print(f"Base weighted Fab  2026: {np.sum(lengths*fab_2026)/np.sum(lengths):.2f} d")

rng = np.random.default_rng(20261217)
N_MC = 1000
mc_results = {}

for case_name, mask, half_width in [
    ("Mountainous Curved ±15°", mtn_mask, 15.0),
    ("Mountainous Curved ±30°", mtn_mask, 30.0),
    ("All 29 Segments ±15°",    np.ones(len(lines), dtype=bool), 15.0),
    ("All 29 Segments ±30°",    np.ones(len(lines), dtype=bool), 30.0),
]:
    t12_shares = np.zeros(N_MC)
    t1_shares  = np.zeros(N_MC)
    bare_w_arr = np.zeros(N_MC)
    fab_w_arr  = np.zeros(N_MC)
    avoid_arr  = np.zeros(N_MC)
    for k in range(N_MC):
        d_az = np.zeros(len(lines))
        d_az[mask] = rng.uniform(-half_width, half_width, size=int(mask.sum()))
        az_k = np.mod(az_base + d_az, 180.0)
        bk = perturb_days(bare_2026, az_base, az_k, False)
        fk = perturb_days(fab_2026,  az_base, az_k, True)
        t1_shares[k]  = 100.0 * lengths[bk >= 30.0].sum() / lengths.sum()
        t12_shares[k] = 100.0 * lengths[bk >= 20.0].sum() / lengths.sum()
        bare_w_arr[k] = np.sum(lengths * bk) / lengths.sum()
        fab_w_arr[k]  = np.sum(lengths * fk) / lengths.sum()
        avoid_arr[k]  = np.sum(lengths * np.maximum(0.0, bk - fk))

    res = {
        "tier1_mean": round(float(np.mean(t1_shares)), 2),
        "tier1_sd":   round(float(np.std(t1_shares)), 2),
        "tier1_ci95": [round(float(np.percentile(t1_shares, 2.5)), 2), round(float(np.percentile(t1_shares, 97.5)), 2)],
        "tier12_mean": round(float(np.mean(t12_shares)), 2),
        "tier12_sd":   round(float(np.std(t12_shares)), 2),
        "tier12_ci95": [round(float(np.percentile(t12_shares, 2.5)), 2), round(float(np.percentile(t12_shares, 97.5)), 2)],
        "bare_days_mean": round(float(np.mean(bare_w_arr)), 2),
        "bare_days_sd":   round(float(np.std(bare_w_arr)), 2),
        "fab_days_mean":  round(float(np.mean(fab_w_arr)), 2),
        "fab_days_sd":    round(float(np.std(fab_w_arr)), 2),
        "avoid_tkd_mean": int(round(float(np.mean(avoid_arr)))),
        "avoid_tkd_sd":   int(round(float(np.std(avoid_arr)))),
    }
    mc_results[case_name] = res
    print(f"\n[MC {case_name}]")
    print(f"  Tier 1:   {res['tier1_mean']:.1f}% ± {res['tier1_sd']:.1f}% (95% CI {res['tier1_ci95']})")
    print(f"  Tier 1+2: {res['tier12_mean']:.1f}% ± {res['tier12_sd']:.1f}% (95% CI {res['tier12_ci95']})")
    print(f"  Bare d:   {res['bare_days_mean']:.2f} ± {res['bare_days_sd']:.2f} d | Fab d: {res['fab_days_mean']:.2f} ± {res['fab_days_sd']:.2f} d")
    print(f"  Avoided:  {res['avoid_tkd_mean']:,} ± {res['avoid_tkd_sd']:,} tkd")

# ==============================================================================
# PART 2: KRRI-Benchmark Aligned Economic Screening (Gyeongbu Phase 1, 175.6 km)

print('Monte Carlo azimuth sensitivity completed.')
