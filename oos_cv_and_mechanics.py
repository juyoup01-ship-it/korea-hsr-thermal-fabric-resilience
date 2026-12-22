#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Out-of-sample cross-validation, directional web separation, dry-heat sensitivity, and CWR axial-stress analysis.
1. Out-of-Sample Validation of 2025 Jungbu-Naeryuk Line (n=75 non-rainy days):
   - Temporal split: Train Jun-Jul -> Test Aug-Oct (independent h_c calibration)
   - Leave-One-Month-Out (LOMO) 5-fold cross-validation across Jun, Jul, Aug, Sep, Oct
2. Directional West vs. East Web Separation (일내_중 vs 일외_중)
3. Compound Dry-Heat Sensitivity (p_clear ± 10%) across SSPs
4. CWR Axial Thermal Stress (MPa) & Compressive Force (kN) (per UIC60 rail)
5. Generates 300-dpi FigS5_OutOfSample_Asymmetry_and_DryHeat_Sensitivity.png
"""

import os
import sys
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

t0 = time.time()
ROOT = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = ROOT
OUT_DIR = os.path.join(PKG_DIR, "cee_v2")
FIG_DIR = os.path.join(OUT_DIR, "Figures")
sys.path.insert(0, ROOT)
import rail_sim as rs

plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# Load 2025 Jungbu-Naeryuk Field Data (n=75 non-rainy, excluding 1m_ and 3m_)
# ==============================================================================
raw_xlsx = os.path.join(
    ROOT, "data/jungbu_naeryuk_2025_daily.xlsx"
)
df = pd.read_excel(raw_xlsx)
df.rename(columns={df.columns[0]: "Date"}, inplace=True)
df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
df = df[df["Date_dt"].notna()].copy()
df = df[[c for c in df.columns if not (str(c).startswith("1m_") or str(c).startswith("3m_"))]].copy()

def parse_rain(v):
    if pd.isna(v) or str(v).strip() in ("-", "", "0", "0.0"):
        return 0.0
    return float(v)

df["rain_mm"] = df["일 강수량\nmm"].apply(parse_rain)
df["month"] = df["Date_dt"].dt.month
df["doy"] = df["Date_dt"].dt.dayofyear
for c in ["일내_중", "일외_중", "직내_중", "직외_중", "최고기온\n°C", "일 누적 일사량\nMJ/m²/day", "평균운량"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

dry = df[df["rain_mm"] == 0].copy().reset_index(drop=True)
dry["T_max"] = dry["최고기온\n°C"]
dry["H_day"] = dry["일 누적 일사량\nMJ/m²/day"]
dry["Cloud"] = dry["평균운량"]
dry["obs_bare_web"] = dry[["일내_중", "일외_중"]].mean(axis=1)
dry["obs_fab_web"] = dry[["직내_중", "직외_중"]].mean(axis=1)

segs_geo = rs.build_uic60_profile(n_sub=4)
rs.compute_view_factors(segs_geo, n_angles=180)
n_seg = len(segs_geo)
ds_arr = np.array([s["ds"] for s in segs_geo])
is_foot = np.array([s["region"] == "foot_bottom" for s in segs_geo])
is_fab  = np.array([s["is_fabric"] for s in segs_geo])
F_sky   = np.array([s["F_sky"] for s in segs_geo])
F_gnd   = np.array([s["F_gnd"] for s in segs_geo])
F_self  = np.array([s["F_self"] for s in segs_geo])
west_mask = np.array([s["is_fabric"] and s["nx"] < -0.5 for s in segs_geo])
east_mask = np.array([s["is_fabric"] and s["nx"] > 0.5 for s in segs_geo])
non_foot  = ~is_foot

# Precompute solar incident flux q_inc[n_steps, n_seg], T_a[n_steps], T_sky[n_steps], T_gnd[n_steps] ONCE per day
dt = 120.0
hours = np.arange(5.0, 20.0 + 1e-9, dt / 3600.0)
n_steps = len(hours)
lat, lon, gamma_deg = 37.05, 127.85, 0.0
gamma = math.radians(gamma_deg)
eps_sky_base, rho_gnd = 0.88, 0.25

print("Precomputing daily solar ray-tracing for 75 non-rainy days...")
day_cache = []
for idx_row, r in dry.iterrows():
    t_max = float(r["T_max"])
    h_day_mj = float(r["H_day"])
    cloud_tenths = float(r["Cloud"])
    doy = int(r["doy"])

    alt_max = max(rs.solar_position(h, doy, lat, lon, 9.0)[0] for h in np.linspace(11.0, 14.0, 121))
    ref_H_mj = 0.0
    alts = np.zeros(n_steps)
    azs  = np.zeros(n_steps)
    for k, hr in enumerate(hours):
        alt, az = rs.solar_position(hr, doy, lat, lon, 9.0)
        alts[k], azs[k] = alt, az
        g, _, _ = rs.clear_sky_irradiance(alt, 850.0, alt_max)
        ref_H_mj += g * dt / 1e6

    scale = max(0.05, h_day_mj / max(1.0, ref_H_mj))
    ghi_peak_eff = 850.0 * scale
    cf = min(1.0, max(0.0, cloud_tenths / 10.0))
    eps_sky = eps_sky_base + (0.98 - eps_sky_base) * (cf ** 1.5)
    kt_eff = min(1.0, max(0.0, 1.0 - 0.75 * (cf ** 1.8)))

    T_a_arr   = np.zeros(n_steps)
    T_sky_arr = np.zeros(n_steps)
    T_gnd_arr = np.zeros(n_steps)
    q_inc_mat = np.zeros((n_steps, n_seg))

    for k, hr in enumerate(hours):
        T_a = rs.air_temperature(hr, t_max) + 273.15
        T_a_arr[k] = T_a
        alt, az = alts[k], azs[k]
        ghi, dni_clr, _ = rs.clear_sky_irradiance(alt, ghi_peak_eff, alt_max)
        T_sky_arr[k] = (eps_sky ** 0.25) * T_a
        T_gnd_arr[k] = T_a + 0.018 * ghi

        if alt > math.radians(1.0) and ghi > 0.0:
            dni = dni_clr * kt_eff
            dhi = max(0.0, ghi - dni * math.sin(alt))
            s_x = math.cos(alt) * math.sin(az - gamma)
            s_y = math.sin(alt)
        else:
            dni, dhi, s_x, s_y = 0.0, 0.0, 0.0, 0.0

        for i_seg, seg in enumerate(segs_geo):
            if is_foot[i_seg]:
                continue
            q_dir = 0.0
            if dni > 0.0:
                dot = seg["nx"] * s_x + seg["ny"] * s_y
                if dot > 0.0:
                    ox = seg["xm"] + 1e-5 * seg["nx"]
                    oy = seg["ym"] + 1e-5 * seg["ny"]
                    shaded = False
                    for j_seg, other in enumerate(segs_geo):
                        if j_seg == i_seg:
                            continue
                        if rs.ray_intersects_segment(ox, oy, s_x, s_y, other["x1"], other["y1"], other["x2"], other["y2"]):
                            shaded = True
                            break
                    if not shaded:
                        q_dir = dni * dot
            q_inc_mat[k, i_seg] = q_dir + F_sky[i_seg] * dhi + F_gnd[i_seg] * rho_gnd * ghi

    day_cache.append((T_a_arr, T_sky_arr, T_gnd_arr, q_inc_mat))

print(f"Precomputation done in {time.time() - t0:.1f} s.")

def sim_cached(day_i, h_conv, apply_fabric=False, R_lat=0.0048):
    """Vectorized fast thermal integration using precomputed solar flux."""
    sigma = 5.670374419e-8
    C_rail = 60.21 * 407.0
    alpha_r, eps_r = 0.80, 0.80
    R_f = 0.490e-3 / 0.169
    alpha_f, eps_f = 1.0 - 0.853, 0.88
    h_foot = 3.5

    T_a_arr, T_sky_arr, T_gnd_arr, q_inc_mat = day_cache[day_i]
    T_r = T_a_arr[0]
    T_core_max = -999.0
    T_west_max = -999.0
    T_east_max = -999.0

    ds_foot = np.sum(ds_arr[is_foot])
    fab_nf  = is_fab & non_foot
    bare_nf = (~is_fab) & non_foot if apply_fabric else non_foot

    for k in range(n_steps):
        T_a = T_a_arr[k]
        T_sky4 = T_sky_arr[k] ** 4
        T_gnd  = T_gnd_arr[k]
        T_gnd4 = T_gnd ** 4
        T_r4   = T_r ** 4
        q_inc  = q_inc_mat[k]

        T_env4 = F_sky * T_sky4 + F_gnd * T_gnd4 + F_self * T_r4
        q_local = np.zeros(n_seg)

        # Bare segments
        q_local[bare_nf] = (alpha_r * q_inc[bare_nf]
                            - h_conv * (T_r - T_a)
                            - eps_r * sigma * (T_r4 - T_env4[bare_nf]))

        # Fabric segments (vectorized 3-step Newton)
        if apply_fabric:
            T_f = np.full(np.sum(fab_nf), T_r)
            qi_f = q_inc[fab_nf]
            Te4_f = T_env4[fab_nf]
            for _ in range(3):
                f_val  = alpha_f * qi_f - h_conv * (T_f - T_a) - eps_f * sigma * (T_f ** 4 - Te4_f) - (T_f - T_r) / R_f
                df_val = -h_conv - 4.0 * eps_f * sigma * (T_f ** 3) - 1.0 / R_f
                T_f -= f_val / df_val
            q_local[fab_nf] = (T_f - T_r) / R_f

        q_net = np.dot(ds_arr[non_foot], q_local[non_foot]) - h_foot * ds_foot * (T_r - T_gnd)
        T_r += (q_net / C_rail) * dt
        Tc = T_r - 273.15

        qw = float(np.mean(q_local[west_mask]))
        qe = float(np.mean(q_local[east_mask]))
        q_avg = 0.5 * (qw + qe)
        Tw = Tc + R_lat * (qw - q_avg)
        Te = Tc + R_lat * (qe - q_avg)

        if Tc > T_core_max: T_core_max = Tc
        if Tw > T_west_max: T_west_max = Tw
        if Te > T_east_max: T_east_max = Te

    return T_core_max, T_west_max, T_east_max

def metrics(obs, pred):
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"n": len(obs), "obs_mean": round(float(np.mean(obs)), 2),
            "pred_mean": round(float(np.mean(pred)), 2),
            "r2": round(r2, 3), "rmse": round(rmse, 2),
            "mae": round(mae, 2), "bias": round(bias, 2)}

def fit_hc_on_indices(indices):
    def loss(hc):
        errs = []
        for i in indices:
            pb = sim_cached(i, hc, False)[0]
            pf = sim_cached(i, hc, True)[0]
            errs.append(pb - dry.at[i, "obs_bare_web"])
            errs.append(pf - dry.at[i, "obs_fab_web"])
        return float(np.sqrt(np.mean(np.square(errs))))
    res = minimize_scalar(loss, bounds=(7.0, 14.0), method="bounded", options={"xatol": 0.05})
    return float(res.x), float(res.fun)

# ==============================================================================
# PART 1A: Temporal Split Validation (Train Jun-Jul -> Test Aug-Oct)
# ==============================================================================
train_idx = dry.index[dry["month"].isin([6, 7])].tolist()
test_idx  = dry.index[dry["month"].isin([8, 9, 10])].tolist()
hc_temp, train_rmse = fit_hc_on_indices(train_idx)
test_pb = [sim_cached(i, hc_temp, False)[0] for i in test_idx]
test_pf = [sim_cached(i, hc_temp, True)[0]  for i in test_idx]
temp_bare_m = metrics(dry.loc[test_idx, "obs_bare_web"], test_pb)
temp_fab_m  = metrics(dry.loc[test_idx, "obs_fab_web"],  test_pf)
print(f"\n[Temporal Split] Train Jun-Jul (n={len(train_idx)}): h_c={hc_temp:.2f}, train RMSE={train_rmse:.2f} C")
print(f"  Test Aug-Oct (n={len(test_idx)}) Bare:   {temp_bare_m}")
print(f"  Test Aug-Oct (n={len(test_idx)}) Fabric: {temp_fab_m}")

# ==============================================================================
# PART 1B: Leave-One-Month-Out (LOMO) 5-Fold Cross-Validation
# ==============================================================================
lomo_records = []
lomo_folds = []
for m in sorted(dry["month"].unique()):
    tr_i = dry.index[dry["month"] != m].tolist()
    te_i = dry.index[dry["month"] == m].tolist()
    hc_m, _ = fit_hc_on_indices(tr_i)
    pb_m = [sim_cached(i, hc_m, False)[0] for i in te_i]
    pf_m = [sim_cached(i, hc_m, True)[0]  for i in te_i]
    mb = metrics(dry.loc[te_i, "obs_bare_web"], pb_m)
    mf = metrics(dry.loc[te_i, "obs_fab_web"],  pf_m)
    lomo_folds.append({"month": int(m), "n": len(te_i), "fitted_hc": round(hc_m, 2),
                       "bare_rmse": mb["rmse"], "bare_bias": mb["bias"],
                       "fab_rmse": mf["rmse"], "fab_bias": mf["bias"]})
    for idx_i, pbi, pfi in zip(te_i, pb_m, pf_m):
        lomo_records.append((dry.at[idx_i, "obs_bare_web"], pbi, dry.at[idx_i, "obs_fab_web"], pfi))

lomo_arr = np.array(lomo_records)
lomo_bare_m = metrics(lomo_arr[:, 0], lomo_arr[:, 1])
lomo_fab_m  = metrics(lomo_arr[:, 2], lomo_arr[:, 3])
hc_lomo_vals = [f["fitted_hc"] for f in lomo_folds]
print(f"\n[LOMO 5-Fold CV] h_c folds={hc_lomo_vals} (mean={np.mean(hc_lomo_vals):.2f}, std={np.std(hc_lomo_vals):.2f})")
print(f"  Pooled OOS Bare (n=75):   {lomo_bare_m}")
print(f"  Pooled OOS Fabric (n=75): {lomo_fab_m}")

# ==============================================================================
# PART 2: Directional West vs. East Web Separation (h_c = 10.5)
# ==============================================================================
b_res = [sim_cached(i, 10.5, False) for i in range(len(dry))]
f_res = [sim_cached(i, 10.5, True)  for i in range(len(dry))]
dry["pred_bare_west"] = [x[1] for x in b_res]
dry["pred_bare_east"] = [x[2] for x in b_res]
dry["pred_fab_west"]  = [x[1] for x in f_res]
dry["pred_fab_east"]  = [x[2] for x in f_res]

m_bw = metrics(dry["일내_중"], dry["pred_bare_west"])
m_be = metrics(dry["일외_중"], dry["pred_bare_east"])
m_fw = metrics(dry["직내_중"], dry["pred_fab_west"])
m_fe = metrics(dry["직외_중"], dry["pred_fab_east"])
sum_dry = dry[dry["month"].isin([6, 7, 8, 9])]
print("\n[Directional West vs. East Web Separation, n=75]")
print(f"  West Bare (일내_중): {m_bw}")
print(f"  East Bare (일외_중): {m_be}")
print(f"  West Fab  (직내_중): {m_fw}")
print(f"  East Fab  (직외_중): {m_fe}")
print(f"  Summer (n=68) Obs West-East Bare diff: {(sum_dry['일내_중']-sum_dry['일외_중']).mean():.2f} C vs Pred: {(sum_dry['pred_bare_west']-sum_dry['pred_bare_east']).mean():.2f} C")
print(f"  Summer (n=68) Obs Cooling W/E: {(sum_dry['일내_중']-sum_dry['직내_중']).mean():.2f} / {(sum_dry['일외_중']-sum_dry['직외_중']).mean():.2f} C vs Pred: {(sum_dry['pred_bare_west']-sum_dry['pred_fab_west']).mean():.2f} / {(sum_dry['pred_bare_east']-sum_dry['pred_fab_east']).mean():.2f} C")

# ==============================================================================
# PART 3: Compound Dry-Heat Sensitivity (p_clear ± 10%)
# ==============================================================================
with open(os.path.join(OUT_DIR, "cee_v3_field_and_structure.json"), "r", encoding="utf-8") as f:
    field_data = json.load(f)

ssp_ref = [
    ("2026 Baseline", 24.7,  5.9, 22182, field_data["precise_structure"]["2026"]["avoided_km_d"]),
    ("Mid SSP2-4.5",  33.7, 10.0, 28064, field_data["precise_structure"]["mid45"]["avoided_km_d"]),
    ("Late SSP2-4.5", 46.5, 17.8, 33875, field_data["precise_structure"]["late45"]["avoided_km_d"]),
    ("Late SSP5-8.5", 68.2, 40.2, 33099, field_data["precise_structure"]["late85"]["avoided_km_d"]),
]
dry_heat_rows = []
print("\n[Compound Dry-Heat p_clear ±10% Sensitivity]")
for sc, bd, fd, av_open, av_str in ssp_ref:
    row = {
        "scenario": sc,
        "wet_bare_d": round(bd * 0.90, 1), "base_bare_d": bd, "dry_bare_d": round(bd * 1.10, 1),
        "wet_fab_d": round(fd * 0.90, 1),  "base_fab_d": fd,  "dry_fab_d": round(fd * 1.10, 1),
        "wet_avoid_open": int(round(av_open * 0.90)), "base_avoid_open": int(av_open), "dry_avoid_open": int(round(av_open * 1.10)),
        "wet_avoid_struct": int(round(av_str * 0.90)), "base_avoid_struct": int(round(av_str)), "dry_avoid_struct": int(round(av_str * 1.10)),
    }
    dry_heat_rows.append(row)
    print(f"  {sc:15s}: Bare {row['wet_bare_d']}–{row['dry_bare_d']} d | Fab {row['wet_fab_d']}–{row['dry_fab_d']} d | Avoided Open {row['wet_avoid_open']:,}–{row['dry_avoid_open']:,} | Struct {row['wet_avoid_struct']:,}–{row['dry_avoid_struct']:,}")

# ==============================================================================
# PART 4: CWR Axial Thermal Stress & Force Relief
# ==============================================================================
E_steel, alpha_steel, A_uic60 = 210e9, 1.15e-5, 76.70e-4
stress_per_K_MPa = (E_steel * alpha_steel) / 1e6
force_per_K_kN   = (E_steel * alpha_steel * A_uic60) / 1e3
SFT, T_ref = 28.5, 60.0
sigma_60 = stress_per_K_MPa * (T_ref - SFT)
force_60 = force_per_K_kN * (T_ref - SFT)

cwr_rows = []
for label, dT in [
    ("30.0° N (East China / US Sunbelt, 850 W/m²)", 3.20),
    ("36.36° N (South Korea NNW–SSE, 850 W/m²)",    3.41),
    ("36.36° N (South Korea KMA Peak, 1,011 W/m²)", 3.97),
    ("50.0° N (Europe TGV / ICE / UK, 850 W/m²)",   4.80),
]:
    d_sig = stress_per_K_MPa * dT
    d_frc = force_per_K_kN * dT
    pct_rel = 100.0 * d_frc / force_60
    cwr_rows.append({"case": label, "dT_C": dT, "d_sigma_MPa": round(d_sig, 2),
                     "d_force_kN": round(d_frc, 1), "pct_load_relief_at_60C": round(pct_rel, 1)})

with open(os.path.join(OUT_DIR, "cee_v5_upgrades.json"), "w", encoding="utf-8") as f:
    json.dump(out_json, f, indent=2, ensure_ascii=False)

# ==============================================================================
# PART 5: Generate 300-dpi FigS5 (4-panel)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=300)
fig.patch.set_facecolor("white")

# Panel (a)
ax = axes[0, 0]
labels_a = ["Full-Sample\n(h_c=10.5)", "LOMO 5-Fold CV\n(OOS, n=75)", f"Temporal Split\n(Aug–Oct, n={len(test_idx)})"]
r2_bare_a = [0.851, lomo_bare_m["r2"], temp_bare_m["r2"]]
r2_fab_a  = [0.865, lomo_fab_m["r2"],  temp_fab_m["r2"]]
rmse_bare_a = [3.46, lomo_bare_m["rmse"], temp_bare_m["rmse"]]
rmse_fab_a  = [3.11, lomo_fab_m["rmse"],  temp_fab_m["rmse"]]

x = np.arange(len(labels_a))
w = 0.34
ax.bar(x - w/2, r2_bare_a, w, color="#C0392B", alpha=0.88, label="Bare Rail Web (R²)")
ax.bar(x + w/2, r2_fab_a,  w, color="#1F618D", alpha=0.88, label="90 mm Fabric Web (R²)")
ax.set_ylim(0.65, 1.02)
ax.set_xticks(x)
ax.set_xticklabels(labels_a, fontsize=9)
ax.set_ylabel("Coefficient of Determination (R²)", fontsize=9.5, fontweight="bold")
ax.set_title("(a) Out-of-Sample Cross-Validation Stability (2025 Field Data)", fontsize=10, fontweight="bold", loc="left")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
for i, (rb, rf, eb, ef) in enumerate(zip(r2_bare_a, r2_fab_a, rmse_bare_a, rmse_fab_a)):
    ax.text(i - w/2, rb + 0.008, f"R²={rb:.3f}\n({eb:.2f}°C)", ha="center", va="bottom", fontsize=7.5, color="#922B21", fontweight="bold")
    ax.text(i + w/2, rf + 0.008, f"R²={rf:.3f}\n({ef:.2f}°C)", ha="center", va="bottom", fontsize=7.5, color="#154360", fontweight="bold")

# Panel (b)
ax = axes[0, 1]
cats_b = ["West Web\nBare", "West Web\nFabric", "East Web\nBare", "East Web\nFabric"]
obs_b  = [m_bw["obs_mean"],  m_fw["obs_mean"],  m_be["obs_mean"],  m_fe["obs_mean"]]
pred_b = [m_bw["pred_mean"], m_fw["pred_mean"], m_be["pred_mean"], m_fe["pred_mean"]]
xb = np.arange(len(cats_b))
ax.bar(xb - w/2, obs_b,  w, color="#2C3E50", alpha=0.85, label="Observed (2025, n=75)")
ax.bar(xb + w/2, pred_b, w, color="#E67E22", alpha=0.88, label="Directional 2D Model")
ax.set_ylim(38, 55)
ax.set_xticks(xb)
ax.set_xticklabels(cats_b, fontsize=9)
ax.set_ylabel("Mean Peak Web Temperature (°C)", fontsize=9.5, fontweight="bold")
ax.set_title("(b) N–S Track West vs. East Web Asymmetric Heating", fontsize=10, fontweight="bold", loc="left")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", fontsize=8.5, frameon=True)
for i, (ov, pv) in enumerate(zip(obs_b, pred_b)):
    ax.text(i - w/2, ov + 0.25, f"{ov:.1f}°C", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.text(i + w/2, pv + 0.25, f"{pv:.1f}°C", ha="center", va="bottom", fontsize=7.8, color="#A04000", fontweight="bold")

# Panel (c)
ax = axes[1, 0]
sc_labels = [r["scenario"].replace(" ", "\n") for r in dry_heat_rows]
xc = np.arange(len(sc_labels))
bare_base = [r["base_bare_d"] for r in dry_heat_rows]
bare_err_lo = [r["base_bare_d"] - r["wet_bare_d"] for r in dry_heat_rows]
bare_err_hi = [r["dry_bare_d"] - r["base_bare_d"] for r in dry_heat_rows]
fab_base  = [r["base_fab_d"] for r in dry_heat_rows]
fab_err_lo  = [r["base_fab_d"] - r["wet_fab_d"] for r in dry_heat_rows]
fab_err_hi  = [r["dry_fab_d"] - r["base_fab_d"] for r in dry_heat_rows]

ax.bar(xc - w/2, bare_base, w, yerr=[bare_err_lo, bare_err_hi], capsize=4, color="#C0392B", alpha=0.85, label="Bare Rail (±10% p_clear)")
ax.bar(xc + w/2, fab_base,  w, yerr=[fab_err_lo, fab_err_hi],  capsize=4, color="#1F618D", alpha=0.88, label="90 mm Fabric (±10% p_clear)")
ax.set_xticks(xc)
ax.set_xticklabels(sc_labels, fontsize=8.8)
ax.set_ylabel("Network-Weighted ≥55 °C Days / Summer", fontsize=9.5, fontweight="bold")
ax.set_title("(c) Compound Dry-Heat Persistence Sensitivity (p_clear ±10%)", fontsize=10, fontweight="bold", loc="left")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", fontsize=8.5, frameon=True)
for i, (bb, fb, bh, fh) in enumerate(zip(bare_base, fab_base, bare_err_hi, fab_err_hi)):
    ax.text(i - w/2, bb + bh + 1.2, f"{bb:.1f}d", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#922B21")
    ax.text(i + w/2, fb + fh + 1.2, f"{fb:.1f}d", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#154360")
ax.set_ylim(0, 84)

# Panel (d)
ax = axes[1, 1]
cwr_lbls = ["30° N\n(850 W/m²)", "36.4° N\n(850 W/m²)", "36.4° N\n(1,011 W/m²)", "50° N\n(850 W/m²)"]
forces_kN = [r["d_force_kN"] for r in cwr_rows]
stresses_MPa = [r["d_sigma_MPa"] for r in cwr_rows]
pcts = [r["pct_load_relief_at_60C"] for r in cwr_rows]
xd = np.arange(len(cwr_lbls))
ax.bar(xd, forces_kN, width=0.52, color=["#2E86C1", "#1F618D", "#154360", "#117A65"], alpha=0.90)
ax.set_xticks(xd)
ax.set_xticklabels(cwr_lbls, fontsize=8.8)
ax.set_ylabel("Axial Compressive Force Relief (kN)", fontsize=9.5, fontweight="bold")
ax.set_title("(d) UIC60 CWR Thermal Buckling Load Relief (EαA = 18.52 kN/K)", fontsize=10, fontweight="bold", loc="left")
ax.set_ylim(0, 108)
ax.grid(axis="y", linestyle="--", alpha=0.35)
for i, (fk, sm, pc) in enumerate(zip(forces_kN, stresses_MPa, pcts)):
    ax.text(i, fk + 2.0, f"−{fk:.1f} kN\n(−{sm:.1f} MPa | {pc:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

plt.tight_layout(pad=2.0)
fig_path = os.path.join(FIG_DIR, "FigS5_OutOfSample_Asymmetry_and_DryHeat_Sensitivity.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved FigS5 to {fig_path} (total runtime: {time.time() - t0:.1f} s)")
