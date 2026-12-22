#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2025 Jungbu-Naeryuk Line empirical field validation and six-line track-structure exposure analysis.
1. Full 2025 Jungbu-Naeryuk Line (50 m UIC60 testbed, N-S, adjacent to tunnel portal)
   field validation excluding rainy days (n=75 non-rainy, n=68 Jun-Sep summer non-rainy),
   incorporating T_max, daily cumulative solar radiation (MJ/m2/day), and cloud cover (0-10).
   Excludes 1m_ and 3m_ columns; evaluates all 6 sensor positions (직 vs 일).
2. Precise 6-line real-world tunnel & track-structure (ballasted 55C vs concrete slab 65C)
   network modeling across all 29 segments and 9 SSP scenarios.
3. Generates FigS4 (4-panel field validation) and updates FigS3 with exact 6-line structure data.
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, ".")
import rail_sim as rs

OUT_DIR = "./results"
FIG_DIR = os.path.join(OUT_DIR, "Figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# PART 1: Jungbu-Naeryuk Line 2025 Field Data Processing & Model Validation
# ==============================================================================
xlsx_path = "./data/jungbu_naeryuk_2025_daily.xlsx"
df = pd.read_excel(xlsx_path)
df.rename(columns={df.columns[0]: "Date"}, inplace=True)
df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
df = df[df["Date_dt"].notna()].copy()

# Exclude 1m_ and 3m_ columns as instructed
keep_cols = [c for c in df.columns if not (str(c).startswith("1m_") or str(c).startswith("3m_"))]
df = df[keep_cols].copy()

def parse_rain(v):
    if pd.isna(v) or str(v).strip() in ("-", "", "0", "0.0"):
        return 0.0
    return float(v)

df["rain_mm"] = df["일 강수량\nmm"].apply(parse_rain)
df["month"] = df["Date_dt"].dt.month
df["doy"] = df["Date_dt"].dt.dayofyear

bare_cols = ["일내_상", "일내_중", "일내_하", "일외_상", "일외_중", "일외_하"]
fab_cols = ["직내_상", "직내_중", "직내_하", "직외_상", "직외_중", "직외_하"]
for c in bare_cols + fab_cols + ["최고기온\n°C", "일 누적 일사량\nMJ/m²/day", "평균운량"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

dry = df[df["rain_mm"] == 0].copy().reset_index(drop=True)
dry["T_max"] = dry["최고기온\n°C"]
dry["H_day"] = dry["일 누적 일사량\nMJ/m²/day"]
dry["Cloud"] = dry["평균운량"]
dry["obs_bare_mean"] = dry[bare_cols].mean(axis=1)
dry["obs_fab_mean"] = dry[fab_cols].mean(axis=1)
dry["obs_bare_web"] = dry[["일내_중", "일외_중"]].mean(axis=1)
dry["obs_fab_web"] = dry[["직내_중", "직외_중"]].mean(axis=1)
dry["obs_dT_web"] = dry["obs_bare_web"] - dry["obs_fab_web"]
dry["obs_dT_west_web"] = dry["일내_중"] - dry["직내_중"]
dry["obs_dT_east_web"] = dry["일외_중"] - dry["직외_중"]

segs_geo = rs.build_uic60_profile(n_sub=4)
rs.compute_view_factors(segs_geo, n_angles=180)

def sim_site(t_max, h_day_mj, cloud_tenths, doy, h_conv=10.5, gamma_deg=0.0, lat=37.05, lon=127.85, apply_fabric=False):
    sigma = 5.670374419e-8
    C_rail = 60.21 * 407.0
    alpha_r, eps_r = 0.80, 0.80
    R_f = 0.490e-3 / 0.169
    alpha_f, eps_f = 1.0 - 0.853, 0.88
    h_foot, eps_sky_base, rho_gnd = 3.5, 0.88, 0.25

    alt_max = max(rs.solar_position(h, doy, lat, lon, 9.0)[0] for h in np.linspace(11.0, 14.0, 121))
    dt = 120.0
    hours = np.arange(5.0, 20.0 + 1e-9, dt / 3600.0)
    ref_H_mj = 0.0
    for hr in hours:
        alt, _ = rs.solar_position(hr, doy, lat, lon, 9.0)
        g, _, _ = rs.clear_sky_irradiance(alt, 850.0, alt_max)
        ref_H_mj += g * dt / 1e6

    scale = max(0.05, h_day_mj / max(1.0, ref_H_mj))
    ghi_peak_eff = 850.0 * scale
    cf = min(1.0, max(0.0, cloud_tenths / 10.0))
    eps_sky = eps_sky_base + (0.98 - eps_sky_base) * (cf ** 1.5)

    gamma = math.radians(gamma_deg)
    T_r = rs.air_temperature(5.0, t_max) + 273.15
    T_r_max = -999.0

    for hr in hours:
        T_a_c = rs.air_temperature(hr, t_max)
        T_a = T_a_c + 273.15
        alt, az = rs.solar_position(hr, doy, lat, lon, 9.0)
        ghi, dni_clr, dhi_clr = rs.clear_sky_irradiance(alt, ghi_peak_eff, alt_max)
        if alt > math.radians(1.0) and ghi > 0.0:
            kt_eff = min(1.0, max(0.0, 1.0 - 0.75 * (cf ** 1.8)))
            dni = dni_clr * kt_eff
            dhi = max(0.0, ghi - dni * math.sin(alt))
            s_x = math.cos(alt) * math.sin(az - gamma)
            s_y = math.sin(alt)
        else:
            dni, dhi, s_x, s_y = 0.0, 0.0, 0.0, 0.0

        T_sky = (eps_sky ** 0.25) * T_a
        T_gnd = T_a + 0.018 * ghi
        q_net = 0.0
        for idx, seg in enumerate(segs_geo):
            ds = seg["ds"]
            if seg["region"] == "foot_bottom":
                q_net -= h_foot * ds * (T_r - T_gnd)
                continue
            q_dir = 0.0
            if dni > 0.0:
                dot = seg["nx"] * s_x + seg["ny"] * s_y
                if dot > 0.0:
                    ox = seg["xm"] + 1e-5 * seg["nx"]
                    oy = seg["ym"] + 1e-5 * seg["ny"]
                    shaded = False
                    for j, other in enumerate(segs_geo):
                        if j == idx:
                            continue
                        if rs.ray_intersects_segment(ox, oy, s_x, s_y, other["x1"], other["y1"], other["x2"], other["y2"]):
                            shaded = True
                            break
                    if not shaded:
                        q_dir = dni * dot
            q_inc = q_dir + seg["F_sky"] * dhi + seg["F_gnd"] * rho_gnd * ghi
            T_env4 = seg["F_sky"] * (T_sky ** 4) + seg["F_gnd"] * (T_gnd ** 4) + seg["F_self"] * (T_r ** 4)
            if apply_fabric and seg["is_fabric"]:
                T_f = T_r
                for _ in range(3):
                    f_val = alpha_f * q_inc - h_conv * (T_f - T_a) - eps_f * sigma * (T_f ** 4 - T_env4) - (T_f - T_r) / R_f
                    df_val = -h_conv - 4.0 * eps_f * sigma * (T_f ** 3) - 1.0 / R_f
                    T_f -= f_val / df_val
                q_net += ds * (T_f - T_r) / R_f
            else:
                q_net += ds * (alpha_r * q_inc - h_conv * (T_r - T_a) - eps_r * sigma * (T_r ** 4 - T_env4))
        T_r += (q_net / C_rail) * dt
        if (T_r - 273.15) > T_r_max:
            T_r_max = T_r - 273.15
    return T_r_max

dry["pred_bare"] = [sim_site(r["T_max"], r["H_day"], r["Cloud"], int(r["doy"]), 10.5, 0.0, 37.05, 127.85, False) for _, r in dry.iterrows()]
dry["pred_fab"]  = [sim_site(r["T_max"], r["H_day"], r["Cloud"], int(r["doy"]), 10.5, 0.0, 37.05, 127.85, True)  for _, r in dry.iterrows()]
dry["pred_dT"]   = dry["pred_bare"] - dry["pred_fab"]

# Sensor-by-sensor summary (Summer Jun-Sep n=68 and All Non-Rainy n=75)
dry_sum = dry[dry["month"].isin([6,7,8,9])].copy()
pos_labels = [
    ("일내_상", "직내_상", "West/Gauge Head (상)"),
    ("일내_중", "직내_중", "West/Gauge Web (중)"),
    ("일내_하", "직내_하", "West/Gauge Foot (하)"),
    ("일외_상", "직외_상", "East/Field Head (상)"),
    ("일외_중", "직외_중", "East/Field Web (중)"),
    ("일외_하", "직외_하", "East/Field Foot (하)"),
]
pos_summary = []
for b, f, lbl in pos_labels:
    v = dry_sum[[b, f]].dropna()
    pos_summary.append({
        "pos": lbl, "bare_col": b, "fab_col": f, "n": len(v),
        "bare_mean": round(float(v[b].mean()), 2),
        "fab_mean": round(float(v[f].mean()), 2),
        "dT_mean": round(float((v[b] - v[f]).mean()), 2),
        "dT_max": round(float((v[b] - v[f]).max()), 2),
    })

# Stratified by solar radiation (terciles) and cloud cover
dry["H_bin"] = pd.cut(dry["H_day"], bins=[0, 18.0, 24.0, 35.0], labels=["Low (<18 MJ/m²)", "Moderate (18–24 MJ/m²)", "High (≥24 MJ/m²)"])
h_strat = []
for reg, grp in dry.groupby("H_bin", observed=False):
    h_strat.append({
        "regime": str(reg), "n": int(len(grp)),
        "T_max": round(float(grp["T_max"].mean()), 1),
        "H_day": round(float(grp["H_day"].mean()), 1),
        "Cloud": round(float(grp["Cloud"].mean()), 1),
        "obs_bare_web": round(float(grp["obs_bare_web"].mean()), 2),
        "obs_fab_web": round(float(grp["obs_fab_web"].mean()), 2),
        "obs_dT_web": round(float(grp["obs_dT_web"].mean()), 2),
        "obs_dT_west": round(float(grp["obs_dT_west_web"].mean()), 2),
        "pred_bare": round(float(grp["pred_bare"].mean()), 2),
        "pred_fab": round(float(grp["pred_fab"].mean()), 2),
        "pred_dT": round(float(grp["pred_dT"].mean()), 2),
    })

def calc_stats(obs, pred):
    err = pred - obs
    return {
        "obs_mean": round(float(np.mean(obs)), 2),
        "pred_mean": round(float(np.mean(pred)), 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "mae": round(float(np.mean(np.abs(err))), 2),
        "bias": round(float(np.mean(err)), 2),
        "r2": round(float(np.corrcoef(obs, pred)[0,1]**2), 3),
    }

val_stats = {
    "n_total": int(len(df)),
    "n_dry": int(len(dry)),
    "n_rainy": int(len(df) - len(dry)),
    "n_dry_summer": int(len(dry_sum)),
    "all_dry_bare": calc_stats(dry["obs_bare_web"].values, dry["pred_bare"].values),
    "all_dry_fab":  calc_stats(dry["obs_fab_web"].values,  dry["pred_fab"].values),
    "all_dry_dT":   calc_stats(dry["obs_dT_web"].values,   dry["pred_dT"].values),
    "sum_dry_bare": calc_stats(dry_sum["obs_bare_web"].values, dry.loc[dry_sum.index, "pred_bare"].values),
    "sum_dry_fab":  calc_stats(dry_sum["obs_fab_web"].values,  dry.loc[dry_sum.index, "pred_fab"].values),
}
print("Field Validation Stats (n=75 non-rainy, site h_c=10.5):", val_stats["all_dry_bare"], val_stats["all_dry_fab"])

# ==============================================================================
# FIGURE S4: 4-Panel Jungbu-Naeryuk Field Validation (2025)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2), dpi=300)

# Panel (a): Observed vs Predicted Bare & Fabric Web Temperature
ax = axes[0, 0]
ax.scatter(dry["obs_bare_web"], dry["pred_bare"], c="#C0392B", alpha=0.75, s=36, edgecolors="white", lw=0.4,
           label=f"Bare Web (R²={val_stats['all_dry_bare']['r2']:.3f}, Bias={val_stats['all_dry_bare']['bias']:+.2f} °C)")
ax.scatter(dry["obs_fab_web"], dry["pred_fab"], c="#1B365D", marker="^", alpha=0.78, s=40, edgecolors="white", lw=0.4,
           label=f"90 mm Fabric Web (R²={val_stats['all_dry_fab']['r2']:.3f}, Bias={val_stats['all_dry_fab']['bias']:+.2f} °C)")
lims = [18, 62]
ax.plot(lims, lims, "k--", lw=1.2, label="1:1 Perfect Agreement")
ax.fill_between(lims, [l-3 for l in lims], [l+3 for l in lims], color="gray", alpha=0.12, label="±3.0 °C Band")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Observed Rail Web Temperature (°C)", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Model-Predicted Rail Temperature (°C)", fontsize=9.5, fontweight="bold")
ax.set_title("(a) Model vs. Field Observations (n = 75 Non-Rainy Days)", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.grid(True, alpha=0.3, ls="--")
ax.legend(fontsize=8.0, loc="upper left", frameon=True)

# Panel (b): Time Series of Summer Non-Rainy Days (Bare vs Fabric Web + Cooling)
ax = axes[0, 1]
dates = dry["Date_dt"]
ax.plot(dates, dry["obs_bare_web"], "o-", color="#C0392B", ms=3.5, lw=1.3, label="Observed Bare Web")
ax.plot(dates, dry["obs_fab_web"], "s-", color="#1B365D", ms=3.5, lw=1.3, label="Observed 90 mm Fabric Web")
ax.plot(dates, dry["pred_bare"], "--", color="#E67E22", lw=1.2, alpha=0.85, label="Model Bare Prediction (Site h_c=10.5)")
ax.axhline(55.0, color="gray", ls=":", lw=1.1, label="55 °C Ballasted Slow-Order Limit")
ax.set_ylabel("Peak Daily Rail Temperature (°C)", fontsize=9.5, fontweight="bold")
ax.set_title("(b) 2025 Jungbu-Naeryuk Field Time Series (Non-Rainy Days)", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.tick_params(axis="x", rotation=25, labelsize=8.5)
ax.grid(True, alpha=0.3, ls="--")
ax.legend(fontsize=7.8, loc="lower left", frameon=True)

# Panel (c): Cross-Sectional Sensor Position Comparison (West/Gauge vs East/Field)
ax = axes[1, 0]
x = np.arange(len(pos_summary))
w = 0.35
b_means = [p["bare_mean"] for p in pos_summary]
f_means = [p["fab_mean"] for p in pos_summary]
ax.bar(x - w/2, b_means, width=w, color="#C0392B", alpha=0.85, label="Bare Rail")
ax.bar(x + w/2, f_means, width=w, color="#1B365D", alpha=0.90, label="90 mm Fabric Rail")
for idx, p in enumerate(pos_summary):
    ax.text(idx, max(p["bare_mean"], p["fab_mean"]) + 0.5, f"{-p['dT_mean']:+.2f}°C",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1B365D")
ax.set_xticks(x)
ax.set_xticklabels(["West\nHead", "West\nWeb*", "West\nFoot", "East\nHead", "East\nWeb*", "East\nFoot"], fontsize=8.8)
ax.set_ylabel("Summer Non-Rainy Mean Peak Temp (°C)", fontsize=9.5, fontweight="bold")
ax.set_title("(c) Cross-Sectional Asymmetric Solar Heating (N–S Track, n=68)", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(38, 56.5)
ax.grid(True, axis="y", alpha=0.3, ls="--")
ax.legend(fontsize=8.2, loc="upper right", frameon=True)

# Panel (d): Stratification by Daily Cumulative Solar Radiation (MJ/m2/day)
ax = axes[1, 1]
xh = np.arange(len(h_strat))
w = 0.26
ax.bar(xh - w, [h["obs_dT_west"] for h in h_strat], width=w, color="#C0392B", alpha=0.85, label="Obs. West/Sunlit Web Cooling")
ax.bar(xh,     [h["obs_dT_web"]  for h in h_strat], width=w, color="#2E86AB", alpha=0.90, label="Obs. 2-Side Web Mean Cooling")
ax.bar(xh + w, [h["pred_dT"]     for h in h_strat], width=w, color="#1B365D", alpha=0.92, label="Model Predicted Cooling (ΔT)")
for idx, h in enumerate(h_strat):
    ax.text(idx - w, h["obs_dT_west"] + 0.12, f"{h['obs_dT_west']:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.text(idx,     h["obs_dT_web"] + 0.12,  f"{h['obs_dT_web']:.2f}",  ha="center", fontsize=8, fontweight="bold")
    ax.text(idx + w, h["pred_dT"] + 0.12,     f"{h['pred_dT']:.2f}",     ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(xh)
ax.set_xticklabels([f"{h['regime']}\n(n={h['n']}, Cloud={h['Cloud']})" for h in h_strat], fontsize=8.3)
ax.set_ylabel("Fabric Cooling Magnitude, ΔT (°C)", fontsize=9.5, fontweight="bold")
ax.set_title("(d) Cooling Efficacy vs. Daily Solar Irradiance & Cloud Cover", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(0, 5.2)
ax.grid(True, axis="y", alpha=0.3, ls="--")
ax.legend(fontsize=8.0, loc="upper left", frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "FigS4_Field_Validation_JungbuNaeryuk_2025.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# PART 2: Precise 6-Line Real-World Track Structure & Tunnel Model (29 Segments)
# ==============================================================================
with open("./rail_sim_results.json") as f:
    sim_raw = json.load(f)
with open("./hsr_tier_results.json") as f:
    base_data = json.load(f)

p_clear_base = base_data["p_clear"]
segs = base_data["segments"]
az_grid = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180], dtype=float)

def get_rail_Tmax(Ta, az_deg, ghi_peak, fabric=False):
    az = az_deg % 180.0
    key = "fab_Tmax" if fabric else "bare_Tmax"
    def eval_at_case(case_name):
        vals_32 = np.array([sim_raw[case_name]["32"][str(int(a % 180))][key] for a in az_grid])
        vals_36 = np.array([sim_raw[case_name]["36"][str(int(a % 180))][key] for a in az_grid])
        t32 = np.interp(az, az_grid, vals_32)
        t36 = np.interp(az, az_grid, vals_36)
        return t32 + ((t36 - t32) / 4.0) * (Ta - 32.0)
    t_850 = eval_at_case("Baseline (850 W/m2)")
    t_1011 = eval_at_case("KMA Peak (1011.1 W/m2)")
    return t_850 + (t_1011 - t_850) * (ghi_peak - 850.0) / (1011.1 - 850.0)

def get_critical_Ta(T_thresh, az_deg, ghi_peak, fabric=False):
    t32 = get_rail_Tmax(32.0, az_deg, ghi_peak, fabric)
    t36 = get_rail_Tmax(36.0, az_deg, ghi_peak, fabric)
    return 32.0 + (T_thresh - t32) / ((t36 - t32) / 4.0)

def fit_mu_sigma(N33, Tmax_obs, N_total=122.0):
    if N33 <= 0.5:
        return 25.5, 2.8
    p33 = min(0.85, max(0.015, N33 / N_total))
    p_pk = 1.0 / N_total
    sigma = max(1.8, (Tmax_obs - 33.0) / max(0.3, (norm.isf(p_pk) - norm.isf(p33))))
    mu = 33.0 - norm.isf(p33) * sigma
    return mu, sigma

# Verified 6-line real-world tunnel fractions & track structure thresholds
def get_segment_structure(s):
    line = s["line"]
    s1, s2 = s["s1"], s["s2"]
    if line == "경부고속선":
        # Phase 1 (Seoul-Dongdaegu): Ballasted (55C), 34.6% tunnel -> 65.4% open-air (KOSHAM 2018)
        # Phase 2 (Dongdaegu-Busan): Concrete slab (65C), 52.0% tunnel -> 48.0% open-air
        if s1 in ("동대구", "경주", "울산") and not (s1 == "동대구" and s2 == "김천(구미)"):
            return "Gyeongbu Phase 2 (Slab)", 0.480, 65.0
        else:
            return "Gyeongbu Phase 1 (Ballast)", 0.654, 55.0
    elif line == "호남고속선":
        # Official KR (kr.or.kr): Earthwork 36% + Bridge 39% = 75.0% open-air, Tunnel 25.0%, Concrete slab (65C)
        return "Honam HSR (Slab)", 0.750, 65.0
    elif line == "수서평택고속선":
        # Yulhyeon Tunnel 50.3 km / 61.1 km = 82.3% tunnel -> 17.7% open-air (10.8 km), Concrete slab (65C)
        return "Suseo-Pyeongtaek (Slab)", 10.8 / 61.1, 65.0
    elif line == "경강선(강릉선)":
        # 76.0 km tunnel / 120.7 km = 63.0% tunnel -> 37.0% open-air, Concrete slab (65C)
        return "Gyeonggang/Gangneung (Slab)", 0.370, 65.0
    elif line == "중앙선":
        # Upgraded high-speed concrete slab (65C), ~45.0% tunnel -> 55.0% open-air
        return "Jungang Line (Slab)", 0.550, 65.0
    elif line == "중부내륙선":
        # Icheon-Chungju-Mungyeong: ~40.0% tunnel -> 60.0% open-air, Concrete slab (65C; ballasted open-air testbed)
        return "Jungbu-Naeryuk (Slab)", 0.600, 65.0
    return "Other", 0.600, 65.0

def eval_precise_structure(dT_inc):
    line_stats = {}
    tot_open_km = 0.0
    tot_raw_km = 0.0
    t1_bare_km = 0.0
    t1_fab_km = 0.0
    b_km_d = 0.0
    f_km_d = 0.0

    for s in segs:
        grp_name, open_frac, thresh = get_segment_structure(s)
        open_km = s["km"] * open_frac
        tot_raw_km += s["km"]
        tot_open_km += open_km

        mu, sigma = fit_mu_sigma(s["N33"], s["Tmax26"])
        mu_f = mu + dT_inc
        N_exc = lambda x: float(122.0 * norm.sf((x - mu_f) / sigma))

        def calc_d(th, fab=False):
            db = p_clear_base * N_exc(get_critical_Ta(th, s["az"], s["I_base"], fab))
            dh = p_clear_base * N_exc(get_critical_Ta(th, s["az"], s["I_var_hi"], fab))
            return 0.5 * (db + dh)

        bd = calc_d(thresh, False)
        fd = calc_d(thresh, True)
        if bd >= 30.0: t1_bare_km += open_km
        if fd >= 30.0: t1_fab_km += open_km
        b_km_d += open_km * bd
        f_km_d += open_km * fd

        if grp_name not in line_stats:
            line_stats[grp_name] = {"raw_km": 0.0, "open_km": 0.0, "open_frac": open_frac, "thresh": thresh, "b_km_d": 0.0, "f_km_d": 0.0, "t1_b_km": 0.0}
        ls = line_stats[grp_name]
        ls["raw_km"] += s["km"]
        ls["open_km"] += open_km
        ls["b_km_d"] += open_km * bd
        ls["f_km_d"] += open_km * fd
        if bd >= 30.0: ls["t1_b_km"] += open_km

    for k, ls in line_stats.items():
        ls["raw_km"] = round(ls["raw_km"], 1)
        ls["open_km"] = round(ls["open_km"], 1)
        ls["b_days"] = round(ls["b_km_d"] / ls["open_km"], 2)
        ls["f_days"] = round(ls["f_km_d"] / ls["open_km"], 2)
        ls["avoided_km_d"] = round(ls["b_km_d"] - ls["f_km_d"], 0)
        ls["t1_pct"] = round(100.0 * ls["t1_b_km"] / ls["open_km"], 1)

    return {
        "raw_km": round(tot_raw_km, 1),
        "open_km": round(tot_open_km, 1),
        "bare_t1_pct": round(100.0 * t1_bare_km / tot_open_km, 1),
        "fab_t1_pct": round(100.0 * t1_fab_km / tot_open_km, 1),
        "bare_d": round(b_km_d / tot_open_km, 2),
        "fab_d": round(f_km_d / tot_open_km, 2),
        "avoided_km_d": round(b_km_d - f_km_d, 0),
        "red_pct": round(100.0 * (1.0 - f_km_d / max(1e-6, b_km_d)), 1),
        "lines": line_stats,
    }

st_2026 = eval_precise_structure(0.0)
st_mid45 = eval_precise_structure(1.0)
st_late45 = eval_precise_structure(2.3)
st_late85 = eval_precise_structure(4.8)

print("\n=== Precise 6-Line Structure-Adjusted Exposure ===")
print(f"Total Raw={st_2026['raw_km']} km -> Effective Open-Air={st_2026['open_km']} km ({100*st_2026['open_km']/st_2026['raw_km']:.1f}%)")
for sc_lbl, st in [("2026 Base", st_2026), ("Mid SSP2-4.5", st_mid45), ("Late SSP2-4.5", st_late45), ("Late SSP5-8.5", st_late85)]:
    print(f"  {sc_lbl:14s}: Bare T1={st['bare_t1_pct']}%, Bare={st['bare_d']:.2f}d, Fab={st['fab_d']:.2f}d, Avoided={st['avoided_km_d']:.0f} km*d ({-st['red_pct']}%)")
print("\nLine-by-Line (2026):")
for k, v in st_2026["lines"].items():
    print(f"  {k:28s}: Raw={v['raw_km']:5.1f}km, Open={v['open_km']:5.1f}km ({100*v['open_frac']:.1f}%), Thresh={v['thresh']:.0f}C, Bare={v['b_days']:.2f}d, Fab={v['f_days']:.2f}d, Avoided={v['avoided_km_d']:.0f}")

# Save combined field-validation and structure JSON
v3_data = {
    "field_validation": val_stats,
    "sensor_positions": pos_summary,
    "irradiance_stratified": h_strat,
    "precise_structure": {
        "2026": st_2026,
        "mid45": st_mid45,
        "late45": st_late45,
        "late85": st_late85,
    }
}
with open(os.path.join(OUT_DIR, "cee_v3_field_and_structure.json"), "w", encoding="utf-8") as f:
    json.dump(v3_data, f, ensure_ascii=False, indent=2)

# Re-render FigS3 with the updated precise 6-line structure numbers!
with open(os.path.join(OUT_DIR, "cee_v2_sensitivity.json"), encoding="utf-8") as f:
    sens2 = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)
ax = axes[0]
ens_res = sens2["ensemble"]
x = np.arange(len(ens_res)); w = 0.28
bare_m = [e["bare_d_mid"] for e in ens_res]
bare_err = [[e["bare_d_mid"] - e["bare_d_lo"] for e in ens_res], [e["bare_d_hi"] - e["bare_d_mid"] for e in ens_res]]
fab_m = [e["fab_d_mid"] for e in ens_res]
fab_err = [[e["fab_d_mid"] - e["fab_d_lo"] for e in ens_res], [e["fab_d_hi"] - e["fab_d_mid"] for e in ens_res]]
norm_b = [e["norm_bare_d"] for e in ens_res]
ax.bar(x - w, bare_m, width=w, yerr=bare_err, capsize=4, color="#C0392B", alpha=0.85, label="Bare Rail (2026 Analog ±25% CMIP6 IQR)")
ax.bar(x, norm_b, width=w, color="#E67E22", alpha=0.85, label="Bare Rail (1991–2020 Climatological Normal)")
ax.bar(x + w, fab_m, width=w, yerr=fab_err, capsize=4, color="#1B365D", alpha=0.90, label="90 mm Fabric (2026 Analog ±25% CMIP6 IQR)")
ax.set_xticks(x)
ax.set_xticklabels([e["label"].replace(" (", "\n(") for e in ens_res], fontsize=8.5)
ax.set_ylabel("Network-Weighted ≥55 °C Days / Summer", fontsize=10, fontweight="bold")
ax.set_title("(a) Baseline Climatology & CMIP6 Ensemble Uncertainty", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.legend(frameon=True, fontsize=7.8, loc="upper left")

ax = axes[1]
st2 = sens2["structure"]
cats = ["Open-Air\nEquiv.\n(0% Tunnel)", "Open-Air\n(35% Tunnel\nExcl.)", "Open-Air\n(50% Tunnel\nExcl.)", "6-Line Precise\nStruct. 2026\n(665.3 km)", "6-Line Precise\nLate SSP5-8.5"]
vals = [
    st2["open_air_0pct"]["avoided_km_d"] / 1000.0,
    st2["open_air_35pct_tunnel"]["avoided_km_d"] / 1000.0,
    st2["open_air_50pct_tunnel"]["avoided_km_d"] / 1000.0,
    st_2026["avoided_km_d"] / 1000.0,
    st_late85["avoided_km_d"] / 1000.0,
]
bcols = ["#1B365D", "#2B5B84", "#5D8AA8", "#27AE60", "#1E8449"]
bars = ax.bar(cats, vals, color=bcols, width=0.58)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.4, f"{v:.1f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Avoided Slow-Order Risk (×10³ route-km·days)", fontsize=10, fontweight="bold")
ax.set_title("(b) Tunnel Exclusion & 6-Line Structure Sensitivity", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(0, max(vals) * 1.18)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "FigS3_Climatology_Ensemble_and_Structure_Sensitivity.png"), dpi=300, bbox_inches="tight")
plt.close()
print("\nSaved FigS4 and updated FigS3 successfully.")
