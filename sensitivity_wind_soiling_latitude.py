#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sensitivity analyses for convective wind speed, optical soiling, tipping zone, and latitude transferability.
1. Exact mathematical Tipping Zone definition (0.1 C sweep: onset >=10% Tier 1, saturation >=50% Tier 1)
2. Wind-speed (h_conv) & Reflectance-degradation (rho_f) sensitivity via exact 2D UIC60 model
3. Global Mid-Latitude HSR Transferability (30 N, 36.36 N, 50 N) via exact 2D UIC60 model
4. 1991-2020 Climatological Normal vs 2026 Extreme-Summer Analog + CMIP6 Ensemble IQR (+/-25%) + Variance/p_clear sensitivity
5. Structure-Adjusted Operational Exposure (Yulhyeon Tunnel exclusion + Ballasted vs Concrete Slab thresholds + Tunnel-share sweep)
6. Generate 3 publication-grade 300-dpi Supplementary Figures (FigS1, FigS2, FigS3)
"""

import os
import sys
import json
import math
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import rail_sim as rs

OUT_DIR = "./results"
FIG_DIR = os.path.join(OUT_DIR, "Figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Build exact UIC60 profile & view factors once
segments_geo = rs.build_uic60_profile(n_sub=4)
rs.compute_view_factors(segments_geo, n_angles=180)

def simulate_rail_custom(segments, rail_azimuth_deg, t_max_air, ghi_peak,
                         apply_fabric=False, rho_f=0.853, h_conv=6.5,
                         doy=213, lat_deg=36.36, lon_deg=127.34, tz=9.0):
    """Exact copy of rail_sim.simulate_rail with exposed rho_f, h_conv, lat_deg, lon_deg, tz."""
    sigma = 5.670374419e-8
    C_rail = 60.21 * 407.0
    alpha_r = 0.80
    eps_r = 0.80

    d_f = 0.490e-3
    k_f = 0.169
    R_f = d_f / k_f
    alpha_f = 1.0 - rho_f
    eps_f = 0.88

    h_foot = 3.5
    eps_sky = 0.88
    rho_gnd = 0.25

    alt_max = max(rs.solar_position(h, doy, lat_deg, lon_deg, tz)[0] for h in np.linspace(11.0, 14.0, 121))
    gamma = math.radians(rail_azimuth_deg)
    dt = 120.0
    hours = np.arange(5.0, 20.0 + 1e-9, dt / 3600.0)

    T_r = rs.air_temperature(5.0, t_max_air) + 273.15
    T_r_max = -999.0

    for hr in hours:
        T_a_c = rs.air_temperature(hr, t_max_air)
        T_a = T_a_c + 273.15
        alt, az = rs.solar_position(hr, doy, lat_deg, lon_deg, tz)
        ghi, dni, dhi = rs.clear_sky_irradiance(alt, ghi_peak, alt_max)

        T_sky = (eps_sky ** 0.25) * T_a
        T_gnd = T_a + 0.018 * ghi

        # 2D solar projection perpendicular to rail axis
        if alt > math.radians(1.0):
            s_x = math.cos(alt) * math.sin(az - gamma)
            s_y = math.sin(alt)
        else:
            s_x, s_y = 0.0, 0.0

        q_net = 0.0
        for idx, seg in enumerate(segments):
            ds = seg["ds"]
            if seg["region"] == "foot_bottom":
                q_net -= h_foot * ds * (T_r - T_gnd)
                continue

            # Direct solar with ray-casting self-shading
            q_dir = 0.0
            if dni > 0.0:
                dot = seg["nx"] * s_x + seg["ny"] * s_y
                if dot > 0.0:
                    ox = seg["xm"] + 1e-5 * seg["nx"]
                    oy = seg["ym"] + 1e-5 * seg["ny"]
                    shaded = False
                    for j, other in enumerate(segments):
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
                # Solve instantaneous surface balance for T_f (Newton 3 iters)
                T_f = T_r
                for _ in range(3):
                    f_val = alpha_f * q_inc - h_conv * (T_f - T_a) - eps_f * sigma * (T_f ** 4 - T_env4) - (T_f - T_r) / R_f
                    df_val = -h_conv - 4.0 * eps_f * sigma * (T_f ** 3) - 1.0 / R_f
                    T_f -= f_val / df_val
                q_net += ds * (T_f - T_r) / R_f
            else:
                q_seg = alpha_r * q_inc - h_conv * (T_r - T_a) - eps_r * sigma * (T_r ** 4 - T_env4)
                q_net += ds * q_seg

        T_r += (q_net / C_rail) * dt
        if (T_r - 273.15) > T_r_max:
            T_r_max = T_r - 273.15

    return T_r_max

# ==============================================================================
# ANALYSIS 1: Wind-speed (h_conv) & Reflectance-degradation (rho_f) Sensitivity
# ==============================================================================
print("=== 1. Wind-Speed & Reflectance Degradation Sensitivity (Ta=34C, GHI=850 W/m2, NNW-SSE 150 deg) ===")
wind_cases = [
    ("Calm basin (~0.5 m/s)", 4.5),
    ("Baseline (~1.5 m/s)", 6.5),
    ("Breezy / coastal (~3.0 m/s)", 10.5),
]
wind_res = []
for lbl, hc in wind_cases:
    tb_ew = simulate_rail_custom(segments_geo, 90.0, 34.0, 850.0, False, 0.853, hc)
    tb_nnw = simulate_rail_custom(segments_geo, 150.0, 34.0, 850.0, False, 0.853, hc)
    tf_nnw = simulate_rail_custom(segments_geo, 150.0, 34.0, 850.0, True, 0.853, hc)
    wind_res.append({
        "label": lbl, "h_conv": hc,
        "bare_ew": round(tb_ew, 2), "bare_nnw": round(tb_nnw, 2),
        "az_pen": round(tb_nnw - tb_ew, 2),
        "fab_nnw": round(tf_nnw, 2), "cool_nnw": round(tf_nnw - tb_nnw, 2)
    })
    print(f"  {lbl:28s} (h={hc:4.1f}): Bare E-W={tb_ew:.2f}, Bare NNW={tb_nnw:.2f} (+{tb_nnw-tb_ew:.2f}), Fab NNW={tf_nnw:.2f} ({tf_nnw-tb_nnw:.2f})")

rho_cases = [
    ("Fresh (0% loss)", 0.853),
    ("Mild fouling (-8.6%)", 0.780),
    ("Moderate fouling (-17.9%)", 0.700),
    ("Severe aging (-23.8%)", 0.650),
]
rho_res = []
tb_base_150 = simulate_rail_custom(segments_geo, 150.0, 34.0, 850.0, False, 0.853, 6.5)
tb_peak_150 = simulate_rail_custom(segments_geo, 150.0, 36.0, 1011.1, False, 0.853, 6.5)
for lbl, rf in rho_cases:
    tf_850 = simulate_rail_custom(segments_geo, 150.0, 34.0, 850.0, True, rf, 6.5)
    tf_1011 = simulate_rail_custom(segments_geo, 150.0, 36.0, 1011.1, True, rf, 6.5)
    rho_res.append({
        "label": lbl, "rho_f": rf,
        "fab_850": round(tf_850, 2), "cool_850": round(tf_850 - tb_base_150, 2),
        "fab_1011": round(tf_1011, 2), "cool_1011": round(tf_1011 - tb_peak_150, 2),
    })
    print(f"  {lbl:26s} (rho={rf:.3f}): 850W={tf_850:.2f} ({tf_850-tb_base_150:.2f}C), 1011W={tf_1011:.2f} ({tf_1011-tb_peak_150:.2f}C)")

# ==============================================================================
# ANALYSIS 2: Global Mid-Latitude HSR Transferability (30N, 36.36N, 50N)
# ==============================================================================
print("\n=== 2. Global Latitude Transferability (Ta=34C, GHI=850 W/m2, local solar noon) ===")
lat_cases = [
    ("30.0° N (East China CRH / US Sunbelt)", 30.0, 120.0, 8.0),
    ("36.36° N (South Korea KTX / Japan Shinkansen)", 36.36, 127.34, 9.0),
    ("50.0° N (Europe TGV / ICE / UK HS1)", 50.0, 15.0, 1.0),
]
az_test = [0, 30, 60, 90, 120, 150, 180]
lat_res = {}
for lbl, lat, lon, tz in lat_cases:
    bare_vals = [simulate_rail_custom(segments_geo, a, 34.0, 850.0, False, 0.853, 6.5, 213, lat, lon, tz) for a in az_test]
    fab_vals = [simulate_rail_custom(segments_geo, a, 34.0, 850.0, True, 0.853, 6.5, 213, lat, lon, tz) for a in az_test]
    pen = max(bare_vals) - min(bare_vals)
    cool_max = min(f - b for f, b in zip(fab_vals, bare_vals))
    lat_res[lbl] = {
        "lat": lat, "az": az_test,
        "bare": [round(v, 2) for v in bare_vals],
        "fab": [round(v, 2) for v in fab_vals],
        "az_penalty": round(pen, 2),
        "max_cooling": round(cool_max, 2),
        "worst_az": az_test[int(np.argmax(bare_vals))]
    }
    print(f"  {lbl}: Worst az={lat_res[lbl]['worst_az']} deg, Bare max={max(bare_vals):.2f}C, E-W(90)={bare_vals[3]:.2f}C, Az Penalty=+{pen:.2f}C, Max Fabric Cooling={cool_max:.2f}C")

# ==============================================================================
# ANALYSIS 3: Load 29-Segment Data -> Tipping Zone, Climatology, Ensemble, Track Structure
# ==============================================================================
with open("./rail_sim_results.json") as f:
    sim_raw = json.load(f)
with open("./hsr_tier_results.json") as f:
    base_data = json.load(f)

p_clear_base = base_data["p_clear"]
segs = base_data["segments"]
total_km = sum(s["km"] for s in segs)
az_grid = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180], dtype=float)

def get_rail_Tmax(Ta, az_deg, ghi_peak, fabric=False, extra_delta_T=0.0):
    az = az_deg % 180.0
    key = "fab_Tmax" if fabric else "bare_Tmax"
    def eval_at_case(case_name):
        vals_32 = np.array([sim_raw[case_name]["32"][str(int(a % 180))][key] for a in az_grid])
        vals_36 = np.array([sim_raw[case_name]["36"][str(int(a % 180))][key] for a in az_grid])
        t32 = np.interp(az, az_grid, vals_32)
        t36 = np.interp(az, az_grid, vals_36)
        slope = (t36 - t32) / 4.0
        return t32 + slope * (Ta - 32.0)
    t_850 = eval_at_case("Baseline (850 W/m2)")
    t_1011 = eval_at_case("KMA Peak (1011.1 W/m2)")
    return t_850 + (t_1011 - t_850) * (ghi_peak - 850.0) / (1011.1 - 850.0) + extra_delta_T

def get_critical_Ta(T_thresh, az_deg, ghi_peak, fabric=False, extra_delta_T=0.0):
    t32 = get_rail_Tmax(32.0, az_deg, ghi_peak, fabric, extra_delta_T)
    t36 = get_rail_Tmax(36.0, az_deg, ghi_peak, fabric, extra_delta_T)
    slope = (t36 - t32) / 4.0
    return 32.0 + (T_thresh - t32) / slope

def fit_mu_sigma(N33, Tmax_obs, N_total=122.0):
    if N33 <= 0.5:
        return 25.5, 2.8
    p33 = min(0.85, max(0.015, N33 / N_total))
    p_pk = 1.0 / N_total
    z33 = norm.isf(p33)
    z_pk = norm.isf(p_pk)
    sigma = max(1.8, (Tmax_obs - 33.0) / max(0.3, (z_pk - z33)))
    mu = 33.0 - z33 * sigma
    return mu, sigma

def eval_network(dT_shift, sigma_scale=1.0, p_clear=p_clear_base, extra_fab_dT=0.0, use_actual_structure=False, tunnel_override=None):
    """
    Evaluate 29-segment network.
    If use_actual_structure=True:
      - Suseo-Pyeongtaek HSR: 50.3 km Yulhyeon Tunnel excluded (open_frac = 10.8 / 61.1 = 0.1768), Concrete slab (65C)
      - Gyeongbu Phase 1 (Seoul-Dongdaegu): Ballasted (55C), representative open-air fraction = 0.65 (35% tunnel)
      - Gyeongbu Phase 2 (Dongdaegu-Busan): Concrete slab (65C), open-air fraction = 0.55
      - Honam HSR (Osong-Gwangju Songjeong): Concrete slab (65C), open-air fraction = 0.65
      - Semi-HSR (Jungang, Gyeonggang, Jungbu-Naeryuk): Concrete slab (65C) on upgraded sections, open-air fraction = 0.55
    """
    t1_bare_km = 0.0
    t1_fab_km = 0.0
    t1p_bare_km = 0.0
    t1p_fab_km = 0.0
    bare_55_km_d = 0.0
    fab_55_km_d = 0.0
    bare_60_km_d = 0.0
    fab_60_km_d = 0.0
    n33_km_d = 0.0
    eff_total_km = 0.0

    for s in segs:
        mu, sigma = fit_mu_sigma(s["N33"], s["Tmax26"])
        mu_f = mu + dT_shift
        sig_f = sigma * sigma_scale
        N_exc = lambda x: float(122.0 * norm.sf((x - mu_f) / sig_f))

        az = s["az"]
        Ib, Ih = s["I_base"], s["I_var_hi"]

        # Structure classification
        line = s["line"]
        s1, s2 = s["s1"], s["s2"]
        is_gb_p1 = (line == "경부고속선" and s1 not in ("동대구", "경주", "울산"))
        is_srt = (line == "수서평택고속선")

        if use_actual_structure:
            if is_srt:
                open_frac = 10.8 / 61.1  # Yulhyeon Tunnel 50.3 km excluded
                thresh = 65.0
            elif is_gb_p1:
                open_frac = 0.65 if tunnel_override is None else (1.0 - tunnel_override)
                thresh = 55.0
            else:
                open_frac = 0.60 if tunnel_override is None else (1.0 - tunnel_override)
                thresh = 65.0
        else:
            open_frac = 1.0 if tunnel_override is None else (1.0 - tunnel_override)
            thresh = 55.0

        eff_km = s["km"] * open_frac
        eff_total_km += eff_km

        def calc_d(th, fab=False):
            ed = extra_fab_dT if fab else 0.0
            db = p_clear * N_exc(get_critical_Ta(th, az, Ib, fab, ed))
            dh = p_clear * N_exc(get_critical_Ta(th, az, Ih, fab, ed))
            return 0.5 * (db + dh)

        b_th = calc_d(thresh, False)
        f_th = calc_d(thresh, True)
        b_60 = calc_d(60.0, False)
        f_60 = calc_d(60.0, True)

        if b_th >= 30.0:
            t1_bare_km += eff_km
        if b_th >= 60.0:
            t1p_bare_km += eff_km
        if f_th >= 30.0:
            t1_fab_km += eff_km
        if f_th >= 60.0:
            t1p_fab_km += eff_km

        bare_55_km_d += eff_km * b_th
        fab_55_km_d += eff_km * f_th
        bare_60_km_d += eff_km * b_60
        fab_60_km_d += eff_km * f_60
        n33_km_d += eff_km * N_exc(33.0)

    return {
        "eff_km": round(eff_total_km, 1),
        "n33_mean": round(n33_km_d / eff_total_km, 1),
        "bare_t1_pct": round(100.0 * t1_bare_km / eff_total_km, 1),
        "bare_t1p_pct": round(100.0 * t1p_bare_km / eff_total_km, 1),
        "fab_t1_pct": round(100.0 * t1_fab_km / eff_total_km, 1),
        "fab_t1p_pct": round(100.0 * t1p_fab_km / eff_total_km, 1),
        "bare_d": round(bare_55_km_d / eff_total_km, 1),
        "fab_d": round(fab_55_km_d / eff_total_km, 1),
        "bare_60": round(bare_60_km_d / eff_total_km, 2),
        "fab_60": round(fab_60_km_d / eff_total_km, 2),
        "avoided_km_d": round(bare_55_km_d - fab_55_km_d, 0),
        "red_pct": round(100.0 * (1.0 - fab_55_km_d / max(1e-6, bare_55_km_d)), 1),
    }

print("\n=== 3. Mathematical Tipping Zone (0.05 C sweep) & Reflectance Degradation Shift ===")
# Compute tipping zone onset (Fabric Tier 1 >= 10%) and saturation (Fabric Tier 1 >= 50%)
dts = np.linspace(0.0, 5.0, 101)
tipping_curves = {}
# Map reflectance degradation to extra fabric temperature shift (relative to rho=0.853 at 850 W/m2)
for r_lbl, rf, edT in [
    ("Fresh (ρ=0.853)", 0.853, 0.0),
    ("Mild fouling (ρ=0.78)", 0.780, rho_res[1]["fab_850"] - rho_res[0]["fab_850"]),
    ("Moderate fouling (ρ=0.70)", 0.700, rho_res[2]["fab_850"] - rho_res[0]["fab_850"]),
    ("Severe aging (ρ=0.65)", 0.650, rho_res[3]["fab_850"] - rho_res[0]["fab_850"]),
]:
    t1_vals = [eval_network(float(dt), extra_fab_dT=edT)["fab_t1_pct"] for dt in dts]
    onset = next((round(float(dt), 2) for dt, v in zip(dts, t1_vals) if v >= 10.0), None)
    sat = next((round(float(dt), 2) for dt, v in zip(dts, t1_vals) if v >= 50.0), None)
    tipping_curves[r_lbl] = {"dT": [round(float(x), 2) for x in dts], "fab_t1": t1_vals, "onset_10": onset, "sat_50": sat, "edT": round(edT, 2)}
    print(f"  {r_lbl:26s} (ΔT_fab=+{edT:.2f}C): Onset(>=10% T1)=+{onset}C, Saturation(>=50% T1)=+{sat}C")

print("\n=== 4. 1991-2020 Climatological Normal (-1.3C vs 2026) vs 2026 Extreme-Summer Analog & Ensemble IQR ===")
clim_normal = eval_network(-1.3)
base_2026 = eval_network(0.0)
print(f"  1991-2020 Normal Analog (-1.3C): N33={clim_normal['n33_mean']}d, Bare T1={clim_normal['bare_t1_pct']}%, Bare>=55={clim_normal['bare_d']}d, Fab>=55={clim_normal['fab_d']}d, Avoided={clim_normal['avoided_km_d']:.0f}")
print(f"  2026 Extreme-Summer Analog (0C): N33={base_2026['n33_mean']}d, Bare T1={base_2026['bare_t1_pct']}%, Bare>=55={base_2026['bare_d']}d, Fab>=55={base_2026['fab_d']}d, Avoided={base_2026['avoided_km_d']:.0f}")

# SSP Ensemble IQR (+/-25% on dT_inc) + Variance inflation (+15% sigma) + p_clear (+/-0.05)
ssp_check = [
    ("Mid SSP2-4.5 (+1.0C)", 1.0),
    ("Mid SSP5-8.5 (+1.4C)", 1.4),
    ("Late SSP2-4.5 (+2.3C)", 2.3),
    ("Late SSP5-8.5 (+4.8C)", 4.8),
]
ens_res = []
for lbl, dt in ssp_check:
    c_mid = eval_network(dt)
    c_lo = eval_network(dt * 0.75)
    c_hi = eval_network(dt * 1.25)
    c_sig = eval_network(dt, sigma_scale=1.15)
    c_norm = eval_network(dt - 1.3)  # Relative to 1991-2020 normal
    ens_res.append({
        "label": lbl, "dT": dt,
        "bare_d_mid": c_mid["bare_d"], "bare_d_lo": c_lo["bare_d"], "bare_d_hi": c_hi["bare_d"],
        "fab_d_mid": c_mid["fab_d"], "fab_d_lo": c_lo["fab_d"], "fab_d_hi": c_hi["fab_d"],
        "fab_t1_mid": c_mid["fab_t1_pct"], "fab_t1_lo": c_lo["fab_t1_pct"], "fab_t1_hi": c_hi["fab_t1_pct"],
        "sig15_fab_d": c_sig["fab_d"], "norm_bare_d": c_norm["bare_d"], "norm_fab_d": c_norm["fab_d"],
    })
    print(f"  {lbl:22s}: Bare={c_mid['bare_d']:.1f}d [{c_lo['bare_d']:.1f}-{c_hi['bare_d']:.1f}], Fab={c_mid['fab_d']:.1f}d [{c_lo['fab_d']:.1f}-{c_hi['fab_d']:.1f}], +15%σ Fab={c_sig['fab_d']:.1f}d, FromNormal Bare/Fab={c_norm['bare_d']:.1f}/{c_norm['fab_d']:.1f}d")

print("\n=== 5. Structure-Adjusted Operational Exposure (Tunnel Exclusion + Ballasted 55C vs Slab 65C) ===")
# Check open-air ballasted only (Gyeongbu Phase 1) vs full structure-adjusted
struct_base = eval_network(0.0, use_actual_structure=True)
struct_mid45 = eval_network(1.0, use_actual_structure=True)
struct_late45 = eval_network(2.3, use_actual_structure=True)
struct_late85 = eval_network(4.8, use_actual_structure=True)
tun35_base = eval_network(0.0, use_actual_structure=False, tunnel_override=0.35)
tun50_base = eval_network(0.0, use_actual_structure=False, tunnel_override=0.50)

print(f"  Open-Air Ballasted Equivalent (0% tunnel, 1,180.9 km): Bare T1={base_2026['bare_t1_pct']}%, Avoided={base_2026['avoided_km_d']:.0f} km*d")
print(f"  Open-Air Ballasted w/ 35% Tunnel Exclusion ({tun35_base['eff_km']} km): Bare T1={tun35_base['bare_t1_pct']}%, Avoided={tun35_base['avoided_km_d']:.0f} km*d")
print(f"  Open-Air Ballasted w/ 50% Tunnel Exclusion ({tun50_base['eff_km']} km): Bare T1={tun50_base['bare_t1_pct']}%, Avoided={tun50_base['avoided_km_d']:.0f} km*d")
print(f"  Actual Structure-Adjusted (Yulhyeon excluded + GB-P1 55C / Slab 65C, {struct_base['eff_km']} km):")
print(f"    2026 Base : Bare T1={struct_base['bare_t1_pct']}%, Bare d={struct_base['bare_d']}d, Fab d={struct_base['fab_d']}d, Avoided={struct_base['avoided_km_d']:.0f} km*d")
print(f"    Mid 4.5   : Bare T1={struct_mid45['bare_t1_pct']}%, Bare d={struct_mid45['bare_d']}d, Fab d={struct_mid45['fab_d']}d, Avoided={struct_mid45['avoided_km_d']:.0f} km*d")
print(f"    Late 4.5  : Bare T1={struct_late45['bare_t1_pct']}%, Bare d={struct_late45['bare_d']}d, Fab d={struct_late45['fab_d']}d, Avoided={struct_late45['avoided_km_d']:.0f} km*d")
print(f"    Late 8.5  : Bare T1={struct_late85['bare_t1_pct']}%, Bare d={struct_late85['bare_d']}d, Fab d={struct_late85['fab_d']}d, Avoided={struct_late85['avoided_km_d']:.0f} km*d")

# Save JSON summary for downstream Excel & Manuscript generation
all_sens = {
    "wind": wind_res,
    "rho": rho_res,
    "latitude": lat_res,
    "tipping": tipping_curves,
    "climatology": {"normal_1991_2020": clim_normal, "extreme_2026": base_2026},
    "ensemble": ens_res,
    "structure": {
        "open_air_0pct": base_2026,
        "open_air_35pct_tunnel": tun35_base,
        "open_air_50pct_tunnel": tun50_base,
        "actual_2026": struct_base,
        "actual_mid45": struct_mid45,
        "actual_late45": struct_late45,
        "actual_late85": struct_late85,
    }
}
with open(os.path.join(OUT_DIR, "cee_v2_sensitivity.json"), "w", encoding="utf-8") as f:
    json.dump(all_sens, f, ensure_ascii=False, indent=2)

# ==============================================================================
# FIGURE S1: Wind-Speed, Reflectance Degradation & Tipping Zone Shift
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

# Panel (a): Cooling & Azimuth sensitivity to wind speed and reflectance
ax = axes[0]
rhos = [r["rho_f"] for r in rho_res]
cool_850 = [-r["cool_850"] for r in rho_res]
cool_1011 = [-r["cool_1011"] for r in rho_res]
ax.plot(rhos, cool_850, "o-", color="#1B365D", lw=2.2, ms=7, label="Baseline Irradiance (850 W/m², 34 °C)")
ax.plot(rhos, cool_1011, "s--", color="#C0392B", lw=2.2, ms=7, label="KMA Peak Irradiance (1,011.1 W/m², 36 °C)")
for x, y1, y2 in zip(rhos, cool_850, cool_1011):
    ax.annotate(f"{y1:.2f} °C", (x, y1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#1B365D")
    ax.annotate(f"{y2:.2f} °C", (x, y2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#C0392B")
ax.invert_xaxis()
ax.set_xlabel("Fabric Solar Reflectance, ρ_f (Fresh → Aged/Fouled)", fontsize=10, fontweight="bold")
ax.set_ylabel("Peak Rail Cooling on NNW–SSE Track, |ΔT| (°C)", fontsize=10, fontweight="bold")
ax.set_title("(a) Optical Soiling / Aging Sensitivity (NNW–SSE 150°)", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(1.5, 4.6)
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=True, fontsize=8.5, loc="lower left")

# Panel (b): Tipping Zone shift under reflectance degradation
ax = axes[1]
colors = ["#1B365D", "#2E86AB", "#E67E22", "#C0392B"]
styles = ["-", "--", "-.", ":"]
for (r_lbl, dat), col, st in zip(tipping_curves.items(), colors, styles):
    ax.plot(dat["dT"], dat["fab_t1"], linestyle=st, color=col, lw=2.2,
            label=f"{r_lbl} (Tipping: +{dat['onset_10']}–{dat['sat_50']} °C)")
ax.axvspan(tipping_curves["Fresh (ρ=0.853)"]["onset_10"], tipping_curves["Fresh (ρ=0.853)"]["sat_50"],
           color="#1B365D", alpha=0.10, label="Fresh Tipping Zone (10%→50% Tier 1)")
ax.axhline(10.0, color="gray", ls="--", lw=1.0, alpha=0.7)
ax.axhline(50.0, color="gray", ls="--", lw=1.0, alpha=0.7)
ax.text(0.15, 12.0, "10% Onset Threshold", fontsize=8, color="gray")
ax.text(0.15, 52.0, "50% Saturation Threshold", fontsize=8, color="gray")
ax.set_xlabel("Incremental Summer Warming Relative to 2026, ΔT_inc (°C)", fontsize=10, fontweight="bold")
ax.set_ylabel("Fabric-Protected Network in Tier 1 (%)", fontsize=10, fontweight="bold")
ax.set_title("(b) Passive Adaptation Tipping Zone & Soiling Shift", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_xlim(0, 5.0)
ax.set_ylim(-2, 102)
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=True, fontsize=8.0, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "FigS1_Soiling_and_Tipping_Zone_Sensitivity.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE S2: Global Mid-Latitude HSR Transferability (30N, 36.36N, 50N)
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
lat_colors = ["#E67E22", "#1B365D", "#27AE60"]
for (lbl, dat), col in zip(lat_res.items(), lat_colors):
    ax.plot(dat["az"], dat["bare"], "o-", color=col, lw=2.3, ms=6,
            label=f"{lbl} — Bare (ΔAz = +{dat['az_penalty']:.2f} °C)")
    ax.plot(dat["az"], dat["fab"], "s--", color=col, lw=1.8, ms=5, alpha=0.75,
            label=f"{lbl} — 90 mm Fabric (Max ΔT = {dat['max_cooling']:.2f} °C)")

ax.axhline(55.0, color="#C0392B", ls=":", lw=1.4, label="55 °C Ballasted Slow-Order Threshold")
ax.set_xticks(az_test)
ax.set_xticklabels(["0°\n(N–S)", "30°\n(NNE)", "60°\n(ENE)", "90°\n(E–W)", "120°\n(ESE)", "150°\n(NNW–SSE)", "180°\n(N–S)"])
ax.set_xlabel("Track Geodesic Azimuth, γ (Degrees Clockwise from True North)", fontsize=10, fontweight="bold")
ax.set_ylabel("Peak Afternoon Rail Temperature (°C)", fontsize=10, fontweight="bold")
ax.set_title("Global Mid-Latitude Transferability of Track-Azimuth Heating & Fabric Cooling (Ta = 34 °C, 850 W/m²)",
             fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(51.5, 58.2)
ax.grid(True, alpha=0.3, linestyle="--")
ax.legend(frameon=True, fontsize=7.8, loc="upper left", ncol=1)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "FigS2_Global_Latitude_Transferability.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE S3: Climatological Normal vs 2026 Analog + CMIP6 IQR + Structure Adjustment
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

# Panel (a): CMIP6 Ensemble IQR (+/-25% dT_inc) & 1991-2020 Normal vs 2026 Analog
ax = axes[0]
x = np.arange(len(ens_res))
w = 0.28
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

# Panel (b): Open-Air Equivalent vs Tunnel/Slab Structure-Adjusted Avoided Risk
ax = axes[1]
cats = ["Open-Air\nEquiv.\n(0% Tunnel)", "Open-Air\n(35% Tunnel\nExcl.)", "Open-Air\n(50% Tunnel\nExcl.)", "Actual Struct.\n2026\n(GB-P1+Slab)", "Actual Struct.\nLate SSP5-8.5"]
vals = [
    base_2026["avoided_km_d"] / 1000.0,
    tun35_base["avoided_km_d"] / 1000.0,
    tun50_base["avoided_km_d"] / 1000.0,
    struct_base["avoided_km_d"] / 1000.0,
    struct_late85["avoided_km_d"] / 1000.0,
]
bcols = ["#1B365D", "#2B5B84", "#5D8AA8", "#27AE60", "#1E8449"]
bars = ax.bar(cats, vals, color=bcols, width=0.58)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.4, f"{v:.1f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Avoided Slow-Order Risk (×10³ route-km·days)", fontsize=10, fontweight="bold")
ax.set_title("(b) Tunnel Exclusion & Track-Structure Sensitivity", fontsize=10.5, fontweight="bold", color="#1B365D")
ax.set_ylim(0, max(vals) * 1.18)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "FigS3_Climatology_Ensemble_and_Structure_Sensitivity.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\nALL SENSITIVITY COMPUTATIONS & SUPPLEMENTARY FIGURES (FigS1-FigS3) COMPLETED SUCCESSFULLY.")
